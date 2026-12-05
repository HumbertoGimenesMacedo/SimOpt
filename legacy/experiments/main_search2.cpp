#include <cmath>
#include <iomanip>
#include <iostream>
#include <tuple>
#include <vector>
#include <fstream>
#include <limits>
#include <algorithm>
#include <filesystem>

#include "SecondOrderSimulator.hpp"
#include "InexactGradientOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

namespace fs = std::filesystem;

// ---------- helpers ----------
static std::vector<double> logspace10(double a, double b, int k){
    std::vector<double> v; v.reserve(std::max(k,0));
    if(k<=0) return v;
    if(k==1){ v.push_back(std::pow(10.0, 0.5*(a+b))); return v; }
    for(int i=0;i<k;++i){
        double t = double(i)/double(k-1);
        v.push_back(std::pow(10.0, a + (b-a)*t));
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end(), [](double x,double y){return std::abs(x-y)<=1e-12;}), v.end());
    return v;
}

static std::tuple<bool,double,double,double,int,int,int>
run_once(double g1, double g2, int M, double L=1.0, int nP=12,
         arma::vec z0={1.5,2.0,-7.0,0.2,-0.4,0.1,1.0,-0.2}) {
    const double stepSize = 1.15 / nP;
    SecondOrderSimulator sim(M, L, nP);

    OptSettings settings(z0, stepSize);
    settings.setGradTol(1e-6);
    settings.setTauRInit(g1);      // gamma_1 (tauR)
    settings.setTauPsiInit(g2);    // gamma_2 (tauPsi)

    InexactGradientOptimizer<arma::vec> opt(sim, settings);
    opt.setPrimalToleranceDecay (DecayFunctions::constant(g1));
    opt.setAdjointToleranceDecay(DecayFunctions::constant(g2));

    OptStatus st; opt.optimize(st);

    return {
        st.getIsOptConverged(), st.getOptTime(),
        st.getOptGradNorm(), st.getOptValue(),
        st.getOptIterations(), st.getNumSolverCalls(), st.getNumAdjointCalls()
    };
}

// γ1 from your fit to gamma1_used (97% of knee): gamma1_used ≈ 21.2388 * M^0.5194
static double gamma1_from_fit(int M){ return 21.2388 * std::pow(double(M), 0.5194); }

// ensure γ1 is feasible at a reference γ2 by backing off if needed
static bool ensure_convergent_g1(double &g1_used, double g2_ref, int M){
    auto ok = std::get<0>(run_once(g1_used, g2_ref, M));
    if (ok) return true;
    for (int tries=0; tries<6 && !ok; ++tries){
        g1_used *= 0.90; // 10% tighter each step
        ok = std::get<0>(run_once(g1_used, g2_ref, M));
    }
    return ok;
}

int main(){
    // ---------- experiment settings ----------
    const std::vector<int> Ms = {16, 20, 32, 48, 64}; // mesh sizes (interior points)

    // γ2 sweep band (log-uniform). Change HI to std::log10(6.0) for [1,6].
    const double G2_EXP_LO = 0.0;                 // log10(1)
    const double G2_EXP_HI = std::log10(5.0);     // log10(3)
    const int    K2        = 25;                   // number of γ2 samples

    const std::string out_dir = "outputs/exp_fixg1_g2sweep";
    fs::create_directories(out_dir);

    std::ofstream csv_sum(out_dir + "/summary_fixg1_g2star_by_M.csv");
    csv_sum << std::setprecision(17)
            << "M,gamma1_fixed,gamma2_star,time_star,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls\n";

    std::cout << std::boolalpha;

    for(int M : Ms){
        std::cout << "\n================ M = " << M << " ================\n";

        // Step 1: fix γ1 from the fit and make sure it's feasible
        double g1_fixed = gamma1_from_fit(M);
        double g2_ref   = std::pow(10.0, 0.5*(G2_EXP_LO + G2_EXP_HI)); // geometric mid (~sqrt(3))

        if (!ensure_convergent_g1(g1_fixed, g2_ref, M)) {
            std::cout << "  Could not find convergent γ1 quickly at M="<<M<<". Skipping.\n";
            continue;
        }
        std::cout << "  Using γ1 (fixed from fit/backoff) = " << std::scientific << std::setprecision(6) << g1_fixed << "\n";

        // Step 2: sweep γ2 at fixed γ1 to find the fastest convergent pair
        auto g2_vals = logspace10(G2_EXP_LO, G2_EXP_HI, K2);

        std::ofstream csvM(out_dir + "/M" + std::to_string(M) + "_g2sweep_at_fixed_g1.csv");
        csvM << std::setprecision(17)
             << "M,gamma_1_fixed,gamma_2,time,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls\n";

        double best_t = std::numeric_limits<double>::infinity();
        double best_g2 = std::numeric_limits<double>::quiet_NaN();
        bool   best_ok = false;
        double best_gn=0, best_ov=0; int best_it=0, best_ns=0, best_na=0;

        for(double g2 : g2_vals){
            auto [ok,t,gn,ov,it,ns,na] = run_once(g1_fixed, g2, M);
            csvM << M << "," << g1_fixed << "," << g2 << "," << t << ","
                 << (ok?1:0) << "," << gn << "," << ov << ","
                 << it << "," << ns << "," << na << "\n";
            csvM.flush();

            std::cout << "  g2=" << std::scientific << std::setprecision(6) << g2
                      << " | time=" << t
                      << " | conv=" << ok
                      << " | grad=" << gn
                      << " | iters="<< it << "\n";

            if(ok && t < best_t){
                best_t = t; best_g2 = g2; best_ok = true;
                best_gn = gn; best_ov = ov; best_it = it; best_ns = ns; best_na = na;
            }
        }
        csvM.close();

        if(!best_ok){
            std::cout << "  No convergent γ2 found at γ1=" << g1_fixed
                      << ". Consider shrinking γ1 or widening the γ2 range.\n";
            continue;
        }

        csv_sum << M << "," << g1_fixed << "," << best_g2 << ","
                << best_t << "," << 1 << "," << best_gn << "," << best_ov << ","
                << best_it << "," << best_ns << "," << best_na << "\n";
        csv_sum.flush();

        std::cout << " → Best @ M=" << M
                  << ": g1=" << std::scientific << std::setprecision(6) << g1_fixed
                  << ", g2*=" << best_g2
                  << ", time=" << best_t << "\n";
    }

    csv_sum.close();
    std::cout << "\nSaved per-M sweeps in: " << out_dir
              << "\nSaved summary: " << out_dir << "/summary_fixg1_g2star_by_M.csv\n";
    return 0;
}
