#include <cmath>
#include <iomanip>
#include <iostream>
#include <tuple>
#include <vector>
#include <fstream>
#include <limits>
#include <algorithm>
#include <filesystem>

// Your project headers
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

// try to bracket: ensure lo converges and hi diverges (or at least is larger)
static std::pair<double,double> bracket_knee(double seed, double g2, int M){
    // grow upward until divergence is seen (or until we’ve tried enough)
    double lo = std::max(1.0, seed), hi = lo;
    for(int i=0;i<12;++i){
        auto [ok, t,gn,ov,it,ns,na] = run_once(hi, g2, M);
        if(!ok) break;
        lo = hi; hi *= 1.3; // grow 30%
        if(hi > 1e6) break;
    }
    // if still convergent at hi, one last push
    if (std::get<0>(run_once(hi, g2, M))) hi *= 1.5;

    // ensure lower bound converges (shrink if needed)
    auto [ok_lo, tL, gL, oL, iL, nSL, nAL] = run_once(lo, g2, M);
    for(int j=0; j<8 && !ok_lo; ++j){
        lo /= 1.5;
        ok_lo = std::get<0>(run_once(lo, g2, M));
    }
    return {lo, hi};
}

// binary search max-stable gamma_1 in [lo,hi] (assumes lo conv, hi may div)
static double knee_gamma1(double lo, double hi, double g2, int M, double tol=0.5, int maxit=30){
    // make sure lo converges; if not, step down fast
    if (!std::get<0>(run_once(lo, g2, M))) {
        for (int k=0;k<8 && !std::get<0>(run_once(lo, g2, M));++k) lo /= 1.5;
    }
    for(int k=0; k<maxit && (hi-lo)>tol; ++k){
        double mid = 0.5*(lo+hi);
        bool ok = std::get<0>(run_once(mid, g2, M));
        if(ok) lo = mid; else hi = mid;
    }
    return lo; // last working value
}

int main(){
    // ---------- experiment settings ----------
    const std::vector<int> Ms = {16, 20, 32, 48, 64, 96, 128}; // problem sizes (interior points)
    const double L = 1.0;        // simulator parameter
    const int    nP = 12;        // partitions
    (void)L; (void)nP;           // (L, nP) are used inside run_once via defaults

    // gamma_2 sweep (log-uniform in [1,3]; change to log10(6.0) for [1,6])
    const double G2_EXP_LO = 0.0;
    const double G2_EXP_HI = std::log10(3.0);
    const int    K2        = 7;

    // Knee backoff for gamma_1 (use a value slightly below the knee)
    const double KNEE_BACKOFF = 0.97;

    // Output directory & summary CSV
    const std::string out_dir = "outputs/exp_knee_g2sweep";
    fs::create_directories(out_dir);

    std::ofstream csv_sum(out_dir + "/summary_gammas_by_M.csv");
    csv_sum << std::setprecision(17)
            << "M,gamma1_knee,gamma1_used,gamma2_star,time_star,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls\n";

    std::cout << std::boolalpha;

    for(int M : Ms){
        std::cout << "\n================ M = " << M << " ================\n";

        // Step 1: find gamma_1 knee at a reference gamma_2 near mid-range
        const double g2_ref = std::pow(10.0, 0.5*(G2_EXP_LO + G2_EXP_HI)); // ≈ sqrt(3) ~ 1.732
        // crude seed (ok to change/remove)
        double seed = 14.34 * std::pow(double(M), 0.62);

        auto [lo0, hi0] = bracket_knee(seed, g2_ref, M);
        double g1_knee  = knee_gamma1(lo0, hi0, g2_ref, M, /*tol=*/0.5);

        double g1_used = KNEE_BACKOFF * g1_knee;
        std::cout << "knee ≈ " << std::scientific << std::setprecision(6) << g1_knee
                  << "  → using g1=" << g1_used << " (" << KNEE_BACKOFF*100 << "% of knee)\n";

        // Step 2: sweep gamma_2 with gamma_1 fixed just below knee
        auto g2_vals = logspace10(G2_EXP_LO, G2_EXP_HI, K2);

        std::ofstream csvM(out_dir + "/M" + std::to_string(M) + "_g1knee_g2sweep.csv");
        csvM << std::setprecision(17)
             << "M,gamma_1,gamma_2,time,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls\n";

        double best_t = std::numeric_limits<double>::infinity();
        double best_g2 = std::numeric_limits<double>::quiet_NaN();
        bool   best_ok = false;
        double best_gn=0, best_ov=0; int best_it=0, best_ns=0, best_na=0;

        for(double g2 : g2_vals){
            auto [ok,t,gn,ov,it,ns,na] = run_once(g1_used, g2, M);
            csvM << M << "," << g1_used << "," << g2 << "," << t << ","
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
            std::cout << "  No convergent gamma_2 found at g1=" << g1_used
                      << ". Consider backoff (e.g., 0.95*knee) or widening g2 range.\n";
            continue;
        }

        // record per-M summary
        csv_sum << M << "," << g1_knee << "," << g1_used << "," << best_g2 << ","
                << best_t << "," << 1 << "," << best_gn << "," << best_ov << ","
                << best_it << "," << best_ns << "," << best_na << "\n";
        csv_sum.flush();

        std::cout << " → Best @ M=" << M
                  << ": g1=" << std::scientific << std::setprecision(6) << g1_used
                  << ", g2*=" << best_g2
                  << ", time=" << best_t << "\n";
    }

    csv_sum.close();
    std::cout << "\nSaved per-M sweeps in: " << out_dir
              << "\nSaved summary: " << out_dir << "/summary_gammas_by_M.csv\n";
    return 0;
}
