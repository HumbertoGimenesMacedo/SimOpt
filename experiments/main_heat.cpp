#include <cmath>
#include <iomanip>
#include <iostream>
#include <tuple>
#include <vector>
#include <fstream>
#include <limits>
#include <algorithm>
#include <filesystem>
#include <stdexcept>

#include "SecondOrderSimulator.hpp"
#include "InexactGradientOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

namespace fs = std::filesystem;

// ---------- small helpers ----------
static std::vector<double> logspace10(double a, double b, int k){
    std::vector<double> v; v.reserve(std::max(k,0));
    if(k<=0) return v;
    if(k==1){ v.push_back(std::pow(10.0, 0.5*(a+b))); return v; }
    for(int i=0;i<k;++i){
        double t = double(i)/double(k-1);
        v.push_back(std::pow(10.0, a + (b-a)*t)); // 10^(...)
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end(),
                        [](double x,double y){ return std::abs(x-y)<=1e-12; }), v.end());
    return v;
}

static std::tuple<bool,double,double,double,int,int,int>
run_once(double g1, double g2, int M,
         double L=1.0, int nP=12,
         arma::vec z0={1.5,2.0,-7.0,0.2,-0.4,0.1,1.0,-0.2},
         double time_cap_s = -1.0)
{
    const double stepSize = 1.15 / nP;

    SecondOrderSimulator sim(M, L, nP);

    OptSettings settings(z0, stepSize);
    settings.setGradTol(1e-6);
    settings.setTauRInit(g1);
    settings.setTauPsiInit(g2);

    // Enforce max wall time if requested
    if (time_cap_s > 0.0) {
        try {
            settings.setMaxTime(time_cap_s);
        } catch (const std::invalid_argument& e) {
            std::cerr << "[warn] setMaxTime(" << time_cap_s
                      << ") threw invalid_argument: " << e.what()
                      << " — continuing without a time cap.\n";
        }
    }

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

int main(){
    // ====== experiment knobs ======
    const std::vector<int> Ms = {16, 20, 24, 32, 40, 48, 56, 64, 72, 80};

    const int    K = 17;           // grid per axis (e.g., 17 → 289 runs per M)
    const double EXP_LO = 0.0;     // log10(1)
    const double EXP_HI = 2.0;     // log10(100)
    const bool   FLUSH_EACH = true;

   // Per-M wall-time cap (seconds) — extra generous headroom
    auto time_cap = [](int M)->double {
        // Results: M=16→100s, 32→140s, 48→180s, 64→220s, 80→260s
        return 600;
        //return 40.0 * (double(M) / 16.0) + 100.0;
    };

    // ====== fixed problem params ======
    const double L = 1.0;
    const int    nP = 12;
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};

    // ====== output ======
    const std::string out_root = "outputs/heatmap_scan_1_100";
    fs::create_directories(out_root);

    // Precompute axis (same for γ1 and γ2)
    std::vector<double> axis = logspace10(EXP_LO, EXP_HI, K);

    for(int M : Ms){
        std::string fpath = out_root + "/M" + std::to_string(M) + "_heat.csv";
        std::ofstream csv(fpath);
        if(!csv){ std::cerr << "Cannot open " << fpath << "\n"; continue; }

        csv << std::setprecision(17)
            << "M,gamma_1,gamma_2,time_sec,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls\n";

        std::cout << "\n========= M = " << M
                  << " | grid " << K << "x" << K
                  << " | time cap " << time_cap(M) << " s =========\n";

        int ok_cnt = 0, bad_cnt = 0;

        for(double g1 : axis){
            for(double g2 : axis){
                auto [ok, t, gn, ov, it, ns, na] =
                    run_once(g1, g2, M, L, nP, z0, time_cap(M));

                // Encode failures (divergence or timeout) as time = −1
                const bool good = ok && std::isfinite(t) && std::isfinite(gn);
                double rec_t = good ? t : -1.0;

                csv << M << ","
                    << g1 << "," << g2 << ","
                    << rec_t << ","
                    << (ok?1:0) << ","
                    << gn << "," << ov << ","
                    << it << "," << ns << "," << na << "\n";
                if (FLUSH_EACH) csv.flush();

                if (good) ++ok_cnt; else ++bad_cnt;
            }
        }

        csv.close();
        std::cout << "Saved " << fpath << "  (ok=" << ok_cnt << ", bad=" << bad_cnt << ")\n";
    }

    std::cout << "\nAll done. One CSV per M under " << out_root << "\n";
    return 0;
}
