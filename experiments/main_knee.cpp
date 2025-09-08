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

// ============================
// For each M:
//  1) pick a conservative gamma2 (~3–5) via one probe at γ1=1.0
//  2) bracket [lo,hi] for gamma1 at that fixed gamma2. If lo=1 diverges, raise lo slightly
//     until it converges so bisection is valid. Cap hi at 1000.
//  3) discretize [lo, knee] (log-spaced) and find the minimum time among convergent runs
// Prints: [lo, hi], knee, per-g1 optimizer status, best gamma1 and best time.
// Outputs per-M scan CSV + a summary CSV.
// ============================

static std::tuple<bool,double,double,double,int,int,int> run_once(
    double g1,
    double g2,
    int    M,
    double L = 1.0,
    int    nP = 12,
    arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2}
){
    const double stepSize = 1.15 / nP;
    SecondOrderSimulator sim(M, L, nP);

    OptSettings settings(z0, stepSize);
    settings.setGradTol(1e-6);
    settings.setTauRInit(g1);   // gamma_1 (tauR)
    settings.setTauPsiInit(g2); // gamma_2 (tauPsi)

    InexactGradientOptimizer<arma::vec> opt(sim, settings);
    opt.setPrimalToleranceDecay (DecayFunctions::constant(g1));
    opt.setAdjointToleranceDecay(DecayFunctions::constant(g2));

    OptStatus st; opt.optimize(st);

    return {
        st.getIsOptConverged(),
        st.getOptTime(),
        st.getOptGradNorm(),
        st.getOptValue(),
        st.getOptIterations(),
        st.getNumSolverCalls(),
        st.getNumAdjointCalls()
    };
}

// Pick a conservative gamma2 near the observed frontier (~3–5) using a single probe at γ1 = seed_g1.
static double pick_conservative_gamma2(int M, double seed_g1){
    constexpr double STEP_DN = 1.10; // gentle reduction
    double g2 = 3.10;                // start just below the ~3–5 frontier
    for (int i = 0; i < 24 && g2 >= 1.0; ++i) {
        auto [ok, t, gn, ov, it, ns, na] = run_once(seed_g1, g2, M);
        std::cout << std::scientific << std::setprecision(6)
                  << "  [g2 check] g2=" << g2
                  << " | conv=" << std::boolalpha << ok
                  << " | time=" << t
                  << " | grad=" << gn
                  << " | iters=" << it
                  << " | calls(solver,adj)=" << ns << "," << na
                  << std::endl;
        if (ok) {
            std::cout << "  -> conservative g2 chosen: " << g2 << std::endl;
            return g2;
        }
        g2 /= STEP_DN; // gradual step down
    }
    std::cout << "  [g2 check] no convergent g2 found near ~3.10" << std::endl;
    return std::numeric_limits<double>::quiet_NaN();
}

// Log-space helper over [lo, hi]
static std::vector<double> logspace(double lo, double hi, int K){
    std::vector<double> v;
    if (K <= 0) return v;
    lo = std::max(lo, 1.0); // ensure positive
    if (K == 1) { v.push_back(std::sqrt(lo * hi)); return v; }
    const double a = std::log10(lo), b = std::log10(hi);
    v.reserve(K);
    for (int i = 0; i < K; ++i) {
        double t = double(i) / double(K - 1);
        v.push_back(std::pow(10.0, a + (b - a) * t));
    }
    v.erase(std::unique(v.begin(), v.end(),
                        [](double x, double y){ return std::abs(x - y) <= 1e-12; }),
            v.end());
    return v;
}

// Bracket gamma1 at fixed gamma2.
// Steps:
//   1) Start with lo = 1.0. If it diverges, raise lo by ×1.20 until it converges (or until cap).
//   2) Set hi = max(lo, seed_g1). Grow hi by ×1.5 while convergent, up to 1000.
//   3) One final push (×2) if still convergent, capped at 1000.
static std::pair<double,double> bracket_gamma1(double seed_g1, double g2, int M){
    double lo = 1.0;

    // Ensure lo converges by gently raising it if necessary
    {
        auto [ok_lo, tL, gL, oL, iL, nSL, nAL] = run_once(lo, g2, M);
        if (!ok_lo) {
            std::cout << "  [raise lo] lo=1.0 diverged; raising lo until it converges..." << std::endl;
            for (int j = 0; j < 20 && !ok_lo; ++j) {
                lo *= 1.20; // gentle raise
                if (lo > 1000.0) { lo = 1000.0; break; }
                ok_lo = std::get<0>(run_once(lo, g2, M));
                std::cout << "    try lo=" << std::scientific << std::setprecision(6) << lo
                          << " | conv=" << std::boolalpha << ok_lo << std::endl;
            }
            if (!ok_lo) {
                std::cout << "  [raise lo] Could not find a convergent lo <= 1000; consider reducing gamma2." << std::endl;
                // Return invalid bracket so caller can skip
                return {lo, lo};
            }
        }
    }

    // Now grow hi from a reasonable starting point
    double hi = std::max(lo, seed_g1);

    for (int i = 0; i < 25; ++i) {
        auto [ok, t, gn, ov, it, ns, na] = run_once(hi, g2, M);
        if (!ok) break;
        hi *= 1.5;
        if (hi > 1000.0) { hi = 1000.0; break; }
    }

    // If still convergent at hi, one last push (respect cap)
    if (std::get<0>(run_once(hi, g2, M))) {
        hi = std::min(hi * 2.0, 1000.0);
    }

    return {lo, hi};
}

// Knee via bisection: largest stable gamma1 in [lo, hi]; assumes lo convergent.
static double knee_gamma1(double lo, double hi, double g2, int M, double tol=0.5, int maxit=30){
    if (!std::get<0>(run_once(lo, g2, M))) {
        // cannot bisect with a failing lower bound
        return std::numeric_limits<double>::quiet_NaN();
    }
    for (int k = 0; k < maxit && (hi - lo) > tol; ++k) {
        const double mid = 0.5 * (lo + hi);
        const bool ok = std::get<0>(run_once(mid, g2, M));
        if (ok) lo = mid; else hi = mid;
    }
    return lo; // last working (convergent) value
}

int main(){
    // Ms: fixed range (hard-coded)
    std::vector<int> Ms;
    for (int m = 16; m <= 128; m += 4) Ms.push_back(m);

    const double G1_TOL = 0.5; // knee bisection tolerance (for reporting)
    const int    K1     = 32;  // number of gamma1 samples in the sweep

    const std::string out_dir = "outputs/interval_min_scan";
    fs::create_directories(out_dir);

    std::ofstream csv_sum(out_dir + "/summary.csv");
    csv_sum << std::setprecision(17)
            << "M,gamma2_cons,gamma1_lo,gamma1_hi,K,best_gamma1,best_time,ok,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls"
            << std::endl;

    std::cout << std::boolalpha;
    std::cout << "Ms: ";
    for (size_t i = 0; i < Ms.size(); ++i) {
        std::cout << Ms[i] << (i + 1 < Ms.size() ? "," : "");
    }
    std::cout << std::endl;

    for (int M : Ms) {
        std::cout << std::endl << "==== M = " << M << " ====" << std::endl;

        // Seed near expected scale for bracketing hi
        const double seed_g1_for_hi = 14.3 * std::pow(double(M), 0.62);

        // 1) Conservative gamma2 (probe at γ1 = 1.0)
        const double g2_cons = pick_conservative_gamma2(M, 1.0);
        if (!std::isfinite(g2_cons)) {
            std::cout << "No conservative gamma2 found; skipping M=" << M << std::endl;
            continue;
        }
        std::cout << std::scientific << std::setprecision(6)
                  << "g2_cons = " << g2_cons << std::endl;

        // 2) Bracket gamma1 interval; raise lo if needed
        const auto [lo, hi] = bracket_gamma1(seed_g1_for_hi, g2_cons, M);
        if (!(hi > lo)) {
            std::cout << "Invalid bracket for M=" << M << " (lo>=hi). Consider reducing gamma2." << std::endl;
            continue;
        }

        // Knee (for reporting)
        const double g1_knee = knee_gamma1(lo, hi, g2_cons, M, G1_TOL);

        std::cout << "  [interval] gamma1 in [" << lo << ", " << hi << "]" << std::endl;
        if (std::isfinite(g1_knee)) {
            std::cout << "  [knee] g1_knee≈ " << std::scientific << std::setprecision(6) << g1_knee << std::endl;
        } else {
            std::cout << "  [knee] unavailable (lower bound not convergent)" << std::endl;
        }

        // 3) Build sweep on [lo, knee] if knee is known; otherwise on [lo, hi]
        double sweep_hi = hi;
        if (std::isfinite(g1_knee)) {
            // stay just inside the stable region
            sweep_hi = std::max(lo * (1.0 + 1e-9), g1_knee - G1_TOL);
            // if knee is too close to lo, keep a small margin
            if (sweep_hi <= lo) sweep_hi = 0.5 * (lo + g1_knee);
        }
        const std::vector<double> g1_vals = logspace(lo, sweep_hi, K1);
        std::cout << std::scientific << std::setprecision(6)
                  << "  [sweep] gamma1 in [" << lo << ", " << sweep_hi << "]"
                  << " with K=" << g1_vals.size() << std::endl;

        // Per-M scan CSV
        std::ofstream csvM(out_dir + "/M" + std::to_string(M) + "_scan.csv");
        csvM << std::setprecision(17)
             << "M,gamma_1,gamma_2,time,ok,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls"
             << std::endl;

        // Sweep and track best time among convergent runs; print per-g1 optimizer status
        double best_t = std::numeric_limits<double>::infinity();
        double best_g1 = std::numeric_limits<double>::quiet_NaN();
        bool   best_ok = false;
        double best_gn = 0, best_ov = 0; int best_it = 0, best_ns = 0, best_na = 0;

        for (double g1 : g1_vals) {
            auto [ok, t, gn, ov, it, ns, na] = run_once(g1, g2_cons, M);

            // CSV row
            csvM << M << ','
                 << g1 << ','
                 << g2_cons << ','
                 << t << ','
                 << (ok ? 1 : 0) << ','
                 << gn << ','
                 << ov << ','
                 << it << ','
                 << ns << ','
                 << na
                 << std::endl;

            // Console status for this probe
            std::cout << std::scientific << std::setprecision(6)
                      << "  [g1 probe] g1=" << g1
                      << " | conv=" << std::boolalpha << ok
                      << " | time=" << t
                      << " | grad=" << gn
                      << " | iters=" << it
                      << " | calls(solver,adj)=" << ns << "," << na
                      << std::endl;

            if (ok && t < best_t) {
                best_t = t; best_g1 = g1; best_ok = true;
                best_gn = gn; best_ov = ov; best_it = it; best_ns = ns; best_na = na;
            }
        }
        csvM.close();

        std::cout << "  [best] g1=" << best_g1
                  << ", time=" << best_t
                  << std::endl;

        csv_sum << M << ','
                << g2_cons << ','
                << lo << ','
                << hi << ','
                << int(g1_vals.size()) << ','
                << best_g1 << ','
                << best_t << ','
                << (best_ok ? 1 : 0) << ','
                << best_gn << ','
                << best_ov << ','
                << best_it << ','
                << best_ns << ','
                << best_na
                << std::endl;
    }

    csv_sum.close();
    std::cout << std::endl << "Saved summary: " << out_dir << "/summary.csv" << std::endl;
    return 0;
}
