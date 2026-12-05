#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>
#include <fstream>
#include <limits>

#include "SecondOrderSimulator.hpp"
#include "ExactGradientOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

// log-uniform samples: returns {10^a, ..., 10^b} with k points uniform in exponent
static std::vector<double> logspace10(double a, double b, int k) {
    std::vector<double> v; v.reserve(std::max(k,0));
    if (k <= 0) return v;
    if (k == 1) { v.push_back(std::pow(10.0, 0.5*(a+b))); return v; }
    for (int i = 0; i < k; ++i) {
        double t = double(i)/double(k-1);
        double e = a + (b - a) * t;
        v.push_back(std::pow(10.0, e));
    }
    return v;
}

int main() {
    // --- Problem configuration ---
    const double L  = 1.0;
    const int    nP = 12;
    const int    M  = 64;
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
    const double stepSize = 1.15 / nP;

    std::cout << "========= M = " << M << " | Slice: gamma2 fixed, gamma1 in [3.0,3.5] =========\n";

    // --- Slice setup ---
    const double gamma2_fixed = 1.68;                      // your heatmap pick
    const double g1_exp_lo = std::log10(3.0);
    const double g1_exp_hi = std::log10(3.5);
    const int    K         = 7;                            // # of gamma1 points
    std::vector<double> gamma1_vals = {188.0}; //logspace10(g1_exp_lo, g1_exp_hi, K);

    // --- CSV output ---
    std::ofstream csv("outputs/M64_slice_g2_1p68_g1_4p0.csv");
    csv << std::setprecision(17);
    csv << "gamma_1,gamma_2,time,converged,gradNorm,optVal,iters,numSolverCalls,numAdjointCalls\n";

    // --- Sweep gamma1 with gamma2 fixed ---
    double best_t = std::numeric_limits<double>::infinity();
    double best_g1 = std::numeric_limits<double>::quiet_NaN();

    for (double gamma1 : gamma1_vals) {
        // fresh simulator/settings per run
        SecondOrderSimulator simulator(M, L, nP);

        OptSettings settings(z0, stepSize);
        settings.setGradTol(1e-6);
        settings.setTauRInit(gamma1);
        settings.setTauPsiInit(gamma2_fixed);

        InexactGradientOptimizer<arma::vec> optimizer(simulator, settings);
        optimizer.setPrimalToleranceDecay (DecayFunctions::constant(gamma1));
        optimizer.setAdjointToleranceDecay(DecayFunctions::constant(gamma2_fixed));

        OptStatus st;
        optimizer.optimize(st);

        const double timeInexact     = st.getOptTime();
        const bool   conv            = st.getIsOptConverged();
        const double gradNorm        = st.getOptGradNorm();
        const double optVal          = st.getOptValue();
        const int    iters           = st.getOptIterations();
        const int    numSolverCalls  = st.getNumSolverCalls();
        const int    numAdjointCalls = st.getNumAdjointCalls();

        csv << gamma1 << "," << gamma2_fixed << ","
            << timeInexact << "," << (conv?1:0) << ","
            << gradNorm << "," << optVal << ","
            << iters << "," << numSolverCalls << ","
            << numAdjointCalls << "\n";
        csv.flush();

        std::cout << std::scientific << std::setprecision(6)
                  << "gamma1=" << gamma1
                  << " | gamma2=" << gamma2_fixed
                  << " | time=" << timeInexact
                  << " | conv=" << std::boolalpha << conv << std::noboolalpha
                  << " | grad=" << gradNorm
                  << " | val="  << optVal
                  << " | iters="<< iters
                  << " | solver="<< numSolverCalls
                  << " | adjoint="<< numAdjointCalls
                  << "\n";

        if (conv && timeInexact < best_t) { best_t = timeInexact; best_g1 = gamma1; }
    }

    csv.close();

    std::cout << "\nBest (feasible) on slice: "
              << "gamma1=" << std::scientific << std::setprecision(6) << best_g1
              << ", gamma2=" << gamma2_fixed
              << ", time=" << best_t << "\n";

    return 0;
}
