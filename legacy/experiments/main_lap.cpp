#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <vector>
#include <cmath>
#include <algorithm>

#include "LaplaceSimulator.hpp"
#include "InexactBFGSOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "ExactGradientOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

// ANSI color codes
#define COLOR_RESET   "\033[0m"
#define COLOR_GREEN   "\033[32m"
#define COLOR_YELLOW  "\033[33m"
#define COLOR_CYAN    "\033[36m"
#define COLOR_MAGENTA "\033[35m"

namespace fs = std::filesystem;

// ---- filename-safe token from a double in scientific notation ----
static std::string sci_token(double x, int sig_digits = 6) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(sig_digits - 1) << x; // ~sig_digits total
    std::string s = oss.str(); // e.g., "3.16228e-02"
    std::replace(s.begin(), s.end(), '.', 'p'); // "3p16228e-02"
    return s;
}

int main() {
    fs::create_directories("outputs/laplace_exact_baseline");

    // ----- Problem/setup constants (Laplace) -----
    const double L = 1.0;
    const int    p = 2;                    // polynomial degree / stencil param (match your Laplace code)
    const arma::vec z0 = {0.5, 1.0, 0.25}; // initial design (same as your Laplace example)
    const double gradTol = 1e-6;

    // ----- Fixed tolerances (gamma_1 = tauR, gamma_2 = tauPsi) -----
    // Tune these as you like — currently small constants (constant decay).
    double gamma_1 = 60.0; //1e-1;  // tauR
    double gamma_2 = 3.0;//1e-1;  // tauPsi

    // Tagged file paths for this single pair
    const std::string g1_tok = sci_token(gamma_1, 8);
    const std::string g2_tok = sci_token(gamma_2, 8);

    const std::string base_dir      = "outputs/laplace_exact_baseline/";
    const std::string settings_path = base_dir + "settings_gamma1=" + g1_tok +
                                      "_gamma2=" + g2_tok + ".csv";
    const std::string results_path  = base_dir + "results_gamma1=" + g1_tok +
                                      "_gamma2=" + g2_tok + ".csv";

    // Save OptSettings prototype (no M yet; step set later per M—still useful as a template)
    {
        // Use a representative M just to persist the base tolerances, z0, and gradTol.
        // The actual per-M time step will be set inside the loop.
        double t_rep = 3.5 / (4.0 * (16 + 1)); // harmless placeholder
        OptSettings settings(z0, t_rep);
        settings.setGradTol(gradTol);
        settings.setTauRInit(gamma_1);
        settings.setTauPsiInit(gamma_2);
        settings.toCsv(settings_path);
    }

    // Open results CSV
    std::ofstream csv(results_path);
    if (!csv) {
        std::cerr << "Failed to open results CSV at " << results_path << "\n";
        return 1;
    }
    csv << "M,gamma_1(tauR),gamma_2(tauPsi),TimeInexact,ConvergedInexact,"
           "OptGradNorm,OptValue,OptIterations,NumSolverCalls,NumAdjointCalls,Method,AdjointMethod,SettingsPath\n";

    std::cout << COLOR_CYAN
              << "\n=== Laplace fixed pair (gamma_1 = " << std::scientific << std::setprecision(6) << gamma_1
              << ", gamma_2 = " << gamma_2 << ") ===" << COLOR_RESET << "\n"
              << std::fixed << std::setprecision(5);
    //std::vector<double> Ms = {98};const double& M: Ms
    // Run for M = 16..128 (inclusive)
    for (int M = 16; M <=128; M++) {
        std::cout << COLOR_MAGENTA << "▶ Running M = " << M << "..." << COLOR_RESET << std::flush;

        // Time step like your Laplace example
        double t = 3.5 / (4.0 * (M + 1));

        // Simulator + settings (ITERATIVE adjoint, as in your example)
        LaplaceSimulator sim(L, M, p, AdjointMethod::ITERATIVE);

        OptSettings settings(z0, t);
        settings.setGradTol(gradTol);
      //  settings.setTauRInit(gamma_1);   // tauR = gamma_1
      //  settings.setTauPsiInit(gamma_2); // tauPsi = gamma_2

        // Inexact-BFGS with constant decays set to the fixed pair
        ExactGradientOptimizer<arma::mat> opt(sim, settings);
      //  opt.setPrimalToleranceDecay (DecayFunctions::constant(gamma_1));
       // opt.setAdjointToleranceDecay(DecayFunctions::constant(gamma_2));

        // Optimize
        OptStatus st;
        opt.optimize(st);

        // Pull metrics
        const double timeInexact      = st.getOptTime();
        const bool   conv             = st.getIsOptConverged();
        const double gradNorm         = st.getOptGradNorm();
        const double optVal           = st.getOptValue();
        const int    iters            = st.getOptIterations();
        const int    numSolverCalls   = st.getNumSolverCalls();
        const int    numAdjointCalls  = st.getNumAdjointCalls();

        // Pretty console line
        {
            std::cout << "\r" << COLOR_YELLOW << "  📐 Exact : "
                      << "M=" << std::setw(3) << M << ", "
                      << "t: "     << std::setw(10) << std::setprecision(6) << t << ", "
                      << "Time: "  << std::setw(9) << std::fixed << std::setprecision(5) << timeInexact << "s, "
                      << "Iters: " << std::setw(6) << iters << ", "
                      << "Grad: "  << std::scientific << std::setprecision(12) << std::setw(14) << gradNorm
                      << ", Value: " << std::scientific << std::setprecision(12) << optVal
                      << std::fixed << std::setprecision(5)
                      << ", Converged: " << std::boolalpha << conv << std::noboolalpha
                      << ", SolvCalls: " << numSolverCalls
                      << ", AdjCalls: "  << numAdjointCalls
                      << COLOR_RESET << "          \n";
        }

        // CSV row + flush
        csv << M << ","
            << std::scientific << std::setprecision(12) << gamma_1 << ","
            << gamma_2 << ","
            << std::fixed << std::setprecision(8) << timeInexact << ","
            << std::boolalpha << conv << std::noboolalpha << ","
            << std::scientific << std::setprecision(12) << gradNorm << ","
            << std::scientific << std::setprecision(12) << optVal << ","
            << std::fixed << iters << ","
            << numSolverCalls << ","
            << numAdjointCalls << ","
            << "Exact,"
            << "ITERATIVE,"
            << settings_path
            << "\n";
        csv.flush();
    }

    std::cout << COLOR_GREEN << "✅ Saved results to " << results_path << COLOR_RESET << "\n";
    std::cout << COLOR_GREEN << "📄 Saved settings to " << settings_path << COLOR_RESET << "\n";
    std::cout << COLOR_MAGENTA << "\n🎉 Laplace fixed-pair sweep complete. See outputs/laplace_exact_baseline/ for files.\n" << COLOR_RESET;

    return 0;
}
