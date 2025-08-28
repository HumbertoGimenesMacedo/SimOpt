#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <vector>
#include <cmath>
#include <algorithm>

#include "SecondOrderSimulator.hpp"
#include "InexactGradientOptimizer.hpp"

// ANSI color codes
#define COLOR_RESET   "\033[0m"
#define COLOR_GREEN   "\033[32m"
#define COLOR_YELLOW  "\033[33m"
#define COLOR_CYAN    "\033[36m"
#define COLOR_MAGENTA "\033[35m"

namespace fs = std::filesystem;

// make a filename-safe token from a double in scientific notation
static std::string sci_token(double x, int sig_digits = 6) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(sig_digits - 1) << x; // ~sig_digits total
    std::string s = oss.str(); // e.g., "3.16228e-02"
    std::replace(s.begin(), s.end(), '.', 'p'); // "3p16228e-02"
    return s;
}

int main() {
    fs::create_directories("outputs/taur_inexact_sweep_log");

    // Problem/setup constants (keep same as your prior code)
    const double L = 1.0;
    const int nP = 12;
    const double stepSize = 1.15 / nP;
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};

    // Fixed tauPsi
    const double tauPsi = 1e-1;

    // --- Build 5 log-uniform tauR values between 1e-1 and 1e-3 ---
    std::vector<double> tauR_vals;
    {
        const int N = 5;
        const double exp_start = -1.0;  // 1e-1
        const double exp_end   = -3.0;  // 1e-3
        const double dexp = (exp_end - exp_start) / (N - 1);
        tauR_vals.reserve(N);
        for (int i = 0; i < N; ++i) {
            const double e = exp_start + i * dexp;
            tauR_vals.push_back(std::pow(10.0, e));
        }
        // tauR_vals = {1e-1, 3.1623e-2, 1e-2, 3.1623e-3, 1e-3}
    }

    std::cout << std::boolalpha;

    for (double tauR : tauR_vals) {
        // Parameter-tagged file paths
        const std::string tauR_tok   = sci_token(tauR, 6);
        const std::string tauPsi_tok = sci_token(tauPsi, 6);

        const std::string settings_path = "outputs/taur_inexact_sweep_log/settings_tauR=" + tauR_tok +
                                          "_tauPsi=" + tauPsi_tok + ".csv";
        const std::string results_path  = "outputs/taur_inexact_sweep_log/results_tauR=" + tauR_tok +
                                          "_tauPsi=" + tauPsi_tok + ".csv";

        // Save OptSettings for this (tauR, tauPsi)
        {
            OptSettings settings(z0, stepSize);
            settings.setGradTol(1e-6);
            settings.setTauRInit(tauR);
            settings.setTauPsiInit(tauPsi);
            settings.toCsv(settings_path);
        }

        // Open results CSV for this (tauR, tauPsi)
        std::ofstream csv(results_path);
        if (!csv) {
            std::cerr << "Failed to open results CSV at " << results_path << "\n";
            return 1;
        }
        csv << "M,TauR,TauPsi,TimeInexact,ConvergedInexact,OptGradNorm,OptValue,OptIterations,NumSolverCalls,NumAdjointCalls,Method,SettingsPath\n";

        std::cout << COLOR_CYAN << "\n=== Sweep for (tauR=" << std::scientific << std::setprecision(2) << tauR
                  << ", tauPsi=" << tauPsi << ")" << COLOR_RESET << "\n"
                  << std::fixed << std::setprecision(5);

        // Run for M = 16..128 (inclusive)
        for (int M = 16; M <= 128; ++M) {
            std::cout << COLOR_MAGENTA << "▶ Running M = " << M << "..." << COLOR_RESET << std::flush;

            // Simulator + settings
            SecondOrderSimulator sim(M, L, nP);

            OptSettings settings(z0, stepSize);
            settings.setGradTol(1e-6);
            settings.setTauRInit(tauR);
            settings.setTauPsiInit(tauPsi);

            // Optimizer with constant decays
            InexactGradientOptimizer<arma::vec> opt(sim, settings);
            opt.setPrimalToleranceDecay(DecayFunctions::constant(tauR));
            opt.setAdjointToleranceDecay(DecayFunctions::constant(tauPsi));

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

            // Pretty console line (scoped formatting)
            {
               std::cout << "\r" << COLOR_YELLOW << "  📐 Inexact : "
                    << "M=" << std::setw(3) << M << ", "
                    << "Time: "  << std::setw(8) << std::fixed << std::setprecision(5) << timeInexact << "s, "
                    << "Iters: " << std::setw(4) << iters << ", "
                    << "Grad: "  << std::scientific << std::setprecision(12) << std::setw(14) << gradNorm
                    << ", Value: " << std::scientific << std::setprecision(12) << optVal
                    << std::fixed << std::setprecision(5)   // restore for the rest
                    << ", Converged: " << conv
                    << ", SolvCalls: " << numSolverCalls
                    << ", AdjCalls: "  << numAdjointCalls
                    << COLOR_RESET << "          \n";


            }

            // CSV row
            csv << M << ","
                << std::setprecision(12) << std::scientific << tauR << ","
                << tauPsi << ","   // you can add << std::scientific here if you want consistent formatting
                << std::fixed << std::setprecision(8) << timeInexact << ","
                << std::boolalpha << conv << std::noboolalpha << ","
                << std::scientific << std::setprecision(12) << gradNorm << ","
                << std::scientific << std::setprecision(12) << optVal << ","
                << std::fixed << iters << ","
                << numSolverCalls << ","
                << numAdjointCalls << ","
                << "InexactGradient,"
                << settings_path
                << "\n";

            csv.flush();
        }

        std::cout << COLOR_GREEN << "✅ Saved results to " << results_path << COLOR_RESET << "\n";
        std::cout << COLOR_GREEN << "📄 Saved settings to " << settings_path << COLOR_RESET << "\n";
    }

    std::cout << COLOR_MAGENTA << "\n🎉 Sweep complete. See outputs/taur_inexact_sweep_log/ for files.\n" << COLOR_RESET;
    return 0;
}
