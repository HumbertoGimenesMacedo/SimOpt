#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <vector>
#include <cmath>
#include <algorithm>

#include "SecondOrderSimulator.hpp"
#include "InexactBFGSOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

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

static double gamma1_scaled(int M) {
    const double c = 14.34267707191649; // from (M=16,64) fit
    const double alpha = 0.62;
    return 0.95 * c * std::pow((double)M, alpha); // safety below knee
}

int main() {
    fs::create_directories("outputs/BFGS_M_sweep2");

    // Problem/setup constants
    const double L = 1.0;
    const int    nP = 12;
    const double stepSize = 1.15 / nP;
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};

    // ----- Fixed tolerances (gamma_1 = tauR, gamma_2 = tauPsi) -----
//    const double gamma_1 = 6.025595860743576;  // tauR
  //  const double gamma_2 = 5.888436553555889;  // tauPsi setTauPsiInit(5.865e-02);
  //  setTauRInit(1.825e-03);

    double gamma_1 = 1e-3;//60.0;//1.0;//0.97*21.24 * pow(16, 0.5194);//pow(10, 0.6);
    double gamma_2 = 1e-3;//3.0;///1e-1;//0.322 * pow(16, 0.453);//pow(10, 0.56);

    // Tagged file paths for this single pair
    const std::string g1_tok = sci_token(gamma_1, 8);
    const std::string g2_tok = sci_token(gamma_2, 8);

    const std::string base_dir      = "outputs/BFGS_M_sweep2/";
    const std::string settings_path = base_dir + "settings_gamma1=" + g1_tok +
                                      "_gamma2=" + g2_tok + ".csv";
    const std::string results_path  = base_dir + "results_gamma1=" + g1_tok +
                                      "_gamma2=" + g2_tok + ".csv";

    // Save OptSettings prototype (for reference)
    {
        OptSettings settings(z0, stepSize);
        settings.setGradTol(1e-6);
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
    csv << "M,gamma_1(g=TauR),gamma_2(g=TauPsi),TimeInexact,ConvergedInexact,"
           "OptGradNorm,OptValue,OptIterations,NumSolverCalls,NumAdjointCalls,Method,SettingsPath\n";

    std::cout << COLOR_CYAN
              << "\n=== Fixed pair (gamma_1 = " << std::scientific << std::setprecision(6) << gamma_1
              << ", gamma_2 = " << gamma_2 << ") ===" << COLOR_RESET << "\n"
              << std::fixed << std::setprecision(5);

    // Run for M = 16..128 (inclusive)
    for (int M = 16; M <= 16; ++M) {
        std::cout << COLOR_MAGENTA << "▶ Running M = " << M << "..." << COLOR_RESET << std::flush;

        // Simulator + settings
        SecondOrderSimulator sim(M, L, nP);

        OptSettings settings(z0, stepSize);
        settings.setGradTol(1e-6);
        //double gamma_1 = 0.97*21.24 * pow(M, 0.5194);
        //double gamma_2 = 0.5;//std::min(1.8, 0.322 * pow(M, 0.453));
        settings.setTauRInit(gamma_1);   // tauR = gamma_1
        settings.setTauPsiInit(gamma_2); // tauPsi = gamma_2

        // Optimizer with constant decays
        InexactBFGSOptimizer<arma::vec> opt(sim, settings);
        opt.setPrimalToleranceDecay (DecayFunctions::constant(gamma_1));
        opt.setAdjointToleranceDecay(DecayFunctions::constant(gamma_2));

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
            std::cout << "\r" << COLOR_YELLOW << "  📐 Inexact : "
                      << "M=" << std::setw(3) << M << ", "
                      << "Time: "  << std::setw(9) << std::fixed << std::setprecision(5) << timeInexact << "s, "
                      << "Iters: " << std::setw(5) << iters << ", "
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
            << "InexactGradient,"
            << settings_path
            << "\n";
        csv.flush();
    }

    std::cout << COLOR_GREEN << "✅ Saved results to " << results_path << COLOR_RESET << "\n";
    std::cout << COLOR_GREEN << "📄 Saved settings to " << settings_path << COLOR_RESET << "\n";
    std::cout << COLOR_MAGENTA << "\n🎉 Fixed-pair sweep complete. See outputs/gamma_pair_sweep_log/ for files.\n" << COLOR_RESET;

    return 0;
}
