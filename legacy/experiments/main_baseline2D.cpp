// #include <iostream>
// #include <iomanip>
// #include <fstream>
// #include <filesystem>
// #include <sstream>
// #include <vector>
// #include <cmath>
// #include <algorithm>

// #include "LaplaceSimulator.hpp"
// #include "ExactGradientOptimizer.hpp"
// #include "OptSettings.hpp"
// #include "OptStatus.hpp"

// // ANSI color codes
// #define COLOR_RESET   "\033[0m"
// #define COLOR_GREEN   "\033[32m"
// #define COLOR_CYAN    "\033[36m"
// #define COLOR_MAGENTA "\033[35m"

// namespace fs = std::filesystem;

// int main() {
//     fs::create_directories("outputs/Laplace_ExactBaseline");

//     // ----- Problem/setup constants (Laplace) -----
//     const double L = 1.0;
//     const int    p = 2;                    // polynomial degree / stencil param
//     const arma::vec z0 = {0.5, -1.0, 0.25}; // initial design
//     const double gradTol = 1e-6;

//     const std::string base_dir     = "outputs/Laplace_ExactBaseline/";
//     const std::string results_path = base_dir + "results_exact.csv";

//     // Open results CSV
//     std::ofstream csv(results_path);
//     if (!csv) {
//         std::cerr << "Failed to open results CSV at " << results_path << "\n";
//         return 1;
//     }
//     csv << "M,TimeExact,ConvergedExact,GradExact,ValueExact,"
//            "ItersExact,SolverCallsExact,AdjointCallsExact,AdjointMethod\n";

//     std::cout << COLOR_CYAN
//               << "\n=== Laplace ExactGradientOptimizer Baseline ==="
//               << COLOR_RESET << "\n"
//               << std::fixed << std::setprecision(5);

//     // Run for M = 16..128 (inclusive)
//     for (int M = 16; M <= 128; ++M) {
//         std::cout << COLOR_MAGENTA << "▶ Running M = " << M << "..."
//                   << COLOR_RESET << std::flush;

//         // Time step like your Laplace example
//         double t = 3.5 / (4.0 * (M + 1));

//         // Simulator + settings (ITERATIVE adjoint, as in your example)
//         LaplaceSimulator sim(L, M, p, AdjointMethod::ITERATIVE);

//         OptSettings settings(z0, t);
//         settings.setGradTol(gradTol);

//         // ---- Exact Gradient Optimizer ----
//         ExactGradientOptimizer<arma::mat> exactOpt(sim, settings);
//         OptStatus st;
//         exactOpt.optimize(st);

//         // Pull metrics
//         const double timeExact      = st.getOptTime();
//         const bool   convExact      = st.getIsOptConverged();
//         const double gradNormExact  = st.getOptGradNorm();
//         const double optValExact    = st.getOptValue();
//         const int    itersExact     = st.getOptIterations();
//         const int    solvCallsExact = st.getNumSolverCalls();
//         const int    adjCallsExact  = st.getNumAdjointCalls();

//         // Console line
//         std::cout << "\r" << COLOR_GREEN << "  🧮 Exact : "
//                   << "M=" << std::setw(3) << M << ", "
//                   << "t=" << std::setw(10) << std::setprecision(6) << t << ", "
//                   << "Time=" << std::setw(9) << std::fixed << std::setprecision(5) << timeExact << "s, "
//                   << "Iters=" << std::setw(6) << itersExact << ", "
//                   << "Grad=" << std::scientific << std::setprecision(12) << gradNormExact
//                   << ", Value=" << optValExact
//                   << std::fixed << std::setprecision(5)
//                   << ", Converged=" << std::boolalpha << convExact << std::noboolalpha
//                   << ", SolvCalls=" << solvCallsExact
//                   << ", AdjCalls=" << adjCallsExact
//                   << COLOR_RESET << "\n";

//         // CSV row
//         csv << M << ","
//             << std::fixed << std::setprecision(8) << timeExact << ","
//             << std::boolalpha << convExact << std::noboolalpha << ","
//             << std::scientific << std::setprecision(12) << gradNormExact << ","
//             << optValExact << ","
//             << itersExact << ","
//             << solvCallsExact << ","
//             << adjCallsExact << ","
//             << "ITERATIVE"
//             << "\n";
//         csv.flush();
//     }

//     std::cout << COLOR_GREEN
//               << "✅ Saved results to " << results_path
//               << COLOR_RESET << "\n";

//     return 0;
// }

#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>

#include "LaplaceSimulator.hpp"
#include "ExactGradientOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

#define COLOR_RESET   "\033[0m"
#define COLOR_GREEN   "\033[32m"
#define COLOR_YELLOW  "\033[33m"
#define COLOR_CYAN    "\033[36m"
#define COLOR_MAGENTA "\033[35m"

namespace fs = std::filesystem;

static inline double percentReduction(double faster, double slower) {
    return 100.0 * (slower - faster) / std::max(slower, 1e-16);
}

int main() {
    // === output directory (renamed) ===
    fs::create_directories("outputs/laplace_inexact_vs_exact");

    const double L = 1.0;
    const int    p = 2;
    const arma::vec z0 = {0.5, 1.0, 0.25};
    const double gradTol = 1e-6;

    // ---- Constant decays for the inexact run ----
    const double gamma1 = 60.0;  // tauR
    const double gamma2 = 3.0;   // tauPsi

    std::ofstream csv("outputs/laplace_inexact_vs_exact/results.csv");
    if (!csv) {
        std::cerr << "Failed to open outputs/laplace_inexact_vs_exact/results.csv\n";
        return 1;
    }
    csv << "M,"
           "TimeInexact,TimeExact,"
           "ConvergedInexact,ConvergedExact,"
           "ItersInexact,ItersExact,"
           "GradInexact,GradExact,"
           "ValueInexact,ValueExact,"
           "PercRed_Inexact_vs_Exact\n";

    std::cout << COLOR_CYAN
              << "\n=== Laplace: Inexact Gradient (gamma1=60, gamma2=3, constant) vs Exact ===\n"
              << COLOR_RESET << std::fixed << std::setprecision(5);

    for (int M = 16; M <= 128; ++M) {
        const double t = 3.5 / (4.0 * (M + 1));
        std::cout << COLOR_MAGENTA << "▶ Running M = " << M << "..." << COLOR_RESET << std::flush;

        // =========================
        // Inexact Gradient
        // =========================
        LaplaceSimulator simInex(L, M, p, AdjointMethod::ITERATIVE);
        OptSettings setInex(z0, t);
        setInex.setGradTol(gradTol);
        setInex.setTauRInit(gamma1);
        setInex.setTauPsiInit(gamma2);

        InexactGradientOptimizer<arma::mat> inexactOpt(simInex, setInex);
        inexactOpt.setPrimalToleranceDecay (DecayFunctions::constant(gamma1));
        inexactOpt.setAdjointToleranceDecay(DecayFunctions::constant(gamma2));

        OptStatus stInex;
        inexactOpt.optimize(stInex);

        const double timeInex   = stInex.getOptTime();
        const bool   convInex   = stInex.getIsOptConverged();
        const int    itInex     = stInex.getOptIterations();
        const double gradInex   = stInex.getOptGradNorm();
        const double valInex    = stInex.getOptValue();

        std::cout << "\r" << COLOR_YELLOW << "  📐 Inexact : "
                  << "M=" << std::setw(3) << M << ", "
                  << "t=" << std::setw(10) << std::setprecision(6) << t << ", "
                  << "Time=" << std::setw(9) << std::fixed << std::setprecision(5) << timeInex << "s, "
                  << "Iters=" << std::setw(6) << itInex << ", "
                  << "Grad=" << std::scientific << std::setprecision(12) << gradInex
                  << ", Value=" << valInex
                  << std::fixed << std::setprecision(5)
                  << ", Converged=" << std::boolalpha << convInex << std::noboolalpha
                  << COLOR_RESET << "\n";

        // =========================
        // Exact Gradient
        // =========================
        LaplaceSimulator simEx(L, M, p, AdjointMethod::ITERATIVE);
        OptSettings setEx(z0, t);
        setEx.setGradTol(gradTol);

        ExactGradientOptimizer<arma::mat> exactOpt(simEx, setEx);
        OptStatus stEx;
        exactOpt.optimize(stEx);

        const double timeEx   = stEx.getOptTime();
        const bool   convEx   = stEx.getIsOptConverged();
        const int    itEx     = stEx.getOptIterations();
        const double gradEx   = stEx.getOptGradNorm();
        const double valEx    = stEx.getOptValue();

        std::cout << COLOR_GREEN << "  🧮 Exact   : "
                  << "M=" << std::setw(3) << M << ", "
                  << "t=" << std::setw(10) << std::setprecision(6) << t << ", "
                  << "Time=" << std::setw(9) << std::fixed << std::setprecision(5) << timeEx << "s, "
                  << "Iters=" << std::setw(6) << itEx << ", "
                  << "Grad=" << std::scientific << std::setprecision(12) << gradEx
                  << ", Value=" << valEx
                  << std::fixed << std::setprecision(5)
                  << ", Converged=" << std::boolalpha << convEx << std::noboolalpha
                  << COLOR_RESET << std::endl;

        // % reduction (inexact vs exact; positive means inexact faster)
        const double percRed = percentReduction(timeInex, timeEx);

        std::cout << COLOR_MAGENTA
                  << "    ➡ % Reduction Inexact vs Exact: "
                  << std::setw(6) << std::fixed << std::setprecision(2)
                  << percRed << "%" << COLOR_RESET << "\n";

        // CSV row
        csv << M << ","
            << std::fixed << std::setprecision(8) << timeInex << ","
            << timeEx << ","
            << std::boolalpha << convInex << "," << convEx << std::noboolalpha << ","
            << itInex << "," << itEx << ","
            << std::scientific << std::setprecision(12) << gradInex << ","
            << gradEx << ","
            << valInex << "," << valEx << ","
            << std::fixed << std::setprecision(6) << percRed
            << "\n";
        csv.flush();
    }

    std::cout << COLOR_MAGENTA
              << "\n✅ Results saved to outputs/laplace_inexact_vs_exact/results.csv\n"
              << COLOR_RESET;

    return 0;
}
