#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>

#include "SecondOrderSimulator.hpp"
#include "ExactGradientOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "InexactBFGSOptimizer.hpp"

// ANSI color codes
#define COLOR_RESET   "\033[0m"
#define COLOR_GREEN   "\033[32m"
#define COLOR_YELLOW  "\033[33m"
#define COLOR_CYAN    "\033[36m"
#define COLOR_MAGENTA "\033[35m"

double percentReduction(double faster, double slower) {
    return 100.0 * (slower - faster) / slower;
}

int main() {
    namespace fs = std::filesystem;
    fs::create_directories("outputs/comparison");

    const double L = 1.0;
    const int nP = 12;
    const double stepSize = 1.15 / nP;
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};

    std::ofstream csvFile("outputs/comparison/optimizer_comparison.csv");
    csvFile << "M,TimeBFGS,TimeInexact,TimeExact,ConvergedBFGS,ConvergedInexact,ConvergedExact,"
            << "PercRed_BFGS_Inexact,PercRed_Inexact_Exact,PercRed_BFGS_Exact\n";

    for (int M = 16; M <= 128; ++M) {
        std::cout << COLOR_MAGENTA << "▶ Running M = " << M << "...\n" << COLOR_RESET << std::flush;

        // === BFGS ===
        SecondOrderSimulator simBFGS(M, L, nP);
        OptSettings settingsBFGS(z0, stepSize);
        settingsBFGS.setGradTol(1e-6);

        InexactBFGSOptimizer<arma::vec> bfgsOpt(simBFGS, settingsBFGS);
        bfgsOpt.setPrimalToleranceDecay(DecayFunctions::logLogDecay(1e5));
        bfgsOpt.setAdjointToleranceDecay(DecayFunctions::logDecay(1e-4));

        OptStatus statusBFGS;
        bfgsOpt.optimize(statusBFGS);

        // === Inexact Gradient ===
        SecondOrderSimulator simInexact(M, L, nP);
        OptSettings settingsInexact(z0, stepSize);
        settingsInexact.setGradTol(1e-6);

        InexactGradientOptimizer<arma::vec> inexactOpt(simInexact, settingsInexact);
        inexactOpt.setPrimalToleranceDecay(DecayFunctions::logLogDecay(1e5));
        inexactOpt.setAdjointToleranceDecay(DecayFunctions::logDecay(1e-4));

        OptStatus statusInexact;
        inexactOpt.optimize(statusInexact);

        // === Exact Gradient ===
        SecondOrderSimulator simExact(M, L, nP);
        OptSettings settingsExact(z0, stepSize);
        settingsExact.setGradTol(1e-6);

        ExactGradientOptimizer<arma::vec> exactOpt(simExact, settingsExact);
        OptStatus statusExact;
        exactOpt.optimize(statusExact);

        // === Times & Reductions ===
        double timeBFGS    = statusBFGS.getOptTime();
        double timeInexact = statusInexact.getOptTime();
        double timeExact   = statusExact.getOptTime();

        double percRed_BFGS_Inexact  = percentReduction(timeBFGS, timeInexact);
        double percRed_Inexact_Exact = percentReduction(timeInexact, timeExact);
        double percRed_BFGS_Exact    = percentReduction(timeBFGS, timeExact);

        // === FANCY PRINT ===
        std::cout << std::fixed << std::setprecision(5);
        std::cout << COLOR_CYAN << "  🧩 BFGS    : "
                  << "Time: " << std::setw(8) << timeBFGS << "s, "
                  << "Iters: " << std::setw(4) << statusBFGS.getOptIterations() << ", "
                  << "Converged: " << statusBFGS.getIsOptConverged() << COLOR_RESET << "\n";

        std::cout << COLOR_YELLOW << "  📐 Inexact : "
                  << "Time: " << std::setw(8) << timeInexact << "s, "
                  << "Iters: " << std::setw(4) << statusInexact.getOptIterations() << ", "
                  << "Converged: " << statusInexact.getIsOptConverged() << COLOR_RESET << "\n";

        std::cout << COLOR_GREEN << "  🧮 Exact   : "
                  << "Time: " << std::setw(8) << timeExact << "s, "
                  << "Iters: " << std::setw(4) << statusExact.getOptIterations() << ", "
                  << "Converged: " << statusExact.getIsOptConverged() << COLOR_RESET << "\n";

        std::cout << COLOR_MAGENTA
                  << "    ➡ % Reduction BFGS vs Inexact : " << std::setw(6) << percRed_BFGS_Inexact << "%\n"
                  << "    ➡ % Reduction Inexact vs Exact: " << std::setw(6) << percRed_Inexact_Exact << "%\n"
                  << "    ➡ % Reduction BFGS vs Exact   : " << std::setw(6) << percRed_BFGS_Exact << "%\n"
                  << COLOR_RESET << std::flush;

        // === Save CSV ===
        csvFile << M << ","
                << timeBFGS << ","
                << timeInexact << ","
                << timeExact << ","
                << statusBFGS.getIsOptConverged() << ","
                << statusInexact.getIsOptConverged() << ","
                << statusExact.getIsOptConverged() << ","
                << percRed_BFGS_Inexact << ","
                << percRed_Inexact_Exact << ","
                << percRed_BFGS_Exact << "\n";

        csvFile.flush();
    }

    csvFile.close();
    std::cout << COLOR_MAGENTA << "\n✅ Comparison results saved to outputs/comparison/optimizer_comparison.csv\n"
              << COLOR_RESET;

    return 0;
}
