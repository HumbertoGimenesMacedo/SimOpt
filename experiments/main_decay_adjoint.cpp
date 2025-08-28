#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <fstream>
#include <sstream>
#include <cmath>
#include <string>

#include "SecondOrderSimulator.hpp"
#include "InexactGradientOptimizer.hpp"
#include "DecayFunctions.hpp"
#include "OutputManager.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

#define COLOR_GREEN  "\033[32m"
#define COLOR_RESET  "\033[0m"

double computeGradientSmoothness(const std::vector<double>& gradNorms) {
    if (gradNorms.size() < 3) return 0.0;
    double sum = 0.0;
    for (size_t k = 1; k + 1 < gradNorms.size(); ++k) {
        double diff = gradNorms[k + 1] - 2 * gradNorms[k] + gradNorms[k - 1];
        sum += std::abs(diff);
    }
    return sum / static_cast<double>(gradNorms.size() - 2);
}

int main() {
    const int M = 32;
    const double L = 1.0;
    const int nP = 12;
    const double stepSize = 1.15 / nP;
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};

    std::string decayType = "constant";  // Options: constant, poly, log, loglog, exp, cosine

    std::vector<double> adjointValues = {1e-1, 1e-2, 1e-3, 1e-4, 1e-5};
    std::vector<double> primalValues;
    std::vector<int> exponents = {1, 2, 3, 4, 5, 6};

    if (decayType == "log" || decayType == "loglog") {
        primalValues = {1e5, 1e4, 1e3, 1e2, 1e1, 1e0};
    } else if (decayType == "constant") {
        for (int e : exponents)
            primalValues.push_back(std::pow(10.0, -e));
    } else {
        primalValues = adjointValues;
    }

    std::ostringstream filename;
    filename << "outputs/experiment_" << decayType << "_grid.csv";
    std::ofstream csv(filename.str());
    csv << "f(k),g(k),tauRInit,tauPsiInit,Converged,Iterations,Time(s),GradSmoothness,SolverCalls,AdjointCalls\n";

    std::cout << std::fixed << std::setprecision(5);
    std::cout << std::left
              << std::setw(28) << "f(k)"
              << std::setw(28) << "g(k)"
              << std::setw(14) << "tauRInit"
              << std::setw(14) << "tauPsiInit"
              << std::setw(12) << "Converged"
              << std::setw(12) << "Iter"
              << std::setw(12) << "Time(s)"
              << std::setw(14) << "GradSmooth"
              << std::setw(14) << "SolverCalls"
              << std::setw(14) << "AdjointCalls"
              << "\n";

    for (double pVal : primalValues) {
        for (double aVal : adjointValues) {
            std::function<double(int)> primalDecay;
            std::function<double(int)> adjointDecay;
            std::string fLabel, gLabel;

            if (decayType == "constant") {
                primalDecay = DecayFunctions::constant(pVal);
                adjointDecay = DecayFunctions::constant(aVal);
                fLabel = std::to_string(pVal);
                gLabel = std::to_string(aVal);
            } else if (decayType == "poly") {
                primalDecay = DecayFunctions::polyDecay(pVal);
                adjointDecay = DecayFunctions::polyDecay(aVal);
                fLabel = "1/(k+1)^" + std::to_string(pVal);
                gLabel = "1/(k+1)^" + std::to_string(aVal);
            } else if (decayType == "log") {
                primalDecay = DecayFunctions::logDecay(pVal);
                adjointDecay = DecayFunctions::logDecay(aVal);
                fLabel = "B=" + std::to_string(pVal) + "/log(k+3)";
                gLabel = "B=" + std::to_string(aVal) + "/log(k+3)";
            } else if (decayType == "loglog") {
                primalDecay = DecayFunctions::logLogDecay(pVal);
                adjointDecay = DecayFunctions::logLogDecay(aVal);
                fLabel = "A=" + std::to_string(pVal) + "/log(log(k+3))";
                gLabel = "A=" + std::to_string(aVal) + "/log(log(k+3))";
            } else if (decayType == "exp") {
                primalDecay = DecayFunctions::exponentialDecay(1.0, pVal);
                adjointDecay = DecayFunctions::exponentialDecay(1.0, aVal);
                fLabel = "exp(-" + std::to_string(pVal) + "k)";
                gLabel = "exp(-" + std::to_string(aVal) + "k)";
            } else if (decayType == "cosine") {
                int T = 20;
                primalDecay = DecayFunctions::cosineDecay(1.0, T, pVal);
                adjointDecay = DecayFunctions::cosineDecay(1.0, T, aVal);
                fLabel = "cos(T=20,a=" + std::to_string(pVal) + ")";
                gLabel = "cos(T=20,a=" + std::to_string(aVal) + ")";
            }

            SecondOrderSimulator sim(M, L, nP);
            OptSettings settings(z0, stepSize);
            double tauRInit = 5e-4;
            double tauPsiInit = 1e-3;
            settings.setTauRInit(tauRInit);
            settings.setTauPsiInit(tauPsiInit);
            settings.setGradTol(1e-6);

            InexactGradientOptimizer<arma::vec> optimizer(sim, settings);
            optimizer.setPrimalToleranceDecay(primalDecay);
            optimizer.setAdjointToleranceDecay(adjointDecay);

            OptStatus status;
            optimizer.optimize(status);

            bool ok = status.getIsOptConverged();
            int iterations = status.getOptIterations();
            double time = status.getOptTime();
            double smoothness = computeGradientSmoothness(status.getGradNormHistory());
            int solverCalls = status.getNumSolverCalls();
            int adjointCalls = status.getNumAdjointCalls();

            std::cout << std::scientific;
            std::cout << std::left
                      << std::setw(28) << fLabel
                      << std::setw(28) << gLabel
                      << std::setw(14) << tauRInit
                      << std::setw(14) << tauPsiInit
                      << std::setw(12) << (ok ? "Yes" : "No")
                      << std::setw(12) << iterations
                      << COLOR_GREEN << std::setw(12) << time << COLOR_RESET
                      << std::setw(14) << smoothness
                      << std::setw(14) << solverCalls
                      << std::setw(14) << adjointCalls
                      << "\n";

            csv << fLabel << "," << gLabel << ","
                << std::setprecision(6) << std::scientific << tauRInit << ","
                << std::setprecision(6) << std::scientific << tauPsiInit << ","
                << (ok ? "Yes" : "No") << ","
                << iterations << ","
                << std::fixed << std::setprecision(6) << time << ","
                << smoothness << ","
                << solverCalls << ","
                << adjointCalls << "\n";
            csv.flush();
        }
        std::cout << std::string(160, '=') << "\n";
    }

    csv.close();
    return 0;
}
