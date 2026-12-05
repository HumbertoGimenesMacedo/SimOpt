#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <fstream>
#include <sstream>
#include <cmath>

#include "SecondOrderSimulator.hpp"
#include "InexactBFGSOptimizer.hpp"
#include "InexactGradientOptimizer.hpp"
#include "DecayFunctions.hpp"
#include "OutputManager.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

double computeGradientSmoothness(const std::vector<double>& gradNorms) {
    if (gradNorms.size() < 3) return 0.0;
    double sum = 0.0;
    for (size_t k = 1; k + 1 < gradNorms.size(); ++k) {
        double diff = gradNorms[k + 1] - 2 * gradNorms[k] + gradNorms[k - 1];
        sum += std::abs(diff);
    }
    return sum / static_cast<double>(gradNorms.size() - 2);
}

struct DecayCombo {
    std::string name;
    std::function<double(int)> primalDecay;
    std::function<double(int)> adjointDecay;
};

std::vector<DecayCombo> generatePrimalDecayCombos() {
    std::vector<DecayCombo> combos;
    auto adjointDecay = DecayFunctions::logDecay(1.0);  // fixed


    // Log-log decay: A / log(log(k + 3))
    for (int exp = 0; exp <= 6; ++exp) {
        double A = std::pow(10.0, exp);
        std::ostringstream oss;
        oss << "loglog1e" << exp;
        combos.push_back({oss.str(), DecayFunctions::logLogDecay(A), adjointDecay});
    }

    // Polynomial decay
    for (double alpha : {0.5, 1.0, 2.0}) {
        std::ostringstream oss;
        oss << "poly" << alpha;
        combos.push_back({oss.str(), DecayFunctions::polyDecay(alpha), adjointDecay});
    }

    // Exponential decay: A * exp(-βk)
    for (double A : {1.0, 10.0}) {
        for (double beta : {0.05, 0.1, 0.2}) {
            std::ostringstream oss;
            oss << "expA" << A << "_b" << beta;
            combos.push_back({oss.str(), DecayFunctions::exponentialDecay(A, beta), adjointDecay});
        }
    }

    

    // Cosine decay: A * exp(-αk) * (0.5 + 0.5cos(πk/T))
    for (double A : {1.0, 10.0}) {
        for (int T : {10, 20}) {
            for (double alpha : {0.01, 0.02}) {
                std::ostringstream oss;
                oss << "cosA" << A << "_T" << T << "_a" << alpha;
                combos.push_back({oss.str(), DecayFunctions::cosineDecay(A, T, alpha), adjointDecay});
            }
        }
    }

    return combos;
}

int main() {
    const int M = 32;
    const double L = 1.0;
    const int nP = 12;
    const double stepSize = 1.15 / nP;
    const arma::vec z0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};

    auto combos = generatePrimalDecayCombos();

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "DecayCombo, Converged, Iterations, Time(s), GradSmoothness, SolverCalls, AdjointCalls\n";

    std::ofstream csv("outputs/experiment_primal_decay.csv");
    csv << "DecayCombo,Converged,Iterations,Time(s),GradSmoothness,SolverCalls,AdjointCalls\n";

    for (const auto& combo : combos) {
        SecondOrderSimulator sim(M, L, nP);
        OptSettings settings(z0, stepSize);
        settings.setTauRInit(1e-4);
        settings.setTauPsiInit(1e-4);
        settings.setGradTol(1e-6);

        InexactGradientOptimizer<arma::vec> optimizer(sim, settings);
        optimizer.setPrimalToleranceDecay(combo.primalDecay);
        optimizer.setAdjointToleranceDecay(combo.adjointDecay);

        OutputManager output("outputs/decay/", "primal_" + combo.name);
        output.registerObject(OutputRole::Input, std::make_shared<OptSettings>(settings));

        OptStatus status;
        optimizer.optimize(status);

        bool ok = status.getIsOptConverged();
        int iterations = status.getOptIterations();
        double time = status.getOptTime();
        double S = computeGradientSmoothness(status.getGradNormHistory());
        int solverCalls = status.getNumSolverCalls();
        int adjointCalls = status.getNumAdjointCalls();

        std::cout << combo.name << ", "
                  << (ok ? "Yes" : "No") << ", "
                  << iterations << ", "
                  << time << ", "
                  << S << ", "
                  << solverCalls << ", "
                  << adjointCalls << "\n";

        csv << combo.name << ","
            << (ok ? "Yes" : "No") << ","
            << iterations << ","
            << time << ","
            << S << ","
            << solverCalls << ","
            << adjointCalls << "\n";
        csv.flush();

        output.registerObject(OutputRole::Output, std::make_shared<OptStatus>(status));
        output.saveAll();
        output.generatePlotInfo();
        output.runPostProcessing();

        #ifdef HISTORY
            output.generateMarkdownReport();
        #endif

        
    }

    csv.close();
    return 0;
}
