#include "LaplaceSimulator.hpp"
#include "ExactGradientOptimizer.hpp"
#include "OutputManager.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"

int main() {
    // --- Problem configuration ---
    double L = 1.0;
    int p = 2;
    int M = 10;
    arma::vec z0 = arma::vec({0.5, -1.0, 0.25});
    double t = 3.0 / (4.0 * (M + 1));

    std::cout << "========= M = " << M << " =========" << std::endl;

    // --- Create simulator ---
    LaplaceSimulator simulator(L, M, p, AdjointMethod::ITERATIVE);

    // --- Optimization settings ---
    OptSettings settings(z0, t);  // Uses constant step size constructor

    // --- Create optimizer and status ---
    ExactGradientOptimizer optimizer(simulator, settings);
    OptStatus status;

    // --- Run optimization ---
    optimizer.optimize(status);

    // --- Register outputs ---
    OutputManager outputManager("outputs");
    outputManager.registerObject(OutputRole::Input, std::make_shared<OptSettings>(settings));
    outputManager.registerObject(OutputRole::Output, std::make_shared<OptStatus>(status));
    outputManager.saveAll();

    // --- Print summary to console ---
    std::cout << status;

    return 0;
}
