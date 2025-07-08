#include "LaplaceSimulator.hpp"
#include "InexactBFGSOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"
#include <iostream>

int main() {
    double L = 1.0;
    int p = 2;
    arma::vec z0 = arma::vec({0.5, -1.0, 0.25});
    for (int M = 8; M <= 65; ++M) {
        std::cout << "========= M = " << M << " =========" << std::endl;

        // --- Create simulator ---
        LaplaceSimulator simulator(L, M, p, AdjointMethod::ITERATIVE);

        // --- Optimization settings ---
        double t = 3.75 / (4.0 * (M + 1));
        OptSettings settings(z0, t);  // Uses constant step size constructor

        // --- Create optimizer and status ---
        InexactBFGSOptimizer optimizer(simulator, settings);
        OptStatus status;

        // --- Run optimization ---
        optimizer.optimize(status);

        // --- Print results ---
        std::cout << status;
    }

    return 0;
}