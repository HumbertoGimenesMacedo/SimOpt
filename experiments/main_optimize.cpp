#include "LaplaceSimulator.hpp"
#include "InexactBFGSOptimizer.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"
#include <iostream>

int main() {
     // --- Simulation parameters ---
    double L = 1.0;
    int M = 32;
    int p = 2;

    // --- Create simulator ---
    LaplaceSimulator simulator(L, M, p, AdjointMethod::ITERATIVE);

    // --- Optimization settings ---
    arma::vec z0 = arma::vec({0.5, -1.0, 0.25});
  

    double t = 3.75 / (4.0 * (M + 1));

    OptSettings settings(z0, t);  // Uses constant step size constructor
    std::cout  << settings;

    // --- Create optimizer and status ---
    InexactBFGSOptimizer optimizer(simulator, settings);
    

    // --- Run optimization ---
    OptStatus status;
    optimizer.optimize(status);

    // --- Print results ---
    std::cout << status << std::endl;
    
    return 0;
}