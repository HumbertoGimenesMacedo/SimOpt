#include "ExactGradientOptimizer.hpp"
#include "SolverStatus.hpp"
#include "HistoryLogger.hpp"
#include "OptStatus.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>

ExactGradientOptimizer::ExactGradientOptimizer(Simulator& simulator,
                                               const OptSettings& settings)
    : SimulationBasedOptimizer(simulator, settings) {}

void ExactGradientOptimizer::optimize(OptStatus& status) {
    // === Design variable and memory ===
    arma::vec z     = settings_.z0_;

    // === Create and reuse simulator state (primal solution) ===
    arma::mat u = simulator_.createZeroState();

    // === Gradient and residuals ===
    arma::vec grad(simulator_.getDesignDim(), arma::fill::zeros);
    double gradNorm       = 0.0;
    double gradNorm0      = -1.0;
    double adjointResidual = 0.0;
    SolverStatus primalStatus;

    // === Optimization parameters ===
    const double tauR      = 1e-6;
    const double tauPsi    = 1e-6;
    int k = 0;

    // === Logging and bookkeeping ===
    double f = 0.0;
    HistoryLogger logger(status, settings_.maxIters_);
    status.numSolverCalls   = 0;
    status.numAdjointCalls  = 0;

    auto globalStartTime = Clock::now();

    // === Optimization Loop ===
    while (true) {
        logger.startTimer();

        // --- Evaluate gradient and update primal state ---
        simulator_.evaluateGradient(z, tauR, tauPsi, u, grad, adjointResidual, primalStatus);
        ++status.numSolverCalls;
        ++status.numAdjointCalls;

        gradNorm = arma::norm(grad, 2);

        // --- Store current iteration data ---
        logger.computeObjective(f, u, z, simulator_);
        logger.store(k, f, gradNorm, 1, 1);

        // --- Check convergence ---
        if (checkConvergence(gradNorm, gradNorm0, k, globalStartTime, status, logger)) {

            break;
        }

        // --- Gradient descent step ---
        arma::vec p = -stepFunc_(k) * grad;

        // --- Update design variable and memory ---
        z += p;
        if (k == 0) gradNorm0 = gradNorm;

        logger.storeTime(k);
        ++k;
    }

    // === Final assignments ===
    logger.trim(k + 1);
    status.optVector            = z;
    status.optIterations        = k;
    status.optTime              = std::chrono::duration<double>(Clock::now() - globalStartTime).count();
    status.optGradNorm          = gradNorm;
    status.algorithmType        = OptStatus::AlgorithmType::Exact;
    simulator_.evaluateObjective(u, z, f);
    status.optValue             = f;
    status.finalResidualNorm    = primalStatus.getFinalResidualNorm();
    status.finalAdjointResidual = adjointResidual;
}