#include "InexactGradientOptimizer.hpp"
#include "HistoryLogger.hpp"
#include "OptStatus.hpp"
#include "OptSettings.hpp"
#include <chrono>
#include <iostream>
#include <limits>
#include <cmath>

InexactGradientOptimizer::InexactGradientOptimizer(Simulator& simulator,
                                                   const OptSettings& settings)
    : SimulationBasedOptimizer(simulator, settings) {}


void InexactGradientOptimizer::optimize(OptStatus& status) {

    // === [1] Initialization of Optimization State ===
    arma::vec z     = settings_.z0_;                         // Current design variable
    arma::vec zPrev = z;                                     // Previous design variable
    arma::mat uBar  = simulator_.createZeroState();          // State vector (e.g., solution of PDE)
    arma::vec gradBar(simulator_.getDesignDim(), arma::fill::zeros); // Gradient (adjoint)

    // === [2] Norms, Objective, Residuals ===
    double gradBarNorm     = 0.0;        // Current gradient norm
    double gradBarNormPrev = 0.0;        // Previous gradient norm
    double adjointResidual = 0.0;        // Adjoint residual (returned from adjoint solve)
    double gradBarNorm0       = -1.0;       // Gradient norm at iteration 0 (used for convergence)
    double f               = 0.0;        // Objective value

    // === [3] Solver tracking ===
    SolverStatus solverStatus;

    // === [4] Iteration counters and history ===
    int k = 0;
    status.numSolverCalls  = 0;
    status.numAdjointCalls = 0;

    HistoryLogger logger(status, settings_.maxIters_);
    auto globalStartTime = Clock::now();

    // === [5] Optimization Loop ===
    while (true) {
        logger.startTimer();

        int solverCallsThisIter  = 0;
        int adjointCallsThisIter = 0;

        // --- Solve primal and adjoint equations inexactly ---
        solveInexactPrimalAndAdjoint(z, uBar, gradBar, gradBarNorm, solverStatus,
                                     solverCallsThisIter, adjointCallsThisIter,
                                     k, gradBarNormPrev, settings_, adjointResidual);

        // --- Update total call counters ---
        status.numSolverCalls  += solverCallsThisIter;
        status.numAdjointCalls += adjointCallsThisIter;

        // --- Evaluate and log objective function ---
        logger.computeObjective(f, uBar, z, simulator_);
        logger.store(k, f, gradBarNorm, solverCallsThisIter, adjointCallsThisIter);

        // --- Check convergence ---
        if (checkConvergence(gradBarNorm, gradBarNorm0, k, globalStartTime, status, logger)) {
            break;
        }

        // --- Compute steepest descent direction ---
        arma::vec p = -stepFunc_(k) * gradBar;

        // --- Update design variable and memory ---
        zPrev           = z;
        z              += p;
        gradBarNormPrev = gradBarNorm;

        if (k == 0) {
            gradBarNorm0 = gradBarNorm;
        }

        logger.storeTime(k);  // Store time for current iteration
        ++k;
    }

    // === [6] Finalize and store results ===
    logger.trim(k + 1);

    status.optVector            = z;
    status.optIterations        = k;
    status.optTime              = std::chrono::duration<double>(Clock::now() - globalStartTime).count();
    status.optGradNorm          = gradBarNorm;
    simulator_.evaluateObjective(uBar, z, f);
    status.optValue = f;
    status.algorithmType        = OptStatus::AlgorithmType::Inexact;
    status.finalResidualNorm    = solverStatus.getFinalResidualNorm();
    status.finalAdjointResidual = adjointResidual;
}
