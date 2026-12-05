#include "InexactGradientOptimizer.hpp"
#include "HistoryLogger.hpp"
#include "OptStatus.hpp"
#include "OptSettings.hpp"
#include <chrono>
#include <iostream>
#include <limits>
#include <cmath>

template <typename StateType>
InexactGradientOptimizer<StateType>::InexactGradientOptimizer(Simulator<StateType>& simulator,
                                                               const OptSettings& settings)
    : SimulationBasedOptimizer<StateType>(simulator, settings)
{
}

template <typename StateType>
void InexactGradientOptimizer<StateType>::optimize(OptStatus& status) {

    // === [1] Initialization of Optimization State ===
    arma::vec z     = this->settings_.z0_;                         // Current design variable
    arma::vec zPrev = z;                                     // Previous design variable
    StateType uBar = this->simulator_.createZeroState();         // State vector (e.g., solution of PDE)
    arma::vec gradBar(this->simulator_.getDesignDim(), arma::fill::zeros); // Gradient (adjoint)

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

    HistoryLogger<StateType> logger(status, this->settings_.maxIters_);
    auto globalStartTime = SimulationBasedOptimizer<StateType>::Clock::now();

    // === [5] Optimization Loop ===
    while (true) {
        logger.startTimer();

        int solverCallsThisIter  = 0;
        int adjointCallsThisIter = 0;

        // --- Solve primal and adjoint equations inexactly ---
        bool primalSuccess = this->solveInexactPrimalAndAdjoint(z, uBar, gradBar, gradBarNorm, solverStatus,
                                     solverCallsThisIter, adjointCallsThisIter,
                                     k, gradBarNormPrev, this->settings_, adjointResidual);
        
        if (!primalSuccess) {
            // Mark stop reason and convergence
            status.setOptStopReason(OptStatus::StopReason::PrimalFailure);
            status.setIsOptConverged(false);
            
            // Final state info
            status.optIterations = k;
            status.optTime = std::chrono::duration<double>(
                SimulationBasedOptimizer<StateType>::Clock::now() - globalStartTime
            ).count();
            
            status.optVector = z;
            status.optGradNorm = std::numeric_limits<double>::quiet_NaN();
            status.optValue = std::numeric_limits<double>::quiet_NaN();
            status.algorithmType = OptStatus::AlgorithmType::Inexact;
            status.finalResidualNorm = solverStatus.getFinalResidualNorm();
            status.finalAdjointResidual = adjointResidual;

            logger.storeTime(k);
            logger.store(k,
                        std::numeric_limits<double>::quiet_NaN(),  // objective
                        std::numeric_limits<double>::quiet_NaN(),  // grad norm
                        1,                                         // solver calls
                        0, z);                                        // adjoint calls
            logger.trim(k + 1);

            return;
        }

        // std::cout << "Iteration " << k 
        //   << " GradNorm = " << std::scientific << std::setprecision(5) 
        //  << gradBarNorm << std::defaultfloat << "\n";

        // --- Update total call counters ---
        status.numSolverCalls  += solverCallsThisIter;
        status.numAdjointCalls += adjointCallsThisIter;

        // --- Evaluate and log objective function ---
        logger.computeObjective(f, uBar, z, this->simulator_);
        logger.store(k, f, gradBarNorm, solverCallsThisIter, adjointCallsThisIter, z);

        // --- Check convergence ---
        if (this->checkConvergence(gradBarNorm, gradBarNorm0, k, globalStartTime, status, logger)) {
            break;
        }

        // --- Compute steepest descent direction ---
        arma::vec p = -this->stepFunc_(k) * gradBar;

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
    status.optIterations        = k + 1;
    status.optTime              = std::chrono::duration<double>(SimulationBasedOptimizer<StateType>::Clock::now() - globalStartTime).count();
    status.optGradNorm          = gradBarNorm;
    this->simulator_.evaluateObjective(uBar, z, f);
    status.optValue = f;
    status.algorithmType        = OptStatus::AlgorithmType::Inexact;
    status.finalResidualNorm    = solverStatus.getFinalResidualNorm();
    status.finalAdjointResidual = adjointResidual;
}

// Explicit instantiations
template class InexactGradientOptimizer<arma::mat>;
template class InexactGradientOptimizer<arma::vec>;