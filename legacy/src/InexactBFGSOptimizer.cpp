#include "InexactBFGSOptimizer.hpp"
#include "DiagnosticsMacros.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <chrono>
#include <algorithm>

template <typename StateType>
InexactBFGSOptimizer<StateType>::InexactBFGSOptimizer(Simulator<StateType>& simulator,
                                                      const OptSettings& settings)
    : SimulationBasedOptimizer<StateType>(simulator, settings)
{
}

template <typename StateType>
void InexactBFGSOptimizer<StateType>::optimize(OptStatus& status) {

    // === Initial design vector and previous copy ===
    arma::vec z     = this->settings_.z0_;
    arma::vec zPrev = z;

    // === Primal solution and adjoint gradient ===
    StateType uBar = this->simulator_.createZeroState();
    arma::vec gradBar(this->simulator_.getDesignDim(), arma::fill::zeros);
    arma::vec gradBarPrev(this->simulator_.getDesignDim(), arma::fill::zeros);

    // === Hessian and identity matrix for BFGS ===
    arma::mat I = arma::eye<arma::mat>(this->simulator_.getDesignDim(), this->simulator_.getDesignDim());
    arma::mat H = I;

    // === Gradient norms and status tracking ===
    double gradBarNorm      = 0.0;
    double gradBarNormPrev  = 0.0;
    double gradNorm0        = -1.0;

    SolverStatus solverStatus;
    double adjointResidual = 0.0;
    double f = 0.0;

    int k = 0;
    int badCurvatureCount = 0;

    // === Initialize status fields ===
    status.numSolverCalls  = 0;
    status.numAdjointCalls = 0;

    // === Logger for iteration history ===
    HistoryLogger<StateType> logger(status, this->settings_.maxIters_);
    auto globalStartTime = SimulationBasedOptimizer<StateType>::Clock::now();

    // === Optimization Loop ===
    while (true) {
        logger.startTimer();
       // std::cout << status.isHistoryEnabled << std::endl;
        int solverCallsThisIter  = 0;
        int adjointCallsThisIter = 0;

        // === Inexact solve of primal and adjoint ===
        bool primalSuccess = this->solveInexactPrimalAndAdjoint(z, uBar, gradBar, gradBarNorm, solverStatus,
                                     solverCallsThisIter, adjointCallsThisIter,
                                     k, gradBarNormPrev,
                                     this->settings_, adjointResidual);
        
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
        
    //    std::cout << "Iteration " << k
    //       << "  GradNorm = "
    //       << std::scientific << std::setprecision(6)  // 6 digits after the decimal
    //       << gradBarNorm
    //       << std::defaultfloat                        // reset formatting
    //       << '\n';

        status.numSolverCalls  += solverCallsThisIter;
        status.numAdjointCalls += adjointCallsThisIter;

        logger.computeObjective(f, uBar, z, this->simulator_);
        logger.store(k, f, gradBarNorm, solverCallsThisIter, adjointCallsThisIter, z);

        if (this->checkConvergence(gradBarNorm, gradNorm0, k, globalStartTime, status, logger)) {
            break;
        }

        /*
            double sy   = arma::dot(s, y);
            double yHy  = arma::dot(y, H * y);
            double ratio = sy / yHy;
            //std::cout << "[Debug] Iter " << k << ": s^T y = " << sy << "\n";

            double fac = dampingMinFac + (dampingMaxFac - dampingMinFac)
                         * std::pow(1.0 - std::clamp(ratio, 0.0, 1.0), 2.0);
                
            if (gradBarNorm > 1e-4 && sy < fac * yHy) {
                double theta = ((1.0 - fac) * yHy) / (yHy - sy);
                y = theta * y + (1.0 - theta) * H * y;
                sy = arma::dot(s, y);
            }*/

        // === Compute BFGS direction ===
        arma::vec p;
        if (k == 0) {
            p = -this->stepFunc_(k) * gradBar;
            gradNorm0 = gradBarNorm;
        } else {
            arma::vec s = z - zPrev;
            arma::vec y = gradBar - gradBarPrev;


            double sy   = arma::dot(s, y);
            double yHy  = arma::dot(y, H * y);

            // 1) Guard tiny yHy before ratio
            const double epsAbs = 1e-16;
            // Guard: unreliable curvature (tiny yHy) -> skip update, pick a safe direction
            if (yHy <= epsAbs) {

                arma::vec candidate_p = -H * gradBar;
                double pNorm    = arma::norm(candidate_p, 2);
                double dotCheck = arma::dot(gradBar, candidate_p);

                if (pNorm > 1e-12 && -dotCheck >= c1 * gradBarNorm * gradBarNorm) {
                    // normalized quasi-Newton direction
                    p = this->stepFunc_(k) * candidate_p * (gradBarNorm / pNorm);
                } else {
                    // fallback: normalized steepest descent
                    p = -this->stepFunc_(k) * gradBar;
                }

               // ++badCurvatureCount;
             //   if (k % 30 == 0 ) {
               //                     double eta = 1e-3;                  // small, keeps SPD
                 //   H = (1.0 - eta) * H + eta * I;      // ← soft refresh
                 //   H = I;                      // regularize after repeated issues
                //    badCurvatureCount = 0;
              //  }

                // Skip the rest of the BFGS update block for this iteration
                // (use `continue;` if inside a loop, or `goto after_direction;` as in your layout)
                goto after_direction;
            }

            double ratio = sy / yHy;

            // Compute damping factor
            double fac = dampingMinFac + (dampingMaxFac - dampingMinFac)
                        * std::pow(1.0 - std::clamp(ratio, 0.0, 1.0), 2.0);

            if (sy < fac * yHy) {
                double numerator = (1.0 - fac) * yHy;
                double denominator = yHy - sy;
                double theta = (denominator > 1e-12) ? numerator / denominator : 1.0;

                y = theta * y + (1.0 - theta) * H * y;
                sy = arma::dot(s, y);
            }

            double epsRel = std::sqrt(std::numeric_limits<double>::epsilon());
            double curvatureThreshold = epsRel * arma::norm(s) * arma::norm(y);

            if (sy > curvatureThreshold) {
                double rho = 1.0 / sy;
                arma::vec Hy = H * y;
                arma::rowvec st = s.t();

                H += ((sy + arma::dot(y, Hy)) * rho * rho) * (s * st)
                   - rho * (Hy * st + s * (y.t() * H));
                

                arma::vec candidate_p = -H * gradBar;
                double dotCheck = arma::dot(gradBar, candidate_p);
                double pNorm    = arma::norm(candidate_p, 2);

                if (pNorm > 1e-12 && -dotCheck >= c1 * gradBarNorm * gradBarNorm) {
                    p = this->stepFunc_(k) * candidate_p * gradBarNorm / pNorm;
                    badCurvatureCount = 0;
                } else {
                    //std::cerr << "[Warning] Direction p failed descent check at iter " << k << ".\n";
                    p = -this->stepFunc_(k) * gradBar;
                    ++badCurvatureCount;
                }
            } else {
                std::cerr << "[Warning] BFGS update skipped at iteration " << k
                         << " due to small or negative curvature (sy = " << sy << ").\n";
                ++badCurvatureCount;

                if (badCurvatureCount >= maxBadCurvature) {
                    //std::cerr << "[Info] Regularizing H due to repeated bad curvature.\n";
                    H = I;
                    badCurvatureCount = 0;
                }

                p = -this->stepFunc_(k) * gradBar;
            }
        }
        after_direction: ;
        // === Update iterate and histories ===
        zPrev = z;
        gradBarPrev = gradBar;
        gradBarNormPrev = gradBarNorm;

        z += p;

        logger.storeTime(k);  // Store time for current iteration 
        ++k;
    }

    logger.trim(k + 1);  // Retain all iterations [0, ..., k]

    // === Final status output ===
    status.optVector           = z;
    status.optIterations       = k + 1;
    status.optTime             = std::chrono::duration<double>(SimulationBasedOptimizer<StateType>::Clock::now() - globalStartTime).count();
    status.optGradNorm         = gradBarNorm;
    this->simulator_.evaluateObjective(uBar, z, f);
    status.optValue = f;
    status.finalResidualNorm   = solverStatus.getFinalResidualNorm();
    status.finalAdjointResidual = adjointResidual;
    status.algorithmType       = OptStatus::AlgorithmType::InexactBFGS;
}

// Explicit instantiation
template class InexactBFGSOptimizer<arma::mat>;
template class InexactBFGSOptimizer<arma::vec>;


/*
void InexactBFGSOptimizer::optimize(OptStatus& status) {
    using Clock = std::chrono::steady_clock;

    arma::vec z = settings_.z0_;
    arma::vec zPrev = z;

    arma::mat uBar(simulator_.getGridSize() + 2, simulator_.getGridSize() + 2, arma::fill::zeros);
    arma::vec gradBar(simulator_.getDesignDim(), arma::fill::zeros);
    arma::vec gradBarPrev(simulator_.getDesignDim(), arma::fill::zeros);

    arma::mat I = arma::eye<arma::mat>(simulator_.getDesignDim(), simulator_.getDesignDim());
    arma::mat H = I;

    double gradBarNorm = 0.0;
    double gradBarNormPrev = 0.0;
    SolverStatus solverStatus;
    double adjointResidual = 0.0;
    double gradNorm0 = -1.0;
    double threshold = 1e2;
    [[maybe_unused]] double f = 0.0;

    double toleranceFloor = 1e-9;
    double tauR = 0.0, tauPsi = 0.0;

    int k = 0;
    int badCurvatureCount = 0;

    status.numSolverCalls = 0;
    status.numAdjointCalls = 0;

    HistoryLogger logger(status, settings_.maxIters_);

    auto globalStartTime = Clock::now();
    while (true) {
        logger.startTimer();

        int solverCallsThisIter = 0;
        int adjointCallsThisIter = 0;

        double adjointResidualTarget = 0.0;
        double primalResidualTarget  = 0.0;

        const double primalTolDecay  = primalToleranceDecay(k);
        const double adjointTolDecay = adjointToleranceDecay(k);
        const double gradNormScaling = 0.5 * gradBarNormPrev;

        tauR = (k == 0)
            ? settings_.tauRInit_
            : std::max(toleranceFloor, std::min(primalTolDecay * gradNormScaling, settings_.tauRInit_));

        const double tauRRatio = settings_.tauRInit_ / tauR;
        const int maxSolverCalls = std::clamp(static_cast<int>(maxSolverCallsPerIter_ * tauRRatio),
                                              maxSolverCallsPerIter_ / 2,
                                              2 * maxSolverCallsPerIter_);

        do {
            simulator_.solvePrimal(z, tauR, uBar, solverStatus);
            ++solverCallsThisIter;
            ++status.numSolverCalls;

            // Reinitialize tauPsi because uBar has changed
            tauPsi = (k == 0)
                ? settings_.tauPsiInit_
                : std::max(toleranceFloor, std::min(adjointTolDecay * gradNormScaling, settings_.tauPsiInit_));

            const double tauPsiRatio = settings_.tauPsiInit_ / tauPsi;
            const int maxAdjointCalls = std::clamp(static_cast<int>(maxAdjointCallsPerIter_ * tauPsiRatio),
                                                   maxAdjointCallsPerIter_ / 2,
                                                   2 * maxAdjointCallsPerIter_);

            do {
                simulator_.solveAdjoint(uBar, tauPsi, gradBar, adjointResidual);
                ++adjointCallsThisIter;
                ++status.numAdjointCalls;

                gradBarNorm = arma::norm(gradBar, 2);
                adjointResidualTarget = std::max(adjointTolDecay * gradBarNorm, toleranceFloor);
                tauPsi = 0.1 * adjointResidualTarget;

            } while (adjointResidual > adjointResidualTarget && adjointCallsThisIter < maxAdjointCalls);

            primalResidualTarget = std::max(primalTolDecay * gradBarNorm, toleranceFloor);
            tauR = 0.5 * primalResidualTarget;

        } while (solverStatus.getFinalResidualNorm() > primalResidualTarget && solverCallsThisIter < maxSolverCalls);

        logger.computeObjective(f, uBar, z, simulator_);
        logger.store(k, f, gradBarNorm, solverCallsThisIter, adjointCallsThisIter);

        if (checkConvergence(gradBarNorm, gradNorm0, k, threshold, globalStartTime, status, logger)) {
            break;
        }

        arma::vec p;
        if (k == 0) {
            p = -stepFunc_(k) * gradBar;
            gradNorm0 = gradBarNorm;
        } else {
            arma::vec s = z - zPrev;
            arma::vec y = gradBar - gradBarPrev;

            double sy = arma::dot(s, y);
            double yHy = arma::dot(y, H * y);

            double ratio = sy / yHy;
            double fac = dampingMinFac + (dampingMaxFac - dampingMinFac) * std::pow(1.0 - std::clamp(ratio, 0.0, 1.0), 2.0);

            if (sy < fac * yHy) {
                double theta = ((1.0 - fac) * yHy) / (yHy - sy);
                y = theta * y + (1.0 - theta) * H * y;
                sy = arma::dot(s, y);
            }

            double epsRel = std::sqrt(std::numeric_limits<double>::epsilon());
            double curvatureThreshold = epsRel * arma::norm(s) * arma::norm(y);

            if (sy > curvatureThreshold) {
                double rho = 1.0 / sy;
                arma::vec Hy = H * y;
                arma::rowvec st = s.t();

                H += ((sy + arma::dot(y, Hy)) * rho * rho) * (s * st)
                   - rho * (Hy * st + s * (y.t() * H));

                arma::vec candidate_p = -H * gradBar;
                double dotCheck = arma::dot(gradBar, candidate_p);
                double pNorm = arma::norm(candidate_p, 2);

                if (pNorm > 1e-12 && -dotCheck >= c1 * gradBarNorm * gradBarNorm) {
                    p = stepFunc_(k) * candidate_p * gradBarNorm / pNorm;
                    badCurvatureCount = 0;
                } else {
                    std::cerr << "[Warning] Direction p failed descent check at iter " << k << ".\n";
                    p = -stepFunc_(k) * gradBar;
                    ++badCurvatureCount;
                }
            } else {
                std::cerr << "[Warning] BFGS update skipped at iteration " << k
                          << " due to small or negative curvature (sy = " << sy << ").\n";
                ++badCurvatureCount;

                if (badCurvatureCount >= maxBadCurvature) {
                    std::cerr << "[Info] Regularizing H due to repeated bad curvature.\n";
                    H = I;
                    badCurvatureCount = 0;
                }

                p = -stepFunc_(k) * gradBar;
            }
        }

        // Save for next iter
        zPrev = z;
        gradBarPrev = gradBar;
        gradBarNormPrev = gradBarNorm;

        z += p;
        ++k;

        logger.storeTime(k);
    }

    logger.trim(k);

    status.optVector = z;
    status.optIterations = k + 1;
    status.optTime = std::chrono::duration<double>(Clock::now() - globalStartTime).count();
    status.optGradNorm = gradBarNorm;
    status.algorithmType = OptStatus::AlgorithmType::InexactBFGS;
    simulator_.evaluateObjective(uBar, z, f);
    status.optValue = f;
    status.finalResidualNorm = solverStatus.getFinalResidualNorm();
    status.finalAdjointResidual = adjointResidual;
}*/