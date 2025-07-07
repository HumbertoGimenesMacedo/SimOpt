#include "InexactBFGSOptimizer.hpp"
#include "DiagnosticsMacros.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <chrono>
#include <algorithm>

InexactBFGSOptimizer::InexactBFGSOptimizer(Simulator& simulator, const OptSettings& settings)
    : SimulationBasedOptimizer(simulator, settings) {

}

void InexactBFGSOptimizer::optimize(OptStatus& status) {
    using Clock = std::chrono::steady_clock;

    // === [1] Initialization ===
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

    double minResidualTol = 1e-9;
    double factor = 0.0, factor2 = 0.0;
    double tauR = 0.0, tauPsi = 0.0;

    int k = 0;
    int badCurvatureCount = 0;

    status.numSolverCalls = 0;
    status.numAdjointCalls = 0;
    auto globalStartTime = Clock::now();

    LOG_HISTORY_INIT(settings_.maxIters, status);

    while (true) {
        LOG_HISTORY_START_TIMER;

        int solverCallsThisIter = 0;
        int adjointCallsThisIter = 0;
        double alpha = 0.0, beta = 0.0;

        const double logK = std::log(k + 3);
        factor = 1.0e5 / std::log(logK);
        factor2 = 1.0 / logK;
        const double base = 0.5 * gradBarNormPrev;

        tauR = (k == 0)
            ? settings_.tauRInit_
            : std::max(minResidualTol, std::min(factor * base, settings_.tauRInit_));

        tauPsi = (k == 0)
            ? settings_.tauPsiInit_
            : std::max(minResidualTol, std::min(factor2 * base, settings_.tauPsiInit_));

        do {
            simulator_.solvePrimal(z, tauR, uBar, solverStatus);
            ++solverCallsThisIter;
            ++status.numSolverCalls;

            do {
                simulator_.solveAdjoint(uBar, tauPsi, gradBar, adjointResidual);
               //  std::cout << "it = " << k <<  "tauR =" << tauR <<  "tauPsi = "  << tauPsi << " adjRes = " << adjointResidual << std::endl;
                ++adjointCallsThisIter;
                ++status.numAdjointCalls;

                gradBarNorm = arma::norm(gradBar, 2);
                alpha = gradBarNorm * factor2;
                tauPsi = alpha * 0.1;

                if (adjointCallsThisIter >= 50) {
                    std::cerr << "[Warning] Adjoint solve exceeded max allowed calls in iteration " << k << ".\n";
                    break;
                }
            } while (adjointResidual > std::max(alpha, minResidualTol));

            beta = gradBarNorm * factor;
            tauR = 0.5 * beta;

            if (solverCallsThisIter >= 50) {
                std::cerr << "[Warning] Primal solve exceeded max allowed calls in iteration " << k << ".\n";
                break;
            }
        } while (solverStatus.getFinalResidualNorm() > std::max(beta, minResidualTol));

        COMPUTE_OBJECTIVE_IF_NEEDED(f, uBar, simulator_.objective);

        LOG_HISTORY_STORE(k, f, gradBarNorm, status, solverCallsThisIter, adjointCallsThisIter);
        LOG_ITERATION_STATUS(k, f, gradBarNorm, solverCallsThisIter, adjointCallsThisIter);

        if (!std::isfinite(gradBarNorm)) {
            status.isOptConverged = false;
            status.optStopReason = OptStatus::StopReason::Diverged;
            LOG_HISTORY_TIME(k, iterStart, status);
            break;
        }

        if (k > 0 && gradBarNorm > threshold * gradNorm0) {
            status.isOptConverged = false;
            status.optStopReason = OptStatus::StopReason::Diverged;
            LOG_HISTORY_TIME(k, iterStart, status);
            break;
        }

        if (gradBarNorm < settings_.gradTol_) {
            status.isOptConverged = true;
            status.optStopReason = OptStatus::StopReason::Converged;
            LOG_HISTORY_TIME(k, iterStart, status);
            break;
        }

        if (k >= settings_.maxIters_) {
            status.isOptConverged = false;
            status.optStopReason = OptStatus::StopReason::MaxIterations;
            LOG_HISTORY_TIME(k, iterStart, status);
            break;
        }

        double totalElapsed = std::chrono::duration<double>(Clock::now() - globalStartTime).count();
        if (totalElapsed > settings_.maxTime_) {
            status.isOptConverged = false;
            status.optStopReason = OptStatus::StopReason::MaxTime;
            LOG_HISTORY_TIME(k, iterStart, status);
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

                if (pNorm > 1e-12) {
                    if (-dotCheck >= c1 * gradBarNorm * gradBarNorm) {
                        p = stepFunc_(k) * candidate_p * gradBarNorm / pNorm;
                        badCurvatureCount = 0;
                    } else {
                        std::cerr << "[Warning] Direction p failed descent check at iter " << k << ".\n";
                        p = -stepFunc_(k) * gradBar;
                        ++badCurvatureCount;
                    }
                } else {
                    std::cerr << "[Warning] ||p|| near zero — falling back to gradient descent.\n";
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

        zPrev = z;
        gradBarPrev = gradBar;
        gradBarNormPrev = gradBarNorm;

        z += p;
        ++k;

        LOG_HISTORY_TIME(k, iterStart, status);
    }

    LOG_HISTORY_TRIM(k, status);

    status.optVector = z;
    status.optIterations = k + 1;
    status.optTime = std::chrono::duration<double>(Clock::now() - globalStartTime).count();
    status.optGradNorm = gradBarNorm;
    status.algorithmType = OptStatus::AlgorithmType::InexactBFGS;

#ifdef HISTORY_ENABLED
    status.optValue = status.fitnessHistory.at(k);
#else
    simulator_.evaluateObjective(uBar, z, f);
    status.optValue = f;
#endif

    status.finalResidualNorm = solverStatus.getFinalResidualNorm();
    status.finalAdjointResidual = adjointResidual;

    LOG_FINAL_RESULT(status);
}

