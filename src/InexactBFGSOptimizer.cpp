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

    HistoryLogger logger(status, settings_.maxIters_);

    while (true) {
        logger.startTimer();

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

        logger.computeObjective(f, uBar, z, simulator_);
        logger.store(k, f, gradBarNorm, solverCallsThisIter, adjointCallsThisIter);

        //std::cout << "[it=" << k << "] f = " << f << " | ‖∇f‖ = " << gradBarNorm
         //         << " | Solver = " << solverCallsThisIter
          //        << " | Adjoint = " << adjointCallsThisIter << "\n";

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
}
