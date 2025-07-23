#ifndef SIMULATION_BASED_OPTIMIZER_HPP
#define SIMULATION_BASED_OPTIMIZER_HPP

#include "Simulator.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"
#include "HistoryLogger.hpp"
#include "DecayFunctions.hpp"
#include <functional>
#include <memory>

/**
 * @class SimulationBasedOptimizer
 * @brief Abstract base class for all simulation-based optimizers.
 *
 * This class encapsulates common elements needed for gradient-based optimization
 * over black-box simulators, such as step size control and optimization settings.
 */
template <typename StateType>
class SimulationBasedOptimizer {
    //friend class InexactBFGSOptimizer;
public:
    /**
     * @brief Constructor.
     * @param simulator Reference to a concrete simulator (not null).
     * @param settings Optimization settings.
     */
    SimulationBasedOptimizer(Simulator<StateType>& simulator, const OptSettings& settings);

    /**
     * @brief Virtual destructor.
     */
    virtual ~SimulationBasedOptimizer() = default;

    /**
     * @brief Perform the optimization routine.
     * @return A populated OptStatus object with convergence info.
     */
    virtual void optimize(OptStatus& status) = 0; 

    void setPrimalToleranceDecay(const std::function<double(int)>& decayFunc);
void setAdjointToleranceDecay(const std::function<double(int)>& decayFunc);


protected:
    Simulator<StateType>& simulator_;               ///< Reference to the simulator model.
    OptSettings settings_;               ///< Copy of the optimization settings.
    std::function<double(int)> stepFunc_;///< Step size function lambda.

    std::function<double(int)> primalToleranceDecay;
    std::function<double(int)> adjointToleranceDecay;

    int maxSolverCallsPerIter_  = 0;
    int maxAdjointCallsPerIter_ = 0;

    static constexpr double threshold_ = 1e2;
    static constexpr double toleranceFloor_ = 1e-9;

       /** Ratio to update adjoint solver tolerance relative to residual target */
    static constexpr double adjointToleranceFactor = 0.1;

    /** Ratio to update primal solver tolerance relative to residual target */
    static constexpr double primalToleranceFactor = 0.5;

    using Clock = std::chrono::steady_clock;
    /**
     * @brief Check convergence and update status and logger accordingly.
     *
     * This function evaluates various stopping criteria, including:
     *  - NaN or Inf gradient norm
     *  - Divergence (gradient norm increasing too much)
     *  - Gradient norm below tolerance
     *  - Max iterations reached
     *  - Max time exceeded
     * 
     * @param gradNorm Current gradient norm
     * @param gradNorm0 Initial gradient norm
     * @param k Iteration index
     * @param globalStartTime Start time of the optimization
     * @param status Optimization status object to be updated
     * @param logger History logger used to store time
     * @return true if convergence (or stop) criterion met
     */
    inline bool checkConvergence(double gradNorm,
                                 double gradNorm0,
                                 int k,
                                 //const Clock::time_point& globalStartTime,
                                 const std::chrono::steady_clock::time_point& globalStartTime,
                                 OptStatus& status,
                                 HistoryLogger<StateType>& logger) const
    {
    
        if (!std::isfinite(gradNorm)) {
            status.setIsOptConverged(false);
            status.setOptStopReason(OptStatus::StopReason::NumericalFailure);
            logger.storeTime(k);
            return true;
        }

        if (k > 0 && gradNorm > threshold_ * gradNorm0) {
            status.setIsOptConverged(false);
            status.setOptStopReason(OptStatus::StopReason::Diverged);
            logger.storeTime(k);
            return true;
        }

        if (gradNorm < settings_.getGradTol()) {
            status.setIsOptConverged(true);
            status.setOptStopReason(OptStatus::StopReason::Converged);
            logger.storeTime(k);
            return true;
        }

        if (k >= settings_.getMaxIters()) {
            status.setIsOptConverged(false);
            status.setOptStopReason(OptStatus::StopReason::MaxIterations);
            logger.storeTime(k);
            return true;
        }

        double elapsed = std::chrono::duration<double>(Clock::now() - globalStartTime).count();
        if (elapsed > settings_.getMaxTime()) {
            status.setIsOptConverged(false);
            status.setOptStopReason(OptStatus::StopReason::MaxTime);
            logger.storeTime(k);
            return true;
        }

        return false;
    }

    inline bool  solveInexactPrimalAndAdjoint(
        const arma::vec&                z,
        StateType&                      uBar,
        arma::vec&                      gradBar,
        double&                         gradBarNorm,
        SolverStatus&                   solverStatus,
        int&                            solverCalls,
        int&                            adjointCalls,
        int                             k,
        double                          gradBarNormPrev,
        const OptSettings&              settings,
        double&                         adjointResidual)
    {
        //std::cout << "z = [ ";
        //for (arma::uword i = 0; i < z.n_elem; ++i) {
        //    std::cout << std::fixed << std::setprecision(16) << z(i) << " ";
      // }
       // std::cout << "]\n";
        // === [1] Compute decay factors and initial tolerances ===
        const double primalTolDecay  = primalToleranceDecay(k);
        const double adjointTolDecay = adjointToleranceDecay(k);
        const double gradNormScaling = 0.5 * gradBarNormPrev;

        double tauR = (k == 0)
            ? settings.tauRInit_
            : std::max(toleranceFloor_, std::min(primalTolDecay * gradNormScaling, settings.tauRInit_));

        const double tauRRatio = settings.tauRInit_ / tauR;
        const int maxSolverCalls = std::clamp(static_cast<int>(maxSolverCallsPerIter_ * tauRRatio),
                                            maxSolverCallsPerIter_ / 2,
                                            2 * maxSolverCallsPerIter_);

        // === [2] Initialize residual targets and call counters ===
        double primalResidualTarget = 0.0;
        double adjointResidualTarget = 0.0;
        solverCalls = 0;
        adjointCalls = 0;

        // === [3] Outer Primal-Adjoint Loop ===
        do {
          //  std::cout << "entrei primal" << std::endl;
            simulator_.solvePrimal(z, tauR, uBar, solverStatus);
           // std::cout << "sai primal" << std::endl;
            ++solverCalls;
            if (!solverStatus.getValidSolution()) {
               // std::cerr << "[Error] Primal solve failed: invalid solution.\n";
                return false;  // signal failure
            }

            double tauPsi = (k == 0)
                ? settings.tauPsiInit_
                : std::max(toleranceFloor_, std::min(adjointTolDecay * gradNormScaling, settings.tauPsiInit_));

            const double tauPsiRatio = settings.tauPsiInit_ / tauPsi;
            const int maxAdjointCalls = std::clamp(static_cast<int>(maxAdjointCallsPerIter_ * tauPsiRatio),
                                                maxAdjointCallsPerIter_ / 2,
                                                2 * maxAdjointCallsPerIter_);
          //  std::cout << maxAdjointCalls << std::endl;
            // === [4] Inner Adjoint Loop ===
            adjointResidual = 0.0;
            do {
                //std::cout << "entrei solve adj" << std::endl;
                simulator_.solveAdjoint(z, uBar, tauPsi, gradBar, adjointResidual);
               
                ++adjointCalls;
              // std::cout << "sai solve adj" << std::endl;
                gradBarNorm = arma::norm(gradBar, 2);
                adjointResidualTarget = std::max(adjointTolDecay * gradBarNorm, toleranceFloor_);
               // std::cout << "tauPSi = " << tauPsi << " adjointResidual = " << adjointResidual << " adjointTarget = " << adjointResidualTarget << std::endl;
                tauPsi = adjointToleranceFactor  * adjointResidualTarget;

            } while (adjointResidual > adjointResidualTarget && adjointCalls < maxAdjointCalls);

            // === [5] Update tauR for next primal solve ===
            primalResidualTarget = std::max(primalTolDecay * gradBarNorm, toleranceFloor_);
            tauR = primalToleranceFactor * primalResidualTarget;
            
        } while (solverStatus.getFinalResidualNorm() > primalResidualTarget &&
                solverCalls < maxSolverCalls);
        
        return true;

    }

};

#endif // SIMULATION_BASED_OPTIMIZER_HPP