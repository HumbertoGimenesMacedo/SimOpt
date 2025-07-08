#ifndef SIMULATION_BASED_OPTIMIZER_HPP
#define SIMULATION_BASED_OPTIMIZER_HPP

#include "Simulator.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"
#include "HistoryLogger.hpp"
#include <functional>
#include <memory>

/**
 * @class SimulationBasedOptimizer
 * @brief Abstract base class for all simulation-based optimizers.
 *
 * This class encapsulates common elements needed for gradient-based optimization
 * over black-box simulators, such as step size control and optimization settings.
 */
class SimulationBasedOptimizer {
public:
    /**
     * @brief Constructor.
     * @param simulator Reference to a concrete simulator (not null).
     * @param settings Optimization settings.
     */
    SimulationBasedOptimizer(Simulator& simulator, const OptSettings& settings);

    /**
     * @brief Virtual destructor.
     */
    virtual ~SimulationBasedOptimizer() = default;

    /**
     * @brief Perform the optimization routine.
     * @return A populated OptStatus object with convergence info.
     */
    virtual void optimize(OptStatus& status) = 0;

protected:
    Simulator& simulator_;               ///< Reference to the simulator model.
    OptSettings settings_;               ///< Copy of the optimization settings.
    std::function<double(int)> stepFunc_;///< Step size function lambda.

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
     * @param threshold Divergence threshold multiplier
     * @param globalStartTime Start time of the optimization
     * @param status Optimization status object to be updated
     * @param logger History logger used to store time
     * @return true if convergence (or stop) criterion met
     */
    inline bool checkConvergence(double gradNorm,
                                 double gradNorm0,
                                 int k,
                                 double threshold,
                                 const std::chrono::steady_clock::time_point& globalStartTime,
                                 OptStatus& status,
                                 HistoryLogger& logger) const
    {
        using Clock = std::chrono::steady_clock;

        if (!std::isfinite(gradNorm)) {
            status.setIsOptConverged(false);
            status.setOptStopReason(OptStatus::StopReason::Diverged);
            logger.storeTime(k);
            return true;
        }

        if (k > 0 && gradNorm > threshold * gradNorm0) {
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
};

#endif // SIMULATION_BASED_OPTIMIZER_HPP