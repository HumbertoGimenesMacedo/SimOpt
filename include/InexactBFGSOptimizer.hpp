#ifndef INEXACT_BFGS_OPTIMIZER_HPP
#define INEXACT_BFGS_OPTIMIZER_HPP

#include "SimulationBasedOptimizer.hpp"
#include "OptStatus.hpp"

/**
 * @class InexactBFGSOptimizer
 * @brief Optimizer implementing the inexact BFGS method for simulation-based optimization.
 *        Uses approximate gradients and updates the inverse Hessian approximation at each iteration.
 */
template <typename StateType>
class InexactBFGSOptimizer : public SimulationBasedOptimizer<StateType> {
public:
    /**
     * @brief Constructor for the inexact BFGS optimizer.
     * @param simulator Reference to the simulation model used for objective and gradient evaluations.
     * @param settings Optimization settings including tolerances, step size, stopping criteria, etc.
     */
    InexactBFGSOptimizer(Simulator<StateType>& simulator, const OptSettings& settings);

    /**
     * @brief Runs the optimization using inexact BFGS.
     *        The result is stored in the provided OptStatus instance.
     * @param status Output object to hold iteration history, final gradient norm, stop reason, etc.
     */
    void optimize(OptStatus& status) override;
private:
    // === BFGS Parameters ===
    static constexpr double c1               = 1e-3;   ///< Armijo constant
    static constexpr int    maxBadCurvature  = 15;     ///< Max bad curvature events
    static constexpr double dampingMinFac    = 0.1;    ///< Minimum Powell damping
    static constexpr double dampingMaxFac    = 0.75;   ///< Maximum Powell damping

    
};

#endif // INEXACT_BFGS_OPTIMIZER_HPP
