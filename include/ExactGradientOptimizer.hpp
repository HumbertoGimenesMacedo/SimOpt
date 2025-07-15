#ifndef EXACT_GRADIENT_OPTIMIZER_HPP
#define EXACT_GRADIENT_OPTIMIZER_HPP

#include "SimulationBasedOptimizer.hpp"

/**
 * @class ExactGradientOptimizer
 * @brief Concrete optimizer that uses exact gradients without BFGS updates.
 *
 * This class performs gradient-based optimization using the exact gradient
 * computed via the simulator's adjoint method. The search direction is
 * always the negative gradient scaled by a step size.
 *
 * @details This method uses fixed or diminishing step sizes defined in
 * the OptSettings, and relies on the base class for convergence checking.
 */
template <typename StateType>
class ExactGradientOptimizer : public SimulationBasedOptimizer<StateType>{
public:
    /**
     * @brief Constructor.
     * @param simulator Reference to the simulator used for objective and gradient evaluations.
     * @param settings Optimization parameters, including step size strategy and tolerances.
     */
    ExactGradientOptimizer(Simulator<StateType>& simulator, const OptSettings& settings);

    /**
     * @brief Runs the optimization algorithm and fills the status object with results.
     * @param status Reference to the object that will store optimization results, history, and stopping reason.
     */
    void optimize(OptStatus& status) override;
};

#endif // EXACT_GRADIENT_OPTIMIZER_HPP
