#ifndef INEXACT_GRADIENT_OPTIMIZER_HPP
#define INEXACT_GRADIENT_OPTIMIZER_HPP

#include "SimulationBasedOptimizer.hpp"
#include "OptStatus.hpp"
#include "HistoryLogger.hpp"
#include <armadillo>
#include <chrono>

/**
 * @class InexactGradientOptimizer
 * @brief Concrete optimizer using inexact gradient descent with adaptive inexact solves.
 *
 * This class implements an inexact gradient descent method where both the primal and adjoint
 * equations are solved inexactly at each iteration. The step direction is computed from the
 * negative gradient, scaled by a step size strategy defined in OptSettings.
 */
template <typename StateType>
class InexactGradientOptimizer : public SimulationBasedOptimizer<StateType>{
public:
    /**
     * @brief Constructor
     * @param simulator Reference to the Simulator object for PDE and adjoint evaluations
     * @param settings Optimization parameters (step size strategy, tolerances, etc.)
     */
    InexactGradientOptimizer(Simulator<StateType>& simulator, const OptSettings& settings);

    /**
     * @brief Perform the inexact gradient-based optimization
     *
     * Uses inexact primal/adjoint solves to compute an approximate gradient and applies
     * gradient descent with a fixed or diminishing step size. All optimization metrics
     * and iteration history are stored in the OptStatus object.
     *
     * @param status Output object that receives optimization results and history
     */
    void optimize(OptStatus& status) override;
};

#endif // INEXACT_GRADIENT_OPTIMIZER_HPP