#ifndef SIMULATION_BASED_OPTIMIZER_HPP
#define SIMULATION_BASED_OPTIMIZER_HPP

#include "Simulator.hpp"
#include "OptSettings.hpp"
#include "OptStatus.hpp"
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
};

#endif // SIMULATION_BASED_OPTIMIZER_HPP