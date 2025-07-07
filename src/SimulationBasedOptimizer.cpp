#include "SimulationBasedOptimizer.hpp"

SimulationBasedOptimizer::SimulationBasedOptimizer(Simulator& simulator,
                                                   const OptSettings& settings)
    : simulator_(simulator), settings_(settings) {

    // Configure the step size function
    if (settings.getStepStrategy() == StepSizeStrategy::Fixed) {
        double fixedT = settings.getStepSize();
        stepFunc_ = [=](int) { return fixedT; };
    } else if (settings.getStepStrategy() == StepSizeStrategy::Diminishing) {
        double a = settings.getStepSize();  // Use t₀ as numerator (a)
        stepFunc_ = [=](int k) {
            constexpr double b = 1.0;       // Or expose `b` via settings if needed
            return a / (k + b);
        };
    } else {
        throw std::invalid_argument("Unknown step size strategy.");
    }
}