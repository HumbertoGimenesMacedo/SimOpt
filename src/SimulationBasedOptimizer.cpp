#include "SimulationBasedOptimizer.hpp"

template <typename StateType>
SimulationBasedOptimizer<StateType>::SimulationBasedOptimizer(Simulator<StateType>& simulator,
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

    // Default decay for primal solver tolerance loglog, log
    //primalToleranceDecay  = DecayFunctions::logLogDecay(1e5);
    // Default decay for adjoint solver tolerance
   // adjointToleranceDecay = DecayFunctions::logDecay(1e-6); //ODE
    // adjointToleranceDecay = DecayFunctions::logDecay(1.0);// Lapla

    

    setPrimalToleranceDecay(DecayFunctions::logLogDecay(1e5));
    setAdjointToleranceDecay(DecayFunctions::logDecay(1e-6));

    const int M = simulator.getGridSize();  // Assumed to exist
    const int N = (M + 2) * (M + 2);

    maxSolverCallsPerIter_  = std::clamp(N / 100, 10, 100);
    maxAdjointCallsPerIter_ = std::clamp(N / 100, 10, 100);

      // Default decay for primal solver tolerance loglog, log
   // primalToleranceDecay  = DecayFunctions::exponentialDecay();
    // Default decay for adjoint solver tolerance
   // adjointToleranceDecay = DecayFunctions::exponentialDecay();
}

template <typename StateType>
void SimulationBasedOptimizer<StateType>::setPrimalToleranceDecay(const std::function<double(int)>& decayFunc) {
    primalToleranceDecay = decayFunc;
}

template <typename StateType>
void SimulationBasedOptimizer<StateType>::setAdjointToleranceDecay(const std::function<double(int)>& decayFunc) {
    adjointToleranceDecay = decayFunc;
}


template class SimulationBasedOptimizer<arma::mat>;
template class SimulationBasedOptimizer<arma::vec>;
