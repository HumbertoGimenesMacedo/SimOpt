#ifdef HISTORY

#include "HistoryLogger.hpp"

template <typename StateType>
HistoryLogger<StateType>::HistoryLogger(OptStatus& status, int maxIters)
    : status_(status), iterStart_(), maxIters_(maxIters) {
    status_.fitnessHistory.resize(maxIters_);
    status_.gradNormHistory.resize(maxIters_);
    status_.timeHistory.resize(maxIters_);
    status_.solverCallsPerIter.resize(maxIters_);
    status_.adjointCallsPerIter.resize(maxIters_);
    //status_.designHistory_.resize(maxIters_);  // NEW: Store design history
    status_.isHistoryEnabled = true;
}

template <typename StateType>
void HistoryLogger<StateType>::startTimer() {
    iterStart_ = std::chrono::steady_clock::now();
}

template <typename StateType>
void HistoryLogger<StateType>::store(int k, double f, double gNorm, int primalCalls, int adjointCalls, const arma::vec& z) {
    status_.fitnessHistory[k]      = f;
    status_.gradNormHistory[k]     = gNorm;
    status_.solverCallsPerIter[k]  = primalCalls;
    status_.adjointCallsPerIter[k] = adjointCalls;
  //  status_.designHistory_[k]      = z;  // NEW: Store design vector
}

template <typename StateType>
void HistoryLogger<StateType>::storeTime(int k) {
    double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - iterStart_).count();
    status_.timeHistory[k] = elapsed;
}

template <typename StateType>
void HistoryLogger<StateType>::trim(int finalK) {
    auto trimVec = [finalK](auto& vec) { vec.resize(finalK); };

    trimVec(status_.fitnessHistory);
    trimVec(status_.gradNormHistory);
    trimVec(status_.timeHistory);
    trimVec(status_.solverCallsPerIter);
    trimVec(status_.adjointCallsPerIter);
  //  trimVec(status_.designHistory_);  // NEW: Trim design vector history
}

template <typename StateType>
void HistoryLogger<StateType>::computeObjective(double& f,
                                                const StateType& uBar,
                                                const arma::vec& z,
                                                Simulator<StateType>& simulator) {
    simulator.evaluateObjective(uBar, z, f);
}

// === Explicit instantiations ===
template class HistoryLogger<arma::mat>;
template class HistoryLogger<arma::vec>;

#endif // HISTORY
