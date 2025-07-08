#ifdef HISTORY

#include "HistoryLogger.hpp"

HistoryLogger::HistoryLogger(OptStatus& status, int maxIters)
    : status_(status), iterStart_(), maxIters_(maxIters) {
    status_.fitnessHistory_.resize(maxIters_);
    status_.gradNormHistory_.resize(maxIters_);
    status_.timeHistory_.resize(maxIters_);
    status_.solverCallsPerIter_.resize(maxIters_);
    status_.adjointCallsPerIter_.resize(maxIters_);
    status_.isHistoryEnabled_ = true;
}

void HistoryLogger::startTimer() {
    iterStart_ = std::chrono::steady_clock::now();
}

void HistoryLogger::store(int k, double f, double gNorm, int primalCalls, int adjointCalls) {
    status_.fitnessHistory_[k]         = f;
    status_.gradNormHistory_[k]        = gNorm;
    status_.solverCallsPerIter_[k]     = primalCalls;
    status_.adjointCallsPerIter_[k]    = adjointCalls;
}

void HistoryLogger::storeTime(int k) {
    double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - iterStart_).count();
    status_.timeHistory_[k] = elapsed;
}

void HistoryLogger::trim(int finalK) {
    auto trimVec = [finalK](auto& vec) { vec.resize(finalK); };

    trimVec(status_.fitnessHistory_);
    trimVec(status_.gradNormHistory_);
    trimVec(status_.timeHistory_);
    trimVec(status_.solverCallsPerIter_);
    trimVec(status_.adjointCallsPerIter_);
}

#endif // HISTORY
