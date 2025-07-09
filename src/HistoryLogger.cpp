#ifdef HISTORY

#include "HistoryLogger.hpp"

HistoryLogger::HistoryLogger(OptStatus& status, int maxIters)
    : status_(status), iterStart_(), maxIters_(maxIters) {
    status_.fitnessHistory.resize(maxIters_);
    status_.gradNormHistory.resize(maxIters_);
    status_.timeHistory.resize(maxIters_);
    status_.solverCallsPerIter.resize(maxIters_);
    status_.adjointCallsPerIter.resize(maxIters_);
    status_.isHistoryEnabled = true;
}

void HistoryLogger::startTimer() {
    iterStart_ = std::chrono::steady_clock::now();
}

void HistoryLogger::store(int k, double f, double gNorm, int primalCalls, int adjointCalls) {
    status_.fitnessHistory[k]         = f;
    status_.gradNormHistory[k]        = gNorm;
    status_.solverCallsPerIter[k]     = primalCalls;
    status_.adjointCallsPerIter[k]    = adjointCalls;
}

void HistoryLogger::storeTime(int k) {
    double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - iterStart_).count();
    status_.timeHistory[k] = elapsed;
}

void HistoryLogger::trim(int finalK) {
    auto trimVec = [finalK](auto& vec) { vec.resize(finalK); };

    trimVec(status_.fitnessHistory);
    trimVec(status_.gradNormHistory);
    trimVec(status_.timeHistory);
    trimVec(status_.solverCallsPerIter);
    trimVec(status_.adjointCallsPerIter);
}

#endif // HISTORY
