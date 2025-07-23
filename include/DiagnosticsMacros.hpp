#ifndef DIAGNOSTICS_MACROS_HPP
#define DIAGNOSTICS_MACROS_HPP

#include <iostream>
#include <iomanip>

// === [1] HISTORY CONTROL MACROS ===
#ifdef HISTORY_ENABLED

#define LOG_HISTORY_INIT(maxIter, status) \
    do { \
        status.fitnessHistory.resize(maxIter); \
        status.gradNormHistory.resize(maxIter); \
        status.timeHistory.resize(maxIter); \
        status.solverCallsPerIter.resize(maxIter); \
        status.adjointCallsPerIter.resize(maxIter); \
    } while (0)

#define LOG_HISTORY_STORE(k, f, gNorm, status, solverCalls, adjointCalls) \
    do { \
        status.fitnessHistory[k] = f; \
        status.gradNormHistory[k] = gNorm; \
        status.solverCallsPerIter[k] = solverCalls; \
        status.adjointCallsPerIter[k] = adjointCalls; \
    } while (0)

#define LOG_HISTORY_TIME(k, iterStart, status) \
    do { \
        status.timeHistory[k] = std::chrono::duration<double>(Clock::now() - iterStart).count(); \
    } while (0)

#define LOG_HISTORY_TRIM(k, status) \
    do { \
        status.fitnessHistory.resize(k + 1); \
        status.gradNormHistory.resize(k + 1); \
        status.timeHistory.resize(k + 1); \
        status.solverCallsPerIter.resize(k + 1); \
        status.adjointCallsPerIter.resize(k + 1); \
    } while (0)

#define LOG_HISTORY_START_TIMER \
    auto iterStart = Clock::now()

#else

#define LOG_HISTORY_INIT(...)                    do {} while (0)
#define LOG_HISTORY_STORE(...)                   do {} while (0)
#define LOG_HISTORY_TIME(...)                    do {} while (0)
#define LOG_HISTORY_TRIM(...)                    do {} while (0)
#define LOG_HISTORY_START_TIMER                  do {} while (0)

#endif // HISTORY_ENABLED

// === [2] LOGGING CONTROL MACROS ===
#ifdef LOG_ENABLED

#define LOG_FINAL_RESULT(status) \
    do { \
        std::cout << "\n\033[1;92m================================ Final Optimization Result ================================\033[0m\n"; \
        std::cout << "\033[1;32m"; \
        std::cout << "📌 Algorithm   : " << status.algorithmName << "\n" \
                    << "🎯 Converged   : " << (status.isOptConverged ? "Yes" : "No") << "\n" \
                    << "🛑 Stop Reason : " << status.optStopReason << "\n" \
                    << "🔁 Iterations  : " << status.optIterations << "\n" \
                    << "📉 f(z*)       : " << std::scientific << std::setprecision(6) << status.optValue << "\n" \
                    << "📐 ‖∇f(z*)‖     : " << std::scientific << std::setprecision(6) << status.optGradNorm << "\n" \
                    << "⏱️ Time (s)     : " << std::fixed << std::setprecision(4) << status.optTime << "\n"; \
        std::cout << "\033[0m"; \
        std::cout << "\033[1;92m===========================================================================================\033[0m\n"; \
    } while (0)

#define LOG_ITERATION_STATUS(k, f, gNorm, solverCalls, adjointCalls) \
    do { \
        std::cout << "\n\033[1;90m-------------------------------------------------------------------------------------------------------------\033[0m\n"; \
        std::cout << "\033[1;36m"; \
        std::cout << "🔁 Iter " << std::setw(4) << k << " │ " \
                  << "📉 f = " << std::scientific << std::setprecision(6) << f << " │ " \
                  << "📐 ‖∇f‖ = " << std::scientific << std::setprecision(6) << gNorm << " │ " \
                  << "🧮 Solver: " << solverCalls << " │ " \
                  << "🎯 Adjoint: " << adjointCalls; \
        std::cout << "\033[0m" << std::endl; \
    } while (0)

#else
#define LOG_FINAL_RESULT(status) do {} while (0)
#define LOG_ITERATION_STATUS(...)                do {} while (0)

#endif // LOG_ENABLED

// === [3] CONDITIONAL OBJECTIVE COMPUTATION ===
#if defined(HISTORY_ENABLED) || defined(LOG_ENABLED)

#define COMPUTE_OBJECTIVE_IF_NEEDED(f, uBar, objectiveFunction) \
    objectiveFunction(uBar, f)

#else

#define COMPUTE_OBJECTIVE_IF_NEEDED(...)         do {} while (0)

#endif

#endif // DIAGNOSTICS_MACROS_HPP
