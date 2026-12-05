#ifndef HISTORY_LOGGER_HPP
#define HISTORY_LOGGER_HPP

#include "OptStatus.hpp"
#include "Simulator.hpp"
#include <chrono>

/**
 * @file HistoryLogger.hpp
 * @brief Logs optimization history such as objective values, gradient norms,
 *        solver/adjoint calls per iteration, elapsed time, and design vectors.
 *
 * This logger directly populates an `OptStatus` instance and supports
 * any simulator state type (e.g., arma::vec, arma::mat) via templates.
 */

#ifdef HISTORY

/**
 * @brief Templated logger to track optimization progress with any simulator state type.
 * 
 * @tparam StateType The type of the primal state (e.g., arma::mat or arma::vec).
 */
template <typename StateType>
class HistoryLogger {
public:
    /**
     * @brief Constructs the history logger and initializes vectors in OptStatus.
     * 
     * @param status   Reference to the optimization status object to populate.
     * @param maxIters Maximum number of iterations (used to preallocate storage).
     */
    HistoryLogger(OptStatus& status, int maxIters);

    /** @brief Starts timing for the current iteration. */
    void startTimer();

    /**
     * @brief Stores data for the current iteration.
     * 
     * @param k            Current iteration number.
     * @param f            Objective function value.
     * @param gNorm        Gradient norm.
     * @param primalCalls  Number of primal solver calls in this iteration.
     * @param adjointCalls Number of adjoint solver calls in this iteration.
     * @param z            Current design vector.
     */
    void store(int k, double f, double gNorm, int primalCalls, int adjointCalls, const arma::vec& z);

    /**
     * @brief Stores the time elapsed for the current iteration.
     * 
     * @param k Current iteration number.
     */
    void storeTime(int k);

    /**
     * @brief Trims unused portion of the history vectors after convergence.
     * 
     * @param finalK Final iteration index (number of completed iterations).
     */
    void trim(int finalK);

    /**
     * @brief Computes the objective function value using the simulator.
     * 
     * @param f         Output variable to store the computed objective value.
     * @param uBar      The primal state variable.
     * @param z         Current design variable.
     * @param simulator The simulator instance to use for evaluation.
     */
    void computeObjective(double& f,
                          const StateType& uBar,
                          const arma::vec& z,
                          Simulator<StateType>& simulator);

private:
    OptStatus& status_;  ///< Reference to the optimization status being filled.
    std::chrono::steady_clock::time_point iterStart_; ///< Timer start for current iteration.
    int maxIters_;       ///< Maximum number of iterations.
};

#else

// === Dummy version if HISTORY is not defined ===
template <typename StateType>
class HistoryLogger {
public:
    HistoryLogger(OptStatus&, int) {}
    void startTimer() {}
    void store(int, double, double, int, int, const arma::vec&) {}
    void storeTime(int) {}
    void trim(int) {}

    inline void computeObjective(double&, const StateType&, const arma::vec&, Simulator<StateType>&) {}
};

#endif // HISTORY

#endif // HISTORY_LOGGER_HPP
