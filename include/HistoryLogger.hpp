#ifndef HISTORY_LOGGER_HPP
#define HISTORY_LOGGER_HPP

#include "OptStatus.hpp"
#include "Simulator.hpp"
#include <chrono>

/**
 * @brief Logs optimization history data such as objective values, gradient norms,
 *        solver and adjoint calls per iteration, and time per iteration.
 *
 * This class writes directly to the private members of OptStatus if the
 * HISTORY macro is defined. Otherwise, it becomes a no-op.
 */
#ifdef HISTORY

class HistoryLogger {
public:
    /**
     * @brief Constructs the history logger and initializes vectors in OptStatus.
     * @param status Reference to the optimization status object to populate.
     * @param maxIters Maximum number of iterations (used to preallocate storage).
     */
    HistoryLogger(OptStatus& status, int maxIters);

    /**
     * @brief Starts timing for the current iteration.
     */
    void startTimer();

    /**
     * @brief Stores data for the current iteration.
     * @param k Current iteration number.
     * @param f Objective function value.
     * @param gNorm Gradient norm.
     * @param primalCalls Number of primal solver calls in this iteration.
     * @param adjointCalls Number of adjoint solver calls in this iteration.
     */
    void store(int k, double f, double gNorm, int primalCalls, int adjointCalls);

    /**
     * @brief Stores the time elapsed for the current iteration.
     * @param k Current iteration number.
     */
    void storeTime(int k);

    /**
     * @brief Trims unused portion of the history vectors after convergence.
     * @param finalK Final iteration index (number of completed iterations).
     */
    void trim(int finalK);

    /**
     * @brief Compute the objective value using the simulator and store it in `f`.
     * 
     * This method is only active when HISTORY_ENABLED is defined.
     * If history is disabled, this becomes a no-op.
     * 
     * @tparam Simulator A class that provides evaluateObjective(u, z, f).
     * @param f Output variable to store the computed objective value.
     * @param uBar The state variable (primal solution matrix).
     * @param z The current design variable.
     * @param simulator The simulator instance to use.
     */
    template <typename Simulator>
    inline void computeObjective(double& f,
                                const arma::mat& uBar,
                                const arma::vec& z,
                                Simulator& simulator) {
        simulator.evaluateObjective(uBar, z, f);
    }

private:
    OptStatus& status_;  ///< Reference to the optimization status being filled.
    std::chrono::steady_clock::time_point iterStart_; ///< Timer start for current iteration.
    int maxIters_;       ///< Maximum number of iterations (used for vector sizes).
};

#else

// === Dummy version if HISTORY is not defined ===
class HistoryLogger {
public:
    HistoryLogger(OptStatus&, int) {}
    void startTimer() {}
    void store(int, double, double, int, int) {}
    void storeTime(int) {}
    void trim(int) {}

    template <typename Simulator>
    inline void computeObjective(double&,
                                const arma::mat&,
                                const arma::vec&,
                                Simulator&) {
        // No-op when history is disabled
    }
};

#endif // HISTORY

#endif // HISTORY_LOGGER_HPP
