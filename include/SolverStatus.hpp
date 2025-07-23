#ifndef SOLVERSTATUS_HPP
#define SOLVERSTATUS_HPP

#include <vector>
#include <string>
#include <filesystem>

/**
 * @file SolverStatus.hpp
 * @brief Defines the SolverStatus class for storing solver diagnostics and performance metrics.
 * @author Humberto Gimenes Macedo
 * @date 2025
 */

/**
 * @class SolverStatus
 * @brief Tracks diagnostics and status of a numerical solver run.
 *
 * This class captures solver convergence status, iteration count, residual norms,
 * and stopping reason. It is meant to be filled during the solve and used
 * for diagnostics and logging.
 */
class SolverStatus {
public: 
    /**
     * @brief Enum to describe the reason why the solver stopped.
     */
    enum class StopReason {
        Converged,               ///< Solver converged successfully.
        MaxIterations,           ///< Reached maximum number of iterations.
        DivergedResidual,        ///< Residual norm diverged (numerical instability).
        Stagnation,              ///< Iterates stagnated without sufficient improvement.
        InvalidInput,            ///< Solver input is invalid.
        SystemError,            ///< A problem occurred when the solver tried to solve the system.
        Unknown                  ///< Unspecified or unrecognized stop reason.
    };

    /**
     * @brief Default constructor.  
     *        Initializes all fields (and, if HISTORY is defined, enables history).
     */
    SolverStatus();

    /**
     * @brief Reset all fields to their default values.  
     *        Clears residualHistory_ if HISTORY is enabled and sets isHistoryEnabled_ accordingly.
     */
    void clear();

    /**
     * @brief Get a formatted string representation of the solver status.
     * @return String describing the solver results.
     */
    std::string toString() const;

    /**
     * @brief Save solver status to a JSON file.
     * @param filepath Path to output JSON file.
     */
    void saveToJson(const std::filesystem::path& filepath) const;

    /**
     * @brief Load solver status from a JSON file.
     * @param filepath Path to input JSON file.
     * @return SolverStatus loaded from file.
     */
    static SolverStatus loadFromJson(const std::filesystem::path& filepath);

    /**
     * @brief Convert StopReason enum to string.
     * @param reason StopReason enum value.
     * @return Corresponding string name.
     */
    static std::string stopReasonToString(StopReason reason);

    /**
     * @brief Convert string to StopReason enum.
     * @param name Stop reason as string.
     * @return Corresponding StopReason enum.
     */
    static StopReason stringToStopReason(const std::string& name);

    /**
     * @brief Output stream operator for SolverStatus.
     * @param os Output stream.
     * @param status SolverStatus instance.
     * @return Reference to output stream.
     */
    friend std::ostream& operator<<(std::ostream& os, const SolverStatus& status);

     /**
     * @brief Compare two SolverStatus objects for equality.
     * @param other Another SolverStatus to compare against.
     * @return true if all fields are (approximately) equal.
     */
    bool operator==(const SolverStatus& other) const;

    /**
     * @brief Save residual history to a CSV file.
     * @param filepath Path to the output CSV file.
     * @throw std::runtime_error if file cannot be opened.
     * @throw std::logic_error if history is not enabled.
     */
    void saveResidualHistoryToCsv(const std::filesystem::path& filepath) const;

    /**
     * @brief Load residual history from a CSV file.
     * @param filepath Path to the input CSV file.
     * @throw std::runtime_error if the file cannot be opened or read.
     * @throw std::invalid_argument if data is malformed or history is disabled.
     */
    void loadResidualHistoryFromCsv(const std::filesystem::path& filepath);

    /**
     * @brief Get whether the computed solution is valid.
     * @return true if the solver produced a mathematically valid solution.
     */
    bool getValidSolution() const;

    /**
     * @brief Set whether the computed solution is valid.
     * @param valid Boolean indicating validity.
     */
    void setValidSolution(bool valid);

    /**
     * @brief Get whether the solver converged.
     * @return true if solver converged.
     */
    bool getIsConverged() const;

    /**
     * @brief Set whether the solver converged.
     * @param converged Boolean indicating convergence status.
     */
    void setIsConverged(bool converged);

    /**
     * @brief Get number of iterations performed.
     * @return Number of iterations.
     */
    int getNumIterations() const;

    /**
     * @brief Set number of iterations performed.
     * @param n Number of iterations.
     */
    void setNumIterations(int n);

    /**
     * @brief Get final residual norm.
     * @return Final residual norm.
     */
    double getFinalResidualNorm() const;

    /**
     * @brief Set final residual norm.
     * @param r Final residual norm.
     */
    void setFinalResidualNorm(double r);

    /**
     * @brief Get total wall-clock time spent in solver.
     * @return Time in seconds.
     */
    double getSolveTime() const;

    /**
     * @brief Set total wall-clock time spent in solver.
     * @param t Time in seconds.
     */
    void setSolveTime(double t);

    /**
     * @brief Get residual norm history.
     * @return Vector of residuals per iteration.
     */
    const std::vector<double>& getResidualHistory() const;

    /**
     * @brief Set residual norm history.
     * @param history Vector of residual norms.
     */
    void setResidualHistory(const std::vector<double>& history);

    /**
     * @brief Get whether history tracking is enabled.
     * @return true if history is enabled.
     */
    bool getIsHistoryEnabled() const;

    /**
     * @brief Enable or disable history tracking.
     * @param enabled Boolean flag.
     */
    void setIsHistoryEnabled(bool enabled);

    /**
     * @brief Get reason for solver termination.
     * @return Stop reason enum value.
     */
    StopReason getStopReason() const;

    /**
     * @brief Set reason for solver termination.
     * @param reason Stop reason enum value.
     */
    void setStopReason(StopReason reason);

private:
    bool validSolution_ = false;                  ///< True if solver produced a valid solution.
    bool isConverged_ = false;                    ///< Convergence flag.
    int numIterations_ = 0;                       ///< Number of iterations.
    double finalResidualNorm_ = 0.0;              ///< Final residual norm.
    double solveTime_ = 0.0;                      ///< Total time in seconds.
    std::vector<double> residualHistory_;         ///< Residual norm at each iteration.
    bool isHistoryEnabled_ = false;                ///< Whether to track iteration history.
    StopReason stopReason_ = StopReason::Unknown; ///< Reason for stopping.
};

#endif // SOLVERSTATUS_HPP