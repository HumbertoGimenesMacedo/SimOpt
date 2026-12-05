#ifndef OPTSTATUS_HPP
#define OPTSTATUS_HPP

#include "Serializable.hpp"

#include <armadillo>
#include <string>
#include <vector>
#include <filesystem>
#include <stdexcept>

/**
 * @file OptStatus.hpp
 * @brief Defines the OptStatus class to store results and statistics of an optimization run.
 * @author Humberto Gimenes Macedo
 * @date 2025
 */

/**
 * @class OptStatus
 * @brief Stores results and statistics of an optimization run.
 *
 * This class captures the final result, convergence status, iteration histories,
 * solver usage metrics, and experiment metadata. It supports serialization to JSON and CSV.
 */
class OptStatus : public Serializable {
        template <typename StateType>
        friend class InexactBFGSOptimizer;

        template <typename StateType>
        friend class InexactGradientOptimizer;

        template <typename StateType>
        friend class ExactGradientOptimizer;

        template <typename StateType>
        friend class HistoryLogger;
public:
    /** @brief Enum to represent the algorithm type used in optimization. */
    enum class AlgorithmType {
        Exact,            ///< Uses exact gradient computation.
        Inexact,          ///< Uses inexact gradient approximation.
        InexactBFGS       ///< Uses BFGS approximation with inexact solves.
    };

    /** @brief Enum representing the reason why optimization stopped. */
   enum class StopReason {
        Converged,         ///< Optimization converged to a solution.
        MaxIterations,     ///< Stopped due to reaching maximum number of iterations.
        MaxTime,           ///< Stopped due to exceeding time limit.
        Diverged,          ///< Stopped due to gradient norm becoming too large.
        NumericalFailure,  ///< Stopped due to NaN or Inf detected in state or gradient.
        PrimalFailure,
        Unknown            ///< Stopped for an unspecified reason.
    };


    /** @brief Default constructor. */
    OptStatus() = default;

    // ==========================================================================
    // === [Public Interface] ==================================================
    // ==========================================================================

    /**
     * @brief Export optimization results and history to a CSV file.
     *
     * Saves the scalar status values and, if enabled, the full history per iteration.
     * This includes objective values, gradient norms, solver/adjoint calls, and timing.
     *
     * @param path Output CSV file path (e.g., opt_status.csv).
     */
    void toCsv(const std::filesystem::path& path) const override;

    /**
     * @brief Serialize the full optimization result to a JSON file.
     *
     * Includes the final solution vector, convergence flag, stop reason, scalar values,
     * and optionally the history of values if enabled.
     *
     * @param path Output JSON file path (e.g., status.json).
     */
    void toJson(const std::filesystem::path& path) const override;

    /**
     * @brief Load the optimization status object from a JSON file.
     *
     * Restores scalar results and, if the `isHistoryEnabled` flag is true,
     * reconstructs history vectors for analysis or visualization.
     *
     * @param path Input JSON file path (e.g., status.json).
     */
    void fromJson(const std::filesystem::path& path) override;

    /**
     * @brief Write a human-readable summary of the optimization status to TXT.
     *
     * Includes convergence summary, final objective value, gradient norm,
     * timing, number of iterations, and solver/adjoint call statistics.
     * Floating-point values are aligned and printed in scientific notation.
     *
     * @param path Output TXT file path (e.g., status.txt).
     */
    void toTxt(const std::filesystem::path& path) const override;

    /**
     * @brief Save all status information to CSV, JSON, and TXT files.
     *
     * Delegates to `toCsv`, `toJson`, and `toTxt` to generate structured
     * and human-readable output in the specified folders.
     *
     * @param csvFolder Folder to store CSV output (e.g., ./csv).
     * @param metadataFolder Folder to store JSON and TXT files (e.g., ./metadata).
     */
    void toAll(const std::filesystem::path& csvFolder,
            const std::filesystem::path& metadataFolder) const override;


    /**
     * @brief Generate a formatted string summarizing the optimization status.
     * 
     * @return A human-readable string containing final results, convergence status, 
     *         and key performance metrics.
     */
     std::string toString(bool singleLine = true) const;

    /**
     * @brief Stream insertion operator for printing optimization status.
     * 
     * @param os Output stream.
     * @param status The OptStatus instance to print.
     * @return Reference to the output stream.
     */
    friend std::ostream& operator<<(std::ostream& os, const OptStatus& status);

    /**
     * @brief Reset all internal values.
     */
    void clear();

    /**
     * @brief Compare with another OptStatus object.
     * @param other The other OptStatus object to compare.
     * @return true if all internal members are equal.
     */
    bool operator==(const OptStatus& other) const;

    /**
     * @brief Convert AlgorithmType enum to string.
     * @param type AlgorithmType enum value.
     * @return Corresponding string name.
     */
    static std::string algorithmTypeToString(AlgorithmType type);

    /**
     * @brief Convert string to AlgorithmType enum.
     * @param name Algorithm type as string.
     * @return Corresponding AlgorithmType enum.
     */
    static AlgorithmType stringToAlgorithmType(const std::string& name);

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

    // ==========================================================================
    // === [Getters and Setters] ===============================================
    // ==========================================================================

    /** @brief Get the final optimized decision vector \f$\mathbf{z}^*\f$. */
    const arma::vec& getOptVector() const;

    /** @brief Set the final optimized decision vector \f$\mathbf{z}^*\f$. */
    void setOptVector(const arma::vec& vec);

    /** @brief Get the final objective value \f$f(\mathbf{z}^*)\f$. */
    double getOptValue() const;

    /** @brief Set the final objective value \f$f(\mathbf{z}^*)\f$. */
    void setOptValue(double val);

    /** @brief Get the gradient norm at the final iterate. */
    double getOptGradNorm() const;

    /** @brief Set the gradient norm at the final iterate. */
    void setOptGradNorm(double norm);

    /** @brief Check if the optimization converged. */
    bool getIsOptConverged() const;

    /** @brief Set whether the optimization converged. */
    void setIsOptConverged(bool flag);

    /** @brief Get the stopping reason. */
    StopReason getOptStopReason() const;

    /** @brief Set the stopping reason. */
    void setOptStopReason(StopReason reason);

    /** @brief Get total optimization time in seconds. */
    double getOptTime() const;

    /** @brief Set total optimization time in seconds. */
    void setOptTime(double t);

    /** @brief Get the total number of iterations. */
    int getOptIterations() const;

    /** @brief Set the total number of iterations. */
    void setOptIterations(int iters);

    /** @brief Get objective values at each iteration. */
    const std::vector<double>& getFitnessHistory() const;

    /** @brief Set objective values at each iteration. */
    void setFitnessHistory(const std::vector<double>& history);

    /** @brief Get gradient norms at each iteration. */
    const std::vector<double>& getGradNormHistory() const;

    /** @brief Set gradient norms at each iteration. */
    void setGradNormHistory(const std::vector<double>& history);

    /** @brief Get cumulative elapsed time at each iteration. */
    const std::vector<double>& getTimeHistory() const;

    /** @brief Set cumulative elapsed time at each iteration. */
    void setTimeHistory(const std::vector<double>& history);

    /** @brief Get total number of primal solver calls. */
    int getNumSolverCalls() const;

    /** @brief Set total number of primal solver calls. */
    void setNumSolverCalls(int n);

    /** @brief Get total number of adjoint solver calls. */
    int getNumAdjointCalls() const;

    /** @brief Set total number of adjoint solver calls. */
    void setNumAdjointCalls(int n);

    /** @brief Get primal solver calls per iteration. */
    const std::vector<int>& getSolverCallsPerIter() const;

    /** @brief Set primal solver calls per iteration. */
    void setSolverCallsPerIter(const std::vector<int>& v);

    /** @brief Get adjoint solver calls per iteration. */
    const std::vector<int>& getAdjointCallsPerIter() const;

    /** @brief Set adjoint solver calls per iteration. */
    void setAdjointCallsPerIter(const std::vector<int>& v);

    /** @brief Get the final residual norm \f$\|R(\mathbf{z}, \mathbf{u})\|\f$. */
    double getFinalResidualNorm() const;

    /** @brief Set the final residual norm \f$\|R(\mathbf{z}, \mathbf{u})\|\f$. */
    void setFinalResidualNorm(double r);

    /** @brief Get the final adjoint residual. */
    double getFinalAdjointResidual() const;

    /** @brief Set the final adjoint residual. */
    void setFinalAdjointResidual(double r);

    /** @brief Get the algorithm type used in optimization. */
    AlgorithmType getAlgorithmType() const;

    /** @brief Set the algorithm type used in optimization. */
    void setAlgorithmType(AlgorithmType type);

    /** @brief Check whether iteration history tracking is enabled. */
    bool getIsHistoryEnabled() const;

    /** @brief Enable or disable iteration history tracking. */
    void setIsHistoryEnabled(bool enabled);

    /** @brief Append design vector at iteration k */
void appendDesign(const arma::vec& z);

/** @brief Get full design history */
const std::vector<arma::vec>& getDesignHistory() const;

/** @brief Clear all saved designs */
void clearDesignHistory();

/// @brief Set the full vector design history across all iterations
    /// @param history Vector of design vectors \f$ \mathbf{z}^{(k)} \f$ for each iteration
    void setDesignHistory(const std::vector<arma::vec>& history);


private:
    // ==========================================================================
    // === [1] Optimization Results: Final Solution State =======================
    // ==========================================================================

    arma::vec optVector;              ///< Final decision vector \f$\mathbf{z}^*\f$
    double optValue = 0.0;            ///< Final objective value \f$f(\mathbf{z}^*)\f$
    double optGradNorm = 0.0;         ///< Gradient norm at final iterate
    bool isOptConverged = false;     ///< Whether optimization succeeded
    StopReason optStopReason = StopReason::Unknown; ///< Stopping reason

    // ==========================================================================
    // === [2] Optimization Performance Metrics =================================
    // ==========================================================================

    double optTime = 0.0;             ///< Total wall-clock time (seconds)
    int optIterations = 0;            ///< Total iterations

    // ==========================================================================
    // === [3] Iteration-wise Progress Tracking ================================
    // ==========================================================================

    std::vector<double> fitnessHistory;   ///< Objective values per iteration
    std::vector<double> gradNormHistory;  ///< Gradient norms per iteration
    std::vector<double> timeHistory;      ///< Time checkpoints per iteration
    std::vector<arma::vec> designHistory_;


    // ==========================================================================
    // === [4] Solver and Adjoint Usage Statistics =============================
    // ==========================================================================

    int numSolverCalls = 0;               ///< Total solver calls
    int numAdjointCalls = 0;              ///< Total adjoint calls

    std::vector<int> solverCallsPerIter;  ///< Solver calls per iteration
    std::vector<int> adjointCallsPerIter; ///< Adjoint calls per iteration

    // ==========================================================================
    // === [5] Residual Diagnostics ============================================
    // ==========================================================================

    double finalResidualNorm = 0.0;       ///< Final \f$\|R(\mathbf{z}, \mathbf{u})\|\f$
    double finalAdjointResidual = 0.0;    ///< Final adjoint residual

    // ==========================================================================
    // === [6] Experiment Metadata and Reproducibility Info ====================
    // ==========================================================================

    AlgorithmType algorithmType = AlgorithmType::Exact; ///< Method used

    // ==========================================================================
    // === [7] Optional Flags and Utilities ====================================
    // ==========================================================================

    bool isHistoryEnabled = false;         ///< Toggle for tracking history
};

#endif // OPTSTATUS_HPP