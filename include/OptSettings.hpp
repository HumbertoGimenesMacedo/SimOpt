#ifndef OPT_SETTINGS_HPP
#define OPT_SETTINGS_HPP

#include "Serializable.hpp"

#include <armadillo>
#include <stdexcept>
#include <string>
#include <filesystem>

/**
 * @file OptSettings.hpp
 * @brief Defines the OptSettings class to configure a simulation-based optimization run.
 * @author Humberto Gimenes Macedo
 * @date 2025
 */

/**
 * @brief Enum defining available strategies for step size scheduling.
 */
enum class StepSizeStrategy {
    Fixed,        ///< Fixed step size across iterations
    Diminishing   ///< Step size reduces over time (e.g., 1/k)
};

/**
 * @class OptSettings
 * @brief Stores the input configuration parameters for simulation-based optimization.
 *        Throws exceptions for invalid inputs. Should be configured before the optimization loop.
 */
class OptSettings : public Serializable {
    template <typename StateType>
    friend class InexactBFGSOptimizer;

    template <typename StateType>
    friend class InexactGradientOptimizer;

    template <typename StateType>
    friend class ExactGradientOptimizer;

    template <typename StateType>
    friend class SimulationBasedOptimizer;


    public:
        /**
         * @brief Default constructor.
         * 
         * Initializes the optimization settings with:
         * - z₀ = [0.0]
         * - tauPsiInit = 5.865e-02
         * - tauRInit = 1.825e-03
         * - step strategy = Fixed
         * - step size t = 1e-2
         * - maxIters = 1,000,000
         * - gradTol = 1e-6
         * - maxTime = 1e6 seconds
         */
        OptSettings();

        /**
         * @brief Constructor with only the initial design vector.
         * 
         * Initializes default tolerances and settings, same as default constructor,
         * but replaces the default z₀.
         * 
         * @param z0 Initial guess for design variables.
         */
        explicit OptSettings(const arma::vec& z0);

        /**
         * @brief Constructor with initial design and step size.
         * 
         * Uses default tolerances and settings, and assigns custom step size.
         * 
         * @param z0 Initial guess for design variables.
         * @param tInit Initial step size (must be positive and finite).
         */
        OptSettings(const arma::vec& z0, double tInit);

        /**
         * @brief Full constructor with all tunable optimization parameters.
         * 
         * Allows complete configuration of all optimization-related settings.
         * 
         * @param z0        Initial guess for design variables.
         * @param tauPsiInit Initial tolerance for simulation (primal solve).
         * @param tauRInit   Initial tolerance for adjoint solve.
         * @param strategy   Strategy for updating the step size.
         * @param maxIters   Maximum number of iterations.
         * @param gradTol    Gradient norm convergence threshold.
         * @param maxTime    Maximum wall time in seconds.
         * @param tInit      Initial step size (must be positive and finite).
         */
        OptSettings(const arma::vec& z0,
                    double tauPsiInit,
                    double tauRInit,
                    StepSizeStrategy strategy,
                    int maxIters,
                    double gradTol,
                    double maxTime,
                    double tInit);
        /**
         * @brief Compute step size at iteration k based on strategy.
         * @param k Current iteration (starting at 0).
         * @return Step size for iteration k.
         */
        double computeStepSize(int k) const;

        // === Setters ===

        /**
         * @brief Set the initial design vector.
         * @param z0 Vector with the initial guess for the optimization.
         * @throw std::invalid_argument if z0 is empty or contains NaN/Inf.
         */
        void setZ0(const arma::vec& z0);

        /**
         * @brief Set the initial simulation tolerance.
         * @param tau Simulation solver tolerance (> 0).
         * @throw std::invalid_argument if tau ≤ 0.
         */
        void setTauPsiInit(double tau);

        /**
         * @brief Set the initial adjoint tolerance.
         * @param tau Adjoint solver tolerance (> 0).
         * @throw std::invalid_argument if tau ≤ 0.
         */
        void setTauRInit(double tau);

        /**
         * @brief Set the step size strategy.
         * @param strategy Either Fixed or Diminishing.
         */
        void setStepStrategy(StepSizeStrategy strategy);

        /**
         * @brief Set the maximum number of optimization iterations.
         * @param maxIters Number of iterations (> 0).
         * @throw std::invalid_argument if maxIters ≤ 0.
         */
        void setMaxIters(int maxIters);

        /**
         * @brief Set the gradient norm convergence tolerance.
         * @param tol Tolerance (> 0).
         * @throw std::invalid_argument if tol ≤ 0.
         */
        void setGradTol(double tol);

        /**
         * @brief Set the maximum allowed wall time for optimization.
         * @param seconds Wall time in seconds (> 0).
         * @throw std::invalid_argument if seconds ≤ 0.
         */
        void setMaxTime(double seconds);

        // === Getters ===

        /**
         * @brief Get the initial design vector.
         * @return Constant reference to the design vector z0.
         */
        const arma::vec& getZ0() const;

        /**
         * @brief Get the simulation tolerance.
         * @return The initial tauPsi tolerance.
         */
        double getTauPsiInit() const;

        /**
         * @brief Get the adjoint tolerance.
         * @return The initial tauR tolerance.
         */
        double getTauRInit() const;

        /**
         * @brief Get the step size strategy.
         * @return The step size strategy enum.
         */
        StepSizeStrategy getStepStrategy() const;

        /**
         * @brief Get the maximum number of optimization iterations.
         * @return Maximum number of iterations.
         */
        int getMaxIters() const;

        /**
         * @brief Get the gradient norm tolerance.
         * @return Gradient norm threshold.
         */
        double getGradTol() const;

        /**
         * @brief Get the maximum wall time allowed for optimization.
         * @return Time in seconds.
         */
        double getMaxTime() const;

        /**
         * @brief Set the initial step size.
         * @param t Initial step size (> 0).
         * @throw std::invalid_argument if t ≤ 0.
         */
        void setStepSize(double t);

        /**
         * @brief Get the initial step size.
         * @return The initial value t₀.
         */
        double getStepSize() const;

        // === I/O ===

        /**
         * @brief Export scalar configuration values to a CSV file.
         *
         * The file includes parameters such as initial step size, tolerances,
         * and other optimization settings in a simple tabular format.
         *
         * @param path Output CSV file path (e.g., opt_settings.csv).
         */
        void toCsv(const std::filesystem::path& path) const override;

        /**
         * @brief Export the full settings object to a JSON file.
         *
         * Includes all scalar fields and the initial vector \f$ \mathbf{z}_0 \f$.
         *
         * @param path Output JSON file path (e.g., settings.json).
         */
        void toJson(const std::filesystem::path& path) const override;

        /**
         * @brief Load the full settings object from a JSON file.
         *
         * Reconstructs all scalar fields and the initial vector \f$ \mathbf{z}_0 \f$.
         *
         * @param path Input JSON file path (e.g., settings.json).
         */
        void fromJson(const std::filesystem::path& path) override;

        /**
         * @brief Write a human-readable summary of the settings to a TXT file.
         *
         * Includes key parameters with aligned labels and scientific notation.
         *
         * @param path Output TXT file path (e.g., settings.txt).
         */
        void toTxt(const std::filesystem::path& path) const override;

        /**
         * @brief Save all outputs (CSV, JSON, TXT) to the appropriate folders.
         *
         * This method delegates to `toCsv`, `toJson`, and `toTxt`.
         *
         * @param csvFolder Folder for CSV output (e.g., /csv).
         * @param metadataFolder Folder for metadata (e.g., /metadata).
         */
        void toAll(const std::filesystem::path& csvFolder,
                const std::filesystem::path& metadataFolder) const override;
   
        /**
         * @brief Convert the step size strategy to a string.
         *
         * @param strategy The enum value.
         * @return std::string The corresponding string.
         */
        static std::string stepStrategyToString(StepSizeStrategy strategy);

        /**
         * @brief Convert a string to a StepSizeStrategy enum.
         *
         * @param name The string name of the strategy.
         * @return StepSizeStrategy The corresponding enum value.
         * @throw std::invalid_argument If the string is not valid.
         */
        static StepSizeStrategy stringToStepStrategy(const std::string& name);

        /**
         * @brief Equality comparison operator for OptSettings.
         * 
         * @param other The other OptSettings to compare with.
         * @return true if all fields match, false otherwise.
         */
        bool operator==(const OptSettings& other) const;

        /**
         * @brief Stream insertion operator for printing OptSettings.
         * 
         * @param os Output stream to write to.
         * @param settings OptSettings instance to print.
         * @return std::ostream& The updated output stream.
         */
        friend std::ostream& operator<<(std::ostream& os, const OptSettings& settings);


        /**
         * @brief Print a formatted summary of the optimization settings.
         * @return Formatted string with values, colors, and alignment.
         */
        std::string toString() const;

    private:
        // ============================================================================
        // === [1] Initial Design and Strategy Parameters =============================
        // ============================================================================
        arma::vec z0_;                    ///< Initial design vector
        StepSizeStrategy strategy_;       ///< Step size strategy (e.g., fixed or diminishing)

        // ============================================================================
        // === [2] Tolerances and Accuracy Controls ===================================
        // ============================================================================
        double tauPsiInit_;               ///< Simulation tolerance (primal solve)
        double tauRInit_;                 ///< Adjoint tolerance

        // ============================================================================
        // === [3] Stopping Criteria ==================================================
        // ============================================================================
        int maxIters_;                    ///< Maximum number of optimization iterations
        double gradTol_;                  ///< Gradient norm threshold for convergence
        double maxTime_;                  ///< Maximum allowed optimization time (seconds)

        double tInit_; ///< Initial step size (used as-is or scaled in diminishing mode)     
};

#endif // OPT_SETTINGS_HPP