#ifndef UTILS_HPP
#define UTILS_HPP

#include <armadillo>
#include <vector>
#include <stdexcept>

/**
 * @brief Utility class for numerical comparison and validation.
 */
class Utils {
public:

    /**
     * @brief Selects nP evenly spaced grid indices over a 1D domain [0, L] using hypercube sampling.
     *
     * This method divides the domain [0, L] into nP equal subintervals and places a point
     * at the center of each subinterval. Each center is mapped to the nearest grid index
     * based on a uniform mesh with spacing dx = L / (M + 1). The resulting indices are clamped
     * to the valid range [0, M + 1].
     *
     * Example:
     * - For M = 4, nP = 2, L = 1.0, and shuffle = false:
     *   - Grid: x = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
     *   - Sample midpoints: [0.25, 0.75]
     *   - Mapped indices: [1, 4]
     *
     * @param M       Number of interior grid points (grid has M + 2 total points).
     * @param nP      Number of points to sample.
     * @param L       Length of the domain [0, L].
     * @param shuffle Whether to randomly shuffle the sampled indices.
     * @return arma::uvec Vector of sampled grid indices (size nP).
     */
    static arma::uvec hypercubeSample(int M, int nP, double L, bool shuffle = false);

    /**
     * @brief Compare two double values within a given tolerance.
     * 
     * @param a First double value.
     * @param b Second double value.
     * @param tol Tolerance for comparison (default: 1e-12).
     * @return true if the values are approximately equal.
     */
    static bool areDoublesEqual(double a, double b, double tol = 1e-12);

    /**
     * @brief Compare two vectors (arma::vec or std::vector<double>) for approximate equality.
     *
     * @tparam VecType Type of vector-like object (arma::vec or std::vector<double>)
     * @param a First vector
     * @param b Second vector
     * @param tol Tolerance for absolute difference
     * @return true if vectors are element-wise approximately equal
     */
    template <typename VecType>
    static bool areVectorsEqual(const VecType& a, const VecType& b, double tol = 1e-12);

    /**
     * @brief Validate a std::vector<double> for history data.
     *
     * @param vec History vector.
     * @param name Name of the vector for error reporting.
     * @throw std::invalid_argument if the vector contains NaN or Inf.
     */
    static void validateHistoryVector(const std::vector<double>& vec, const std::string& name);

    /**
     * @brief Validate a std::vector<int> for solver/adjoint usage tracking.
     *
     * @param vec Integer vector.
     * @param name Name of the vector for error reporting.
     * @throw std::invalid_argument if the vector contains negative values.
     */
    static void validateIntVector(const std::vector<int>& vec, const std::string& name);
};

#endif // UTILS_HPP
