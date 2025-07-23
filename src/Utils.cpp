#include "Utils.hpp"
#include <cmath>
#include <sstream>
#include <iomanip>

/**
 * @brief Compare two double values within a given tolerance.
 */
bool Utils::areDoublesEqual(double a, double b, double tol) {
    return std::abs(a - b) <= tol;
}

/**
 * @brief Compare two vectors (arma::vec or std::vector<double>) for approximate equality.
 */
template <typename VecType>
bool Utils::areVectorsEqual(const VecType& a, const VecType& b, double tol) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!areDoublesEqual(a[i], b[i], tol)) return false;
    }
    return true;
}

// Explicit template instantiations
template bool Utils::areVectorsEqual<arma::vec>(const arma::vec&, const arma::vec&, double);
template bool Utils::areVectorsEqual<std::vector<double>>(const std::vector<double>&, const std::vector<double>&, double);

/**
 * @brief Validate a std::vector<double> for history data.
 */
void Utils::validateHistoryVector(const std::vector<double>& vec, const std::string& name) {
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (!std::isfinite(vec[i])) {
            std::ostringstream oss;
            oss << "Invalid value in " << name << " at index " << i << ": " << vec[i];
            throw std::invalid_argument(oss.str());
        }
    }
}

/**
 * @brief Validate a std::vector<int> for solver/adjoint usage tracking.
 */
void Utils::validateIntVector(const std::vector<int>& vec, const std::string& name) {
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] < 0) {
            std::ostringstream oss;
            oss << "Negative value in " << name << " at index " << i << ": " << vec[i];
            throw std::invalid_argument(oss.str());
        }
    }
}

arma::uvec Utils::hypercubeSample(int M, int nP, double L, bool shuffle) {
    arma::uvec result(nP);

    double dx = L / (M + 1);  // Grid spacing

    for (int i = 0; i < nP; ++i) {
        // Uniformly spaced point in [0, L], centered in each subinterval
        double x = (i + 0.5) * (L / nP);

        // High-precision index
        double exactIndex = x / dx;

        // Nearest integer grid index
        int index = static_cast<int>(std::lround(exactIndex));

        // Clamp to valid range
        index = std::min(std::max(index, 0), M + 1);

        result(i) = index;
    }

    if (shuffle)
        result = arma::shuffle(result);

    return result;
}

std::string Utils::vecToStringScientific(const arma::vec& v) {
    std::ostringstream oss;
    oss.precision(10);
    oss << std::scientific;
    for (arma::uword i = 0; i < v.n_elem; ++i) {
        oss << v(i);
        if (i != v.n_elem - 1) {
            oss << ' ';
        }
    }
    return oss.str();
}

void Utils::meshgrid(const arma::vec& x, arma::mat& X, arma::mat& Y) {
    arma::uword n = x.n_elem;
    X.set_size(n, n);
    Y.set_size(n, n);

    for (arma::uword i = 0; i < n; ++i) {
        X.row(i) = x.t();   // Each row gets xᵗ → X[i, j] = x[j]
        Y.col(i) = x;       // Each column gets x → Y[i, j] = x[i]
    }
}

std::string Utils::plotFormatToString(Utils::PlotFormat format) {
    switch (format) {
        case Utils::PlotFormat::None: return "none";
        case Utils::PlotFormat::PNG:  return "png";
        case Utils::PlotFormat::PDF:  return "pdf";
        case Utils::PlotFormat::PGF:  return "pgf";
        case Utils::PlotFormat::All:  return "png,pdf,pgf";
        default: return "unknown";
    }
}