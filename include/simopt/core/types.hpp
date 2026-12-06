/// @file
/// SimOpt - inexact first-order methods for PDE/ODE-constrained optimization.
/// Basic numeric types and small dense helpers. No external dependencies.
#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace simopt {

using Vec = std::vector<double>;

inline double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

inline double norm2(const Vec& a) { return std::sqrt(dot(a, a)); }

inline bool allFinite(const Vec& a) {
    for (double v : a)
        if (!std::isfinite(v)) return false;
    return true;
}

/// y <- y + alpha * x
inline void axpy(double alpha, const Vec& x, Vec& y) {
    for (std::size_t i = 0; i < x.size(); ++i) y[i] += alpha * x[i];
}

inline Vec operator-(const Vec& a, const Vec& b) {
    Vec r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i];
    return r;
}

inline Vec scaled(double alpha, const Vec& a) {
    Vec r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = alpha * a[i];
    return r;
}

/// Small dense square matrix (row-major). Used only for the m x m BFGS matrix (m <= ~10),
/// so clarity beats BLAS here.
class Mat {
public:
    Mat() = default;
    explicit Mat(std::size_t n, double diag = 0.0) : n_(n), a_(n * n, 0.0) {
        for (std::size_t i = 0; i < n; ++i) (*this)(i, i) = diag;
    }
    static Mat identity(std::size_t n) { return Mat(n, 1.0); }

    std::size_t size() const { return n_; }
    double& operator()(std::size_t i, std::size_t j) { return a_[i * n_ + j]; }
    double operator()(std::size_t i, std::size_t j) const { return a_[i * n_ + j]; }

    /// out = A x
    void multiply(const Vec& x, Vec& out) const {
        out.assign(n_, 0.0);
        for (std::size_t i = 0; i < n_; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < n_; ++j) s += a_[i * n_ + j] * x[j];
            out[i] = s;
        }
    }
    Vec operator*(const Vec& x) const {
        Vec r;
        multiply(x, r);
        return r;
    }
    void symmetrize() {
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t j = i + 1; j < n_; ++j) {
                const double v = 0.5 * ((*this)(i, j) + (*this)(j, i));
                (*this)(i, j) = (*this)(j, i) = v;
            }
    }

private:
    std::size_t n_ = 0;
    Vec a_;
};

/// Programming or configuration error (never used for numerical failure, which is data).
struct ConfigError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

inline void require(bool cond, const std::string& msg) {
    if (!cond) throw ConfigError(msg);
}

}  // namespace simopt
