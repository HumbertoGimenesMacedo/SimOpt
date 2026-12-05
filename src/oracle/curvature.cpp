#include "simopt/oracle/curvature.hpp"

#include <algorithm>
#include <cmath>

#include "simopt/core/solve.hpp"
#include "simopt/linalg/symeig.hpp"

namespace simopt::oracle {

CurvatureEstimate estimateCurvature(const problems::Problem& p, const Vec& z, double tol, double relStep) {
    const Stopwatch sw;
    const std::size_t m = z.size();
    CurvatureEstimate c;
    c.hessian = Mat(m);
    for (std::size_t j = 0; j < m; ++j) {
        const double h = relStep * std::max(1.0, std::abs(z[j]));
        Vec zp = z, zm = z;
        zp[j] += h;
        zm[j] -= h;
        const auto gp = referenceGradient(p, zp, tol);
        const auto gm = referenceGradient(p, zm, tol);
        c.gradients += 2;
        for (std::size_t i = 0; i < m; ++i) c.hessian(i, j) = (gp.grad[i] - gm.grad[i]) / (2.0 * h);
    }
    c.hessian.symmetrize();
    c.eigenvalues = linalg::symmetricEigenvalues(c.hessian);
    double big = 0.0, small = 1e300;
    for (double v : c.eigenvalues) {
        big = std::max(big, std::abs(v));
        small = std::min(small, std::abs(v));
    }
    c.lipschitz = big;
    c.condition = small > 0 ? big / small : kNaN;
    c.seconds = sw.seconds();
    return c;
}

}  // namespace simopt::oracle
