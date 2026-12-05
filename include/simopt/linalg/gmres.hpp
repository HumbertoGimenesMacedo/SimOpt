// Restarted GMRES with left preconditioning (Saad & Schultz, 1986), as used for the adjoint
// equation of the Laplace problem (thesis, Sec. 7.3.1).
//
// - Arnoldi with modified Gram-Schmidt plus one re-orthogonalization pass (as the original code).
// - Least-squares problem solved by Givens rotations (same minimizer as a QR solve).
// - Stopping test on the TRUE, unpreconditioned residual ||b - A x||_2, evaluated at the end of
//   each restart cycle, so the tolerance means the same thing as for every other solver.
// - Operator and preconditioner are template parameters: the matrix-free stencil kernels inline.
// - All storage lives in GmresWorkspace (no allocation in steady state).
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "simopt/core/solve.hpp"

namespace simopt::linalg {

/// Restart length rule.
struct GmresRestart {
    enum class Kind { Fixed, LegacyAdaptive };
    Kind kind = Kind::Fixed;
    int m = 4;              ///< Fixed: restart length
    int maxRestarts = 500;  ///< cap on restart cycles per solve
    int gridM = 0;          ///< LegacyAdaptive: interior points per direction (selects the rule)
};

struct GmresWorkspace {
    int n = 0, mMax = 0;
    std::vector<double> V, H, cs, sn, g, y, w, r;
    void ensure(int n_, int m_) {
        if (n_ == n && m_ <= mMax) return;
        n = n_;
        mMax = std::max(m_, mMax);
        V.assign(static_cast<std::size_t>(mMax + 1) * n, 0.0);
        H.assign(static_cast<std::size_t>(mMax + 1) * mMax, 0.0);
        cs.assign(mMax, 0.0);
        sn.assign(mMax, 0.0);
        g.assign(mMax + 1, 0.0);
        y.assign(mMax, 0.0);
        w.assign(n, 0.0);
        r.assign(n, 0.0);
    }
};

namespace detail {
inline double dotn(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

/// Restart length of the original implementation (kept for the `thesis` preset).
inline int legacyInitialM(int gridM, double tol) {
    if (gridM <= 16) return 1;
    const double tolEff = std::clamp(tol, 1e-12, 1.0);
    const double v = 0.2 + 0.05 * gridM + 0.6 * std::sqrt(-std::log10(tolEff));
    return static_cast<int>(std::lround(std::clamp(v, 1.0, 5.0)));
}
inline int legacyAdapt(int gridM, int m, double drop) {
    if (gridM <= 16) return m;
    const double looseness = 1.0 + 4.0 / m;
    const double aggressiveness = 1.0 + 0.2 * m;
    const int dm = std::max(1, static_cast<int>(std::lround(0.4 * m)));
    if (drop < looseness && m + dm <= 5) return m + dm;
    if (drop > aggressiveness && m - dm >= 1) return m - dm;
    return m;
}
}  // namespace detail

/// A(x, y): y = A x.  P(v, z): z = M^{-1} v.  x: initial guess on entry, solution on exit.
template <class ApplyA, class ApplyP>
SolveReport gmres(ApplyA&& A, ApplyP&& P, const double* b, double* x, int n,
                  const GmresRestart& rule, const SolveControl& ctl, GmresWorkspace& ws) {
    Stopwatch sw;
    SolveReport rep;
    const int mCap = rule.kind == GmresRestart::Kind::Fixed ? rule.m : 5;
    ws.ensure(n, mCap);
    int m = rule.kind == GmresRestart::Kind::Fixed ? rule.m
                                                   : detail::legacyInitialM(rule.gridM, ctl.tol);
    double* r = ws.r.data();
    double* w = ws.w.data();

    auto trueResidual = [&]() {
        A(x, r);
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            r[i] = b[i] - r[i];
            s += r[i] * r[i];
        }
        return std::sqrt(s);
    };

    double res = trueResidual();
    rep.initialResidual = res;
    double prev = res;
    long matvecs = 0;
    int cycles = 0;
    rep.status = SolveStatus::Converged;

    while (res > ctl.tol) {
        if (cycles >= rule.maxRestarts || matvecs >= ctl.maxIters) {
            rep.status = SolveStatus::MaxIterations;
            break;
        }
        if (!std::isfinite(res)) {
            rep.status = SolveStatus::Diverged;
            break;
        }
        // z = M^{-1} r  -> first Krylov vector
        double* v0 = ws.V.data();
        P(r, v0);
        const double beta = std::sqrt(detail::dotn(v0, v0, n));
        if (!(beta > 0.0)) break;
        for (int i = 0; i < n; ++i) v0[i] /= beta;
        std::fill(ws.g.begin(), ws.g.end(), 0.0);
        ws.g[0] = beta;

        int k = 0;
        for (; k < m; ++k) {
            double* vk = ws.V.data() + static_cast<std::size_t>(k) * n;
            double* vk1 = ws.V.data() + static_cast<std::size_t>(k + 1) * n;
            A(vk, w);
            P(w, vk1);
            ++matvecs;
            double* hk = ws.H.data() + static_cast<std::size_t>(k) * (mCap + 1);  // column k
            for (int j = 0; j <= k; ++j) hk[j] = 0.0;
            for (int pass = 0; pass < 2; ++pass) {  // MGS + re-orthogonalization
                for (int j = 0; j <= k; ++j) {
                    const double* vj = ws.V.data() + static_cast<std::size_t>(j) * n;
                    const double h = detail::dotn(vj, vk1, n);
                    hk[j] += h;
                    for (int i = 0; i < n; ++i) vk1[i] -= h * vj[i];
                }
            }
            const double hn = std::sqrt(detail::dotn(vk1, vk1, n));
            hk[k + 1] = hn;
            if (hn > 1e-14 * beta)
                for (int i = 0; i < n; ++i) vk1[i] /= hn;
            // apply previous rotations, then build the new one
            for (int j = 0; j < k; ++j) {
                const double t = ws.cs[j] * hk[j] + ws.sn[j] * hk[j + 1];
                hk[j + 1] = -ws.sn[j] * hk[j] + ws.cs[j] * hk[j + 1];
                hk[j] = t;
            }
            const double d = std::hypot(hk[k], hk[k + 1]);
            ws.cs[k] = d > 0 ? hk[k] / d : 1.0;
            ws.sn[k] = d > 0 ? hk[k + 1] / d : 0.0;
            hk[k] = d;
            hk[k + 1] = 0.0;
            ws.g[k + 1] = -ws.sn[k] * ws.g[k];
            ws.g[k] = ws.cs[k] * ws.g[k];
            if (!(hn > 1e-14 * beta)) {  // lucky breakdown: exact solution in the subspace
                ++k;
                break;
            }
        }
        // back substitution R y = g, then x += V y
        for (int i = k - 1; i >= 0; --i) {
            double s = ws.g[i];
            for (int j = i + 1; j < k; ++j)
                s -= ws.H[static_cast<std::size_t>(j) * (mCap + 1) + i] * ws.y[j];
            const double rii = ws.H[static_cast<std::size_t>(i) * (mCap + 1) + i];
            ws.y[i] = rii != 0.0 ? s / rii : 0.0;
        }
        for (int j = 0; j < k; ++j) {
            const double* vj = ws.V.data() + static_cast<std::size_t>(j) * n;
            const double yj = ws.y[j];
            for (int i = 0; i < n; ++i) x[i] += yj * vj[i];
        }
        res = trueResidual();
        ++cycles;
        if (rule.kind == GmresRestart::Kind::LegacyAdaptive)
            m = detail::legacyAdapt(rule.gridM, m, prev / res);
        prev = res;
    }
    rep.residual = res;
    rep.iters = matvecs;
    rep.seconds = sw.seconds();
    return rep;
}

}  // namespace simopt::linalg
