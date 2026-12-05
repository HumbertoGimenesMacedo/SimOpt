#include "simopt/problems/second_order_ode.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace simopt::problems {

namespace {

struct OdeWorkspace final : Workspace {
    explicit OdeWorkspace(int P) : u(P, 0.0), y(P, 0.0), f(P, 0.0), d(P, 0.0), c(P, 0.0) {}
    Vec u;        ///< state (with Dirichlet values)
    Vec y;        ///< interior adjoint psi_1..psi_M, y[0] = y[M+1] = 0
    Vec f;        ///< state right-hand side p(x_j)
    Vec d;        ///< adjoint right-hand side dF/du (interior)
    Vec c;        ///< SOR correction scratch
    double psiLeft = 0.0, psiRight = 0.0;  ///< adjoint at the Dirichlet rows
    bool hasState = false, hasAdjoint = false;
};

OdeWorkspace& cast(Workspace& w) { return static_cast<OdeWorkspace&>(w); }
const OdeWorkspace& cast(const Workspace& w) { return static_cast<const OdeWorkspace&>(w); }

std::string fmtVec(const Vec& v) {
    std::ostringstream os;
    os.precision(17);
    os << '[';
    for (std::size_t i = 0; i < v.size(); ++i) os << (i ? "," : "") << v[i];
    os << ']';
    return os.str();
}

}  // namespace

SecondOrderOde::SecondOrderOde(Options opt) : opt_(std::move(opt)) {
    require(opt_.M >= 2, "ode: M must be >= 2");
    require(opt_.nP >= 1 && opt_.nP <= opt_.M, "ode: nP must be in [1, M]");
    require(opt_.zRef.size() == 8, "ode: zRef must have 8 entries");
    require(opt_.lambda >= 0.0, "ode: lambda must be >= 0");
    M_ = opt_.M;
    P_ = M_ + 2;
    dx_ = 1.0 / (M_ + 1);
    invDx2_ = 1.0 / (dx_ * dx_);
    inv2Dx_ = 1.0 / (2.0 * dx_);
    cosPi_ = std::cos(M_PI / (M_ + 1));
    x_.resize(P_);
    x2_.resize(P_);
    for (int j = 0; j < P_; ++j) {
        x_[j] = j * dx_;
        x2_[j] = x_[j] * x_[j];
    }
    // Uniform sampling: nP points at the centres of nP equal sub-intervals, snapped to the grid
    // (the same physical locations on every mesh, Sec. 7.2.1).
    for (int i = 0; i < opt_.nP; ++i) {
        const double xi = (i + 0.5) / opt_.nP;
        int idx = static_cast<int>(std::lround(xi / dx_));
        I_.push_back(std::clamp(idx, 0, M_ + 1));
    }
    std::sort(I_.begin(), I_.end());
    I_.erase(std::unique(I_.begin(), I_.end()), I_.end());
    for (int idx : I_) uStar_.push_back(analyticalSolution(opt_.zRef, x_[idx]));
}

std::unique_ptr<Workspace> SecondOrderOde::makeWorkspace() const {
    return std::make_unique<OdeWorkspace>(P_);
}

SecondOrderOde::Coeffs SecondOrderOde::coeffs(const Vec& z) const {
    const double a = z[0] * invDx2_;
    const double b = z[1] * inv2Dx_;
    return {a - b, z[2] - 2.0 * a, a + b};
}

double SecondOrderOde::relaxation(const Vec& z) const {
    const Coeffs k = coeffs(z);
    double rho2;
    if (opt_.omega == OmegaFormula::Thesis) {
        rho2 = 4.0 * k.a * k.c * cosPi_ * cosPi_ / (k.b * k.b);  // eq. (2.48)
    } else {
        const double rho = std::abs((k.a + k.c) / std::abs(k.b)) * cosPi_;
        rho2 = rho * rho;
    }
    if (!(rho2 < 1.0)) return 1.0;  // outside Z_ad: plain Gauss-Seidel
    return 2.0 / (1.0 + std::sqrt(1.0 - rho2));
}

SolveReport SecondOrderOde::solveState(const Vec& z, const SolveControl& ctl, Workspace& w) const {
    auto& ws = cast(w);
    Vec& u = ws.u;
    const InitialGuess g = (ws.hasState || opt_.stateGuess != InitialGuess::Previous)
                               ? opt_.stateGuess
                               : InitialGuess::Zero;
    if (g == InitialGuess::Zero) {
        std::fill(u.begin() + 1, u.end() - 1, 0.0);
    } else if (g == InitialGuess::BoundaryInterpolation) {
        // as the original code: interior = linear interpolation between the boundary values
        if (std::abs(z[6] - z[7]) < 1e-12) {
            std::fill(u.begin() + 1, u.end() - 1, z[6]);
        } else {
            const double delta = (z[7] - z[6]) / (P_ - 1);
            for (int j = 1; j <= M_; ++j) u[j] = z[6] + j * delta;
        }
    }
    u[0] = z[6];
    u[P_ - 1] = z[7];
    for (int j = 1; j <= M_; ++j) ws.f[j] = z[3] + z[4] * x_[j] + z[5] * x2_[j];

    const Coeffs k = coeffs(z);
    SolveReport rep = linalg::sorTridiagonal(k.a, k.b, k.c, relaxation(z), ws.f.data(), u.data(),
                                             ws.c.data(), M_, ctl, opt_.sor);
    ws.hasState = rep.usable();
    ws.hasAdjoint = false;
    return rep;
}

SolveReport SecondOrderOde::solveAdjoint(const Vec& z, const SolveControl& ctl, Workspace& w) const {
    auto& ws = cast(w);
    // dF/du = 2 (u_i - u*_i) on I. Interior rows feed the tridiagonal system A^T psi = dF/du;
    // the two Dirichlet rows are recovered afterwards (A has identity rows there).
    std::fill(ws.d.begin(), ws.d.end(), 0.0);
    double dLeft = 0.0, dRight = 0.0;
    for (std::size_t i = 0; i < I_.size(); ++i) {
        const int j = I_[i];
        const double v = 2.0 * (ws.u[j] - uStar_[i]);
        if (j == 0) dLeft = v;
        else if (j == P_ - 1) dRight = v;
        else ws.d[j] = v;
    }
    Vec& y = ws.y;
    // the adjoint has homogeneous Dirichlet rows, so "boundary interpolation" is the zero guess
    if (opt_.adjointGuess != InitialGuess::Previous) std::fill(y.begin(), y.end(), 0.0);
    y[0] = 0.0;
    y[P_ - 1] = 0.0;

    const Coeffs k = coeffs(z);
    // A^T: sub-diagonal c, diagonal b, super-diagonal a (same spectrum, same omega)
    SolveReport rep = linalg::sorTridiagonal(k.c, k.b, k.a, relaxation(z), ws.d.data(), y.data(),
                                             ws.c.data(), M_, ctl, opt_.sor);
    ws.psiLeft = dLeft - k.a * y[1];
    ws.psiRight = dRight - k.c * y[M_];
    ws.hasAdjoint = rep.usable();
    return rep;
}

void SecondOrderOde::reducedGradient(const Vec& z, const Workspace& w, Vec& g) const {
    const auto& ws = cast(w);
    const Vec& u = ws.u;
    const Vec& psi = ws.y;
    // grad = dF/dz - (dR/dz)^T psi, with R_j = z0 D2u + z1 D1u + z2 u - z3 - z4 x - z5 x^2
    // (interior) and R_0 = u_0 - z6, R_{M+1} = u_{M+1} - z7. O(M), no Jacobian is formed.
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
    for (int j = 1; j <= M_; ++j) {
        const double p = psi[j];
        s0 += p * ((u[j + 1] - 2.0 * u[j] + u[j - 1]) * invDx2_);
        s1 += p * ((u[j + 1] - u[j - 1]) * inv2Dx_);
        s2 += p * u[j];
        s3 += p;
        s4 += p * x_[j];
        s5 += p * x2_[j];
    }
    g.assign(8, 0.0);
    g[0] = -s0 + 2.0 * opt_.lambda * (z[0] - opt_.lambdaTarget);
    g[1] = -s1;
    g[2] = -s2;
    g[3] = s3;
    g[4] = s4;
    g[5] = s5;
    g[6] = ws.psiLeft;
    g[7] = ws.psiRight;
}

double SecondOrderOde::objective(const Vec& z, const Workspace& w) const {
    const auto& ws = cast(w);
    double f = 0.0;
    for (std::size_t i = 0; i < I_.size(); ++i) {
        const double e = ws.u[I_[i]] - uStar_[i];
        f += e * e;
    }
    const double r = z[0] - opt_.lambdaTarget;
    return f + opt_.lambda * r * r;
}

void SecondOrderOde::resetWarmStart(Workspace& w, Equation eq) const {
    auto& ws = cast(w);
    if (eq == Equation::State) {
        std::fill(ws.u.begin(), ws.u.end(), 0.0);
        ws.hasState = false;
    } else {
        std::fill(ws.y.begin(), ws.y.end(), 0.0);
    }
    ws.hasAdjoint = false;
}

Field SecondOrderOde::stateField(const Workspace& w) const {
    Field fld;
    fld.name = "u";
    fld.rows = P_;
    fld.cols = 1;
    fld.x = x_;
    fld.values = cast(w).u;
    return fld;
}

Measurements SecondOrderOde::measurements() const {
    Measurements m;
    for (std::size_t i = 0; i < I_.size(); ++i) {
        m.index.push_back(I_[i]);
        m.x.push_back(x_[I_[i]]);
        m.target.push_back(uStar_[i]);
    }
    return m;
}

std::vector<std::pair<std::string, std::string>> SecondOrderOde::describe() const {
    return {{"type", "ode"},
            {"M", std::to_string(M_)},
            {"nP", std::to_string(opt_.nP)},
            {"measurements", std::to_string(I_.size())},
            {"z_ref", fmtVec(opt_.zRef)},
            {"lambda", std::to_string(opt_.lambda)},
            {"omega", opt_.omega == OmegaFormula::Thesis ? "thesis_eq_2_48" : "legacy"},
            {"state_guess", toString(opt_.stateGuess)},
            {"adjoint_guess", toString(opt_.adjointGuess)},
            {"state_solver", "sor"},
            {"adjoint_solver", "sor"}};
}

double SecondOrderOde::analyticalSolution(const Vec& z, double x) {
    require(z.size() == 8, "ode: analyticalSolution expects 8 parameters");
    require(std::abs(z[0]) > 1e-14 && std::abs(z[2]) > 1e-14, "ode: z0 and z2 must be nonzero");
    const double disc = z[1] * z[1] - 4.0 * z[0] * z[2];
    require(disc >= 0.0, "ode: analyticalSolution needs real characteristic roots");
    const double sq = std::sqrt(disc);
    const double rp = 0.5 * (-z[1] + sq) / z[0];
    const double rm = 0.5 * (-z[1] - sq) / z[0];
    const double z2 = z[2], z22 = z2 * z2, z23 = z22 * z2;
    // particular solution y_p(x) = A x^2 + B x + C
    const double A = z[5] / z2;
    const double B = z[4] / z2 - 2.0 * z[1] * z[5] / z22;
    const double C = z[3] / z2 - z[1] * z[4] / z22 - 2.0 * z[0] * z[5] / z22 + 2.0 * z[1] * z[1] * z[5] / z23;
    // homogeneous part k1 e^{rm x} + k2 e^{rp x} matching y(0) = z6, y(1) = z7
    const double y0 = z[6] - C;
    const double y1 = z[7] - (A + B + C);
    const double ep = std::exp(rp), em = std::exp(rm);
    const double den = ep - em;
    const double k1 = (y0 * ep - y1) / den;
    const double k2 = (y1 - y0 * em) / den;
    return k1 * std::exp(rm * x) + k2 * std::exp(rp * x) + A * x * x + B * x + C;
}

}  // namespace simopt::problems
