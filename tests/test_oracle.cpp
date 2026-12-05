// Oracle invariants: ARTEA's acceptance tests (Alg. 7), the error condition H.12 when certified
// with gamma <= zeta/(2D), and the bookkeeping fixed in this version.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "simopt/oracle/artea.hpp"
#include "simopt/oracle/calibrated_gamma.hpp"
#include "simopt/problems/laplace2d.hpp"
#include "simopt/problems/second_order_ode.hpp"

using namespace simopt;
using namespace simopt::oracle;
using Catch::Approx;

namespace {
problems::SecondOrderOde smallOde(int M = 32) {
    problems::SecondOrderOde::Options o;
    o.M = M;
    return problems::SecondOrderOde(o);
}
const Vec kZ0 = {1.5, 2.0, -7.0, 0.2, -0.4, 0.1, 1.0, -0.2};
}  // namespace

TEST_CASE("ARTEA: a certified gradient satisfies the acceptance tests of Alg. 7", "[oracle]") {
    auto p = smallOde();
    ArteaParams prm;
    ArteaOracle o(p, std::make_unique<FixedGamma>(1e-3, 1e-3), prm);
    const auto r = o.evaluate({kZ0, 0, kNaN, 1e-3});
    REQUIRE(r.ok);
    REQUIRE(r.certified);
    CHECK(r.stats.stateResidual <= 1e-3 * r.gradNorm);
    CHECK(r.stats.adjointResidual <= 1e-3 * r.gradNorm);
    // next iteration starts from tau = 0.5 gamma g_{k-1} (lines 4 and 12)
    const auto r2 = o.evaluate({kZ0, 1, r.gradNorm, 1e-3});
    CHECK(r2.certified);
}

TEST_CASE("ARTEA: H.12 holds when gamma <= zeta/(2D)", "[oracle][theory]") {
    // Measure D_R, D_psi with the calibrating controller, then run ARTEA with the admissible
    // gamma and compare with a tight reference gradient: ||g~ - grad F|| <= zeta ||grad F||.
    for (int M : {32, 64}) {
        auto p = smallOde(M);
        CalibratedGamma::Options co;
        co.costSplit = "equal";
        ArteaOracle o(p, std::make_unique<CalibratedGamma>(co), ArteaParams{});
        const double zeta = 0.1;
        Vec z = kZ0;
        const auto r = o.evaluate({z, 0, kNaN, zeta});
        REQUIRE(r.certified);
        const auto ref = referenceGradient(p, z, 1e-12);
        CHECK(norm2(r.grad - ref.grad) <= zeta * ref.gradNorm);
    }
}

TEST_CASE("ARTEA: floor stops pointless retries and reports not certified", "[oracle]") {
    auto p = smallOde();
    ArteaParams prm;
    prm.floorR = prm.floorPsi = 1e-2;  // floor far above gamma g: tests can never pass
    ArteaOracle o(p, std::make_unique<FixedGamma>(1e-9, 1e-9), prm);
    const auto r = o.evaluate({kZ0, 0, kNaN, 1e-3});
    CHECK(r.ok);
    CHECK_FALSE(r.certified);
    CHECK(r.stats.stateSolves == 1);    // no retry: the tolerance is already at the floor
    CHECK(r.stats.adjointSolves == 1);
}

TEST_CASE("ARTEA: the adjoint counter restarts for every new state (Alg. 7, line 14)", "[oracle]") {
    auto p = smallOde();
    ArteaParams prm;
    prm.maxStateTries = 3;
    prm.maxAdjointTries = 2;
    prm.floorR = prm.floorPsi = 1e-300;
    // gamma so small that both tests fail until the solvers hit rounding
    ArteaOracle o(p, std::make_unique<FixedGamma>(1e-18, 1e-18), prm);
    const auto r = o.evaluate({kZ0, 0, kNaN, 1e-3});
    CHECK(r.stats.stateSolves <= 3);
    CHECK(r.stats.adjointSolves <= 2 * r.stats.stateSolves);
    CHECK(r.stats.adjointSolves >= r.stats.stateSolves);  // every state gets its own adjoint loop
}

TEST_CASE("Fixed-tolerance oracle solves once per equation", "[oracle]") {
    problems::Laplace2D::Options lo;
    lo.M = 12;
    problems::Laplace2D p(lo);
    FixedToleranceOracle o(p, 1e-9, 1e-9);
    const auto r = o.evaluate({Vec{0.5, 1.0, 0.25}, 0, kNaN, 0.0});
    CHECK(r.certified);
    CHECK(r.stats.stateSolves == 1);
    CHECK(r.stats.adjointSolves == 1);
    const auto ref = referenceGradient(p, {0.5, 1.0, 0.25}, 1e-12);
    CHECK(norm2(r.grad - ref.grad) <= 1e-6 * ref.gradNorm);
}
