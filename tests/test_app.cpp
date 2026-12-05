// Input layer: presets, overrides and the builder.
#include <catch2/catch_test_macros.hpp>

#include "simopt/app/config.hpp"
#include "simopt/app/runner.hpp"

using namespace simopt;
using namespace simopt::app;

TEST_CASE("Presets resolve and user values override them", "[app]") {
    json user = {{"preset", "thesis"}, {"method", "igd"}, {"problem", {{"type", "ode"}, {"M", 20}}}};
    const json c = resolve(user, {"oracle.gamma.gamma1=50", "stop.grad_tol=1e-4"});
    CHECK(c["problem"]["M"] == 20);
    CHECK(c["problem"]["nP"] == 12);
    CHECK(c["oracle"]["gamma"]["gamma1"] == 50);
    CHECK(c["oracle"]["gamma"]["gamma2"] == 3.0);
    CHECK(c["stop"]["grad_tol"] == 1e-4);
    CHECK(c["problem"]["state_guess"] == "boundary");
}

TEST_CASE("Thesis IBFGS gammas follow Sec. 7.1", "[app]") {
    CHECK(presetDefaults("thesis", "ode", "ibfgs")["oracle"]["gamma"]["gamma1"] == 1e-3);
    CHECK(presetDefaults("thesis", "laplace", "ibfgs")["oracle"]["gamma"]["gamma1"] == 1e-1);
    CHECK(presetDefaults("thesis", "ode", "gd")["oracle"]["tau_R"] == 1e-9);
}

TEST_CASE("Bad configuration is reported, not silently accepted", "[app]") {
    json user = {{"problem", {{"type", "ode"}}}, {"method", "newton"}};
    CHECK_THROWS_AS(resolve(user), ConfigError);
    json bad = resolve({{"problem", {{"type", "ode"}, {"M", 16}}}, {"method", "ibfgs"}});
    bad["direction"]["curvature"] = "magic";
    CHECK_THROWS_AS(build(bad, nullptr), ConfigError);
}

TEST_CASE("A small run converges end to end", "[app][integration]") {
    json user = {{"preset", "recommended"}, {"method", "ibfgs"}, {"problem", {{"type", "ode"}, {"M", 16}}},
                 {"stop", {{"grad_tol", 1e-5}}}, {"output", {{"dir", ""}}}};
    const auto out = runExperiment(resolve(user), false);
    CHECK(out.summary.converged);
    CHECK(out.record["reference"]["grad_norm"].get<double>() < 3e-5);
}
