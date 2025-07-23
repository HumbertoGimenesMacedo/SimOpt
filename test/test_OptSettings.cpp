#include "catch.hpp"
#include "OptSettings.hpp"
#include <fstream>
#include <filesystem>

TEST_CASE("OptSettings: Constructor and Getters") {
    arma::vec z = {1.0, 2.0};
    OptSettings settings(z);

    REQUIRE(settings.getZ0().n_elem == 2);
    REQUIRE(settings.getTauPsiInit() == Approx(5.865e-2));
    REQUIRE(settings.getTauRInit() == Approx(1.825e-3));
    REQUIRE(settings.getStepStrategy() == StepSizeStrategy::Fixed);
    REQUIRE(settings.getMaxIters() == 1'000'000);
    REQUIRE(settings.getGradTol() == Approx(1e-6));
    REQUIRE(settings.getMaxTime() == Approx(1e6));
}

TEST_CASE("OptSettings: Invalid z0 throws") {
    arma::vec empty;
    REQUIRE_THROWS_AS(OptSettings(empty), std::invalid_argument);

    arma::vec bad = {1.0, arma::datum::inf};
    REQUIRE_THROWS_AS(OptSettings(bad), std::invalid_argument);

    arma::vec nanVec = {1.0, arma::datum::nan};
    REQUIRE_THROWS_AS(OptSettings(nanVec), std::invalid_argument);
}

TEST_CASE("OptSettings: Invalid setters throw") {
    arma::vec z = {1.0, 2.0};
    OptSettings settings(z);

    REQUIRE_THROWS_AS(settings.setTauPsiInit(0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(settings.setTauRInit(-1e-3), std::invalid_argument);
    REQUIRE_THROWS_AS(settings.setMaxIters(0), std::invalid_argument);
    REQUIRE_THROWS_AS(settings.setGradTol(-1e-8), std::invalid_argument);
    REQUIRE_THROWS_AS(settings.setMaxTime(0.0), std::invalid_argument);
}

TEST_CASE("OptSettings: toString outputs formatted info") {
    arma::vec z = {1.0, 2.0};
    OptSettings settings(z);
    std::string output = settings.toString();

    REQUIRE(output.find("tauPsiInit") != std::string::npos);
    REQUIRE(output.find("Gradient tol") != std::string::npos);
    REQUIRE(output.find("Step strategy") != std::string::npos);
}

TEST_CASE("OptSettings: Save and Load JSON") {
    arma::vec z0 = {4.0, 5.0, 6.0};
    OptSettings original(z0, 0.05, 0.001, StepSizeStrategy::Diminishing, 5000, 1e-5, 2000.0, 1e-2);

    std::filesystem::path filepath = "temp_opt_settings.json";
    original.saveToJson(filepath);

    OptSettings loaded = OptSettings::loadFromJson(filepath);
    REQUIRE(original == loaded);

    std::filesystem::remove(filepath);
}

TEST_CASE("StepSizeStrategy: Conversion utilities") {
    REQUIRE(OptSettings::stepStrategyToString(StepSizeStrategy::Fixed) == "Fixed");
    REQUIRE(OptSettings::stepStrategyToString(StepSizeStrategy::Diminishing) == "Diminishing");

    REQUIRE(OptSettings::stringToStepStrategy("Fixed") == StepSizeStrategy::Fixed);
    REQUIRE(OptSettings::stringToStepStrategy("Diminishing") == StepSizeStrategy::Diminishing);
    REQUIRE_THROWS_AS(OptSettings::stringToStepStrategy("invalid"), std::invalid_argument);
}

TEST_CASE("OptSettings: Edge case parameter values") {
    arma::vec z = {0.0, 1e-100, 1e100};
    OptSettings settings(z);

    REQUIRE_NOTHROW(settings.setTauPsiInit(1.01e-10));
    REQUIRE_NOTHROW(settings.setTauPsiInit(0.9999));

    REQUIRE_NOTHROW(settings.setTauRInit(1.01e-10));
    REQUIRE_NOTHROW(settings.setTauRInit(0.9999));

    REQUIRE_NOTHROW(settings.setGradTol(1.01e-12));
    REQUIRE_NOTHROW(settings.setGradTol(0.9999));

    REQUIRE_NOTHROW(settings.setMaxTime(1.0));
    REQUIRE_NOTHROW(settings.setMaxTime(1e6));
}

TEST_CASE("OptSettings: Repeated setting and long vector") {
    arma::vec z0(1000, arma::fill::randu);
    OptSettings settings(z0);

    settings.setMaxIters(500);
    settings.setMaxIters(500);
    REQUIRE(settings.getMaxIters() == 500);

    REQUIRE(settings.getZ0().n_elem == 1000);
}