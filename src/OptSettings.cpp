#include "OptSettings.hpp"
#include "json.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <iostream>

// === Default Constructor ===
OptSettings::OptSettings() {
    setZ0(arma::vec{0.0});
    setTauPsiInit(5.865e-02);
    setTauRInit(1.825e-03);
    setStepStrategy(StepSizeStrategy::Fixed);
    setStepSize(1e-2);  // default tInit
    setMaxIters(1'000'000);
    setGradTol(1e-6);
    setMaxTime(1e6);
}

// === Constructor: Only z0 ===
OptSettings::OptSettings(const arma::vec& z0) {
    setZ0(z0);
    setTauPsiInit(5.865e-02);
    setTauRInit(1.825e-03);
    setStepStrategy(StepSizeStrategy::Fixed);
    setStepSize(1e-2);  // default tInit
    setMaxIters(1'000'000);
    setGradTol(1e-6);
    setMaxTime(1e6);
}

// === Constructor: z0 and tInit only ===
OptSettings::OptSettings(const arma::vec& z0, double tInit) {
    setZ0(z0);
    setTauPsiInit(5.865e-02);
    setTauRInit(1.825e-03);
    setStepStrategy(StepSizeStrategy::Fixed);
    setStepSize(tInit);  // custom tInit
    setMaxIters(1'000'000);
    setGradTol(1e-6);
    setMaxTime(1e6);
}

// === Full Constructor ===
OptSettings::OptSettings(const arma::vec& z0,
                         double tauPsiInit,
                         double tauRInit,
                         StepSizeStrategy strategy,
                         int maxIters,
                         double gradTol,
                         double maxTime,
                         double tInit) {
    setZ0(z0);
    setTauPsiInit(tauPsiInit);
    setTauRInit(tauRInit);
    setStepStrategy(strategy);
    setStepSize(tInit);  // use provided tInit
    setMaxIters(maxIters);
    setGradTol(gradTol);
    setMaxTime(maxTime);
}

// === Setters ===
void OptSettings::setZ0(const arma::vec& z0) {
    if (z0.n_elem == 0)
        throw std::invalid_argument("z0 is empty.");
    if (!z0.is_finite())
        throw std::invalid_argument("z0 contains NaN or Inf.");
    z0_ = z0;
}

void OptSettings::setTauPsiInit(double tau) {
    if (tau <= 1e-10 || tau >= 1.0)
        throw std::invalid_argument("tauPsiInit must be in the range (1e-10, 1).");
    tauPsiInit_ = tau;
}

void OptSettings::setTauRInit(double tau) {
    if (tau <= 1e-10 || tau >= 1.0)
        throw std::invalid_argument("tauRInit must be in the range (1e-10, 1).");
    tauRInit_ = tau;
}

void OptSettings::setStepStrategy(StepSizeStrategy strategy) {
    strategy_ = strategy;
}

void OptSettings::setMaxIters(int maxIters) {
    if (maxIters <= 0)
        throw std::invalid_argument("maxIters must be > 0.");
    maxIters_ = maxIters;
}

void OptSettings::setGradTol(double tol) {
    if (tol <= 1e-12 || tol >= 1.0)
        throw std::invalid_argument("gradTol must be in the range (1e-12, 1).");
    gradTol_ = tol;
}

void OptSettings::setMaxTime(double seconds) {
    if (seconds < 1.0)
        throw std::invalid_argument("maxTime must be >= 1.0 second.");
    maxTime_ = seconds;
}

// === Getters ===
const arma::vec& OptSettings::getZ0() const { return z0_; }
double OptSettings::getTauPsiInit() const { return tauPsiInit_; }
double OptSettings::getTauRInit() const { return tauRInit_; }
StepSizeStrategy OptSettings::getStepStrategy() const { return strategy_; }
int OptSettings::getMaxIters() const { return maxIters_; }
double OptSettings::getGradTol() const { return gradTol_; }
double OptSettings::getMaxTime() const { return maxTime_; }

void OptSettings::saveToJson(const std::filesystem::path& filepath) const {
    nlohmann::json j;
    j["z0"] = std::vector<double>(z0_.begin(), z0_.end());
    j["tauPsiInit"] = tauPsiInit_;
    j["tauRInit"] = tauRInit_;
    j["gradTol"] = gradTol_;
    j["maxIters"] = maxIters_;
    j["maxTime"] = maxTime_;
    j["stepStrategy"] = stepStrategyToString(strategy_);
    j["tInit"] = tInit_;  // ← Use the correct field name

    std::ofstream file(filepath);
    if (!file)
        throw std::runtime_error("Failed to open file for writing: " + filepath.string());

    file << std::setw(4) << j << std::endl;
}


OptSettings OptSettings::loadFromJson(const std::filesystem::path& filepath) {
    std::ifstream file(filepath);
    if (!file)
        throw std::runtime_error("Failed to open file for reading: " + filepath.string());

    nlohmann::json j;
    try {
        file >> j;

        arma::vec z0 = arma::vec(j.at("z0").get<std::vector<double>>());
        double tauPsi = j.at("tauPsiInit").get<double>();
        double tauR = j.at("tauRInit").get<double>();
        StepSizeStrategy strategy = stringToStepStrategy(j.at("stepStrategy").get<std::string>());
        int maxIters = j.at("maxIters").get<int>();
        double gradTol = j.at("gradTol").get<double>();
        double maxTime = j.at("maxTime").get<double>();
        double tInit = j.at("tInit").get<double>();

        return OptSettings(z0, tauPsi, tauR, strategy, maxIters, gradTol, maxTime, tInit);

    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to parse OptSettings from JSON: " + std::string(e.what()));
    }
}


std::string OptSettings::stepStrategyToString(StepSizeStrategy strategy) {
    switch (strategy) {
        case StepSizeStrategy::Fixed: return "Fixed";
        case StepSizeStrategy::Diminishing: return "Diminishing";
        default: return "Unknown";
    }
}

StepSizeStrategy OptSettings::stringToStepStrategy(const std::string& name) {
    if (name == "Fixed") return StepSizeStrategy::Fixed;
    if (name == "Diminishing") return StepSizeStrategy::Diminishing;
    throw std::invalid_argument("Invalid step strategy name: " + name);
}

bool OptSettings::operator==(const OptSettings& other) const {
    return arma::approx_equal(z0_, other.z0_, "absdiff", 1e-12) &&
           std::abs(tauPsiInit_ - other.tauPsiInit_) < 1e-12 &&
           std::abs(tauRInit_ - other.tauRInit_) < 1e-12 &&
           std::abs(gradTol_ - other.gradTol_) < 1e-12 &&
           std::abs(tInit_ - other.tInit_) < 1e-12 &&
           maxIters_ == other.maxIters_ &&
           std::abs(maxTime_ - other.maxTime_) < 1e-6 &&
           strategy_ == other.strategy_;
}

std::ostream& operator<<(std::ostream& os, const OptSettings& settings) {
    os << settings.toString();
    return os;
}

// === toString() ===
std::string OptSettings::toString() const {
    std::ostringstream oss;

    const std::string CYAN   = "\033[36m";
    const std::string YELLOW = "\033[33m";
    const std::string RESET  = "\033[0m";

    oss << CYAN << "=== Optimization Settings ===" << RESET << "\n";
    oss << YELLOW << std::setw(22) << "z0 dimension: "    << RESET << z0_.n_elem << "\n";
    oss << YELLOW << std::setw(22) << "tauPsiInit: "      << RESET << std::scientific << std::setprecision(3) << tauPsiInit_ << "\n";
    oss << YELLOW << std::setw(22) << "tauRInit: "        << RESET << std::scientific << std::setprecision(3) << tauRInit_ << "\n";
    oss << YELLOW << std::setw(22) << "Step size t: "     << RESET << std::scientific << std::setprecision(3) << tInit_ << "\n";
    oss << YELLOW << std::setw(22) << "Step strategy: "   << RESET
        << (strategy_ == StepSizeStrategy::Fixed ? "Fixed" : "Diminishing") << "\n";
    oss << YELLOW << std::setw(22) << "Max iterations: "  << RESET << maxIters_ << "\n";
    oss << YELLOW << std::setw(22) << "Gradient tol: "    << RESET << std::scientific << std::setprecision(3) << gradTol_ << "\n";
    oss << YELLOW << std::setw(22) << "Max time (s): "    << RESET << std::scientific << std::setprecision(3) << maxTime_ << "\n";
    oss << CYAN << "=============================" << RESET << "\n";
     z0_.print("z0 = ");

    return oss.str();
}


void OptSettings::setStepSize(double t) {
    if (t <= 0.0 || std::isnan(t) || std::isinf(t)) {
        throw std::invalid_argument("Step size must be positive and finite.");
    }
    tInit_ = t;
}

double OptSettings::getStepSize() const {
    return tInit_;
}

double OptSettings::computeStepSize(int k) const {
    if (strategy_ == StepSizeStrategy::Fixed) {
        return tInit_;
    } else if (strategy_ == StepSizeStrategy::Diminishing) {
        return tInit_ / (k + 1.0);
    } else {
        throw std::logic_error("Unknown step size strategy.");
    }
}