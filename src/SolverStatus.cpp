#include "SolverStatus.hpp"
#include "Utils.hpp"
#include "json.hpp"
#include <sstream>
#include <iomanip>
#include <limits>
#include <fstream>

SolverStatus::SolverStatus() {
    clear();
}

void SolverStatus::clear() {
    // Reset flags and counts
    setValidSolution(false);
    setIsConverged(false);
    setNumIterations(0);
    setFinalResidualNorm(0.0);
    setSolveTime(0.0);

    // Reset stop reason
    setStopReason(StopReason::Unknown);

#ifdef HISTORY
    // Enable and clear history
    setIsHistoryEnabled(true);
    setResidualHistory({});
#else
    setIsHistoryEnabled(false);
#endif
}

std::string SolverStatus::toString() const {
    std::ostringstream oss;
    oss << "=== Solver Status ===\n";

    // Scientific format for small/large numbers, 3 digits after the decimal
    oss << "Final Residual Norm   : "
        << std::scientific << std::setprecision(6)
        << getFinalResidualNorm()
        << std::defaultfloat << "\n";

    oss << "Iterations            : " << getNumIterations() << "\n";

    oss << "Solve Time (s)        : "
        << std::scientific << std::setprecision(3)
        << getSolveTime()
        << std::defaultfloat << "\n";

    oss << "Valid Solution        : " << (getValidSolution() ? "Yes" : "No") << "\n";
    oss << "Stop Reason           : " << stopReasonToString(getStopReason()) << "\n";
    return oss.str();
}

std::ostream& operator<<(std::ostream& os, const SolverStatus& status) {
    os << status.toString();
    return os;
}

bool SolverStatus::operator==(const SolverStatus& o) const {

    // Compare simple flags and integers
    if (validSolution_    != o.validSolution_)    return false;
    if (isConverged_      != o.isConverged_)      return false;
    if (numIterations_    != o.numIterations_)    return false;
    if (stopReason_       != o.stopReason_)       return false;
    if (isHistoryEnabled_ != o.isHistoryEnabled_) return false;

    // Compare doubles with tolerance
    if (!Utils::areDoublesEqual(finalResidualNorm_, o.finalResidualNorm_)) return false;
    if (!Utils::areDoublesEqual(solveTime_,          o.solveTime_))       return false;

    // Compare history vectors only if enabled
    if (isHistoryEnabled_) {
        if (!Utils::areVectorsEqual(residualHistory_, o.residualHistory_)) return false;
    }

    return true;
}

void SolverStatus::saveResidualHistoryToCsv(const std::filesystem::path& filepath) const {
    if (!getIsHistoryEnabled()) {
        throw std::logic_error("Residual history is disabled. Cannot save to CSV.");
    }

    std::ofstream file(filepath);
    if (!file) {
        throw std::runtime_error("Failed to open file for writing: " + filepath.string());
    }

    file << "iteration,residual_norm\n";
    const auto& history = getResidualHistory();
    for (std::size_t i = 0; i < history.size(); ++i) {
        file << i << "," << std::setprecision(16) << history[i] << "\n";
    }
}

void SolverStatus::loadResidualHistoryFromCsv(const std::filesystem::path& filepath) {
    if (!getIsHistoryEnabled()) {
        throw std::logic_error("Residual history is disabled. Cannot load from CSV.");
    }

    std::ifstream file(filepath);
    if (!file) {
        throw std::runtime_error("Failed to open file for reading: " + filepath.string());
    }

    std::string line;
    std::vector<double> history;
    bool firstLine = true;

    while (std::getline(file, line)) {
        if (firstLine) {
            // Skip header
            firstLine = false;
            continue;
        }

        std::istringstream ss(line);
        std::string indexStr, valueStr;

        if (!std::getline(ss, indexStr, ',') || !std::getline(ss, valueStr)) {
            throw std::invalid_argument("Malformed CSV line: " + line);
        }

        try {
            double val = std::stod(valueStr);
            if (!std::isfinite(val)) {
                throw std::invalid_argument("Non-finite value in residual history: " + valueStr);
            }
            history.push_back(val);
        } catch (const std::exception& e) {
            throw std::invalid_argument("Failed to parse residual value: " + valueStr);
        }
    }

    setResidualHistory(history);
}


void SolverStatus::saveToJson(const std::filesystem::path& filepath) const {
    std::ofstream file(filepath);
    if (!file) {
        throw std::runtime_error("Failed to open file for writing: " + filepath.string());
    }

    nlohmann::json j;
    j["validSolution"]     = getValidSolution();
    j["isConverged"]       = getIsConverged();
    j["numIterations"]     = getNumIterations();
    j["finalResidualNorm"] = getFinalResidualNorm();
    j["solveTime"]         = getSolveTime();
    j["residualHistory"]   = getResidualHistory();  // This will serialize the vector
    j["isHistoryEnabled"]  = getIsHistoryEnabled();
    j["stopReason"]        = stopReasonToString(getStopReason());

    file << j.dump(4);  // Pretty-printed with indentation = 4
}

SolverStatus SolverStatus::loadFromJson(const std::filesystem::path& filepath) {
    std::ifstream file(filepath);
    if (!file) {
        throw std::runtime_error("Failed to open file for reading: " + filepath.string());
    }

    nlohmann::json j;
    try {
        file >> j;
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to parse JSON: " + std::string(e.what()));
    }

    SolverStatus status;

    try {
        if (!j.contains("validSolution") || !j["validSolution"].is_boolean()) {
            throw std::runtime_error("Missing or invalid 'validSolution' field.");
        }
        status.setValidSolution(j["validSolution"]);

        if (!j.contains("isConverged") || !j["isConverged"].is_boolean()) {
            throw std::runtime_error("Missing or invalid 'isConverged' field.");
        }
        status.setIsConverged(j["isConverged"]);

        if (!j.contains("numIterations") || !j["numIterations"].is_number_integer()) {
            throw std::runtime_error("Missing or invalid 'numIterations' field.");
        }
        status.setNumIterations(j["numIterations"]);

        if (!j.contains("finalResidualNorm") || !j["finalResidualNorm"].is_number()) {
            throw std::runtime_error("Missing or invalid 'finalResidualNorm' field.");
        }
        status.setFinalResidualNorm(j["finalResidualNorm"]);

        if (!j.contains("solveTime") || !j["solveTime"].is_number()) {
            throw std::runtime_error("Missing or invalid 'solveTime' field.");
        }
        status.setSolveTime(j["solveTime"]);

        if (!j.contains("isHistoryEnabled") || !j["isHistoryEnabled"].is_boolean()) {
            throw std::runtime_error("Missing or invalid 'isHistoryEnabled' field.");
        }
        status.setIsHistoryEnabled(j["isHistoryEnabled"]);

        // Only attempt to read residualHistory if history is enabled
        if (status.getIsHistoryEnabled()) {
            if (!j.contains("residualHistory") || !j["residualHistory"].is_array()) {
                throw std::runtime_error("Missing or invalid 'residualHistory' field.");
            }

            std::vector<double> resHist = j["residualHistory"].get<std::vector<double>>();
            status.setResidualHistory(resHist);
        }

        if (!j.contains("stopReason") || !j["stopReason"].is_string()) {
            throw std::runtime_error("Missing or invalid 'stopReason' field.");
        }
        status.setStopReason(stringToStopReason(j["stopReason"]));
    } catch (const std::exception& e) {
        throw std::runtime_error("SolverStatus::loadFromJson failed: " + std::string(e.what()));
    }

    return status;
}

std::string SolverStatus::stopReasonToString(SolverStatus::StopReason reason) {
    switch (reason) {
        case StopReason::Converged:
            return "Converged";
        case StopReason::MaxIterations:
            return "Maximum iterations reached";
        case StopReason::DivergedResidual:
            return "Residual norm diverged — possible numerical instability";
        case StopReason::Stagnation:
            return "Stagnation detected";
        case StopReason::InvalidInput:
            return "Invalid Input";
        case StopReason::SystemError:
            return "System Error";
        case StopReason::Unknown:
            return "Unknown";
        default:
            throw std::invalid_argument("Unrecognized StopReason enum value.");
    }
}

SolverStatus::StopReason SolverStatus::stringToStopReason(const std::string& name) {
    if (name == "Converged") {
        return StopReason::Converged;
    } else if (name == "Maximum iterations reached") {
        return StopReason::MaxIterations;
    } else if (name == "Residual norm diverged — possible numerical instability") {
        return StopReason::DivergedResidual;
    } else if (name == "Stagnation detected") {
        return StopReason::Stagnation;
    } else if (name == "Invalid input") {
        return StopReason::InvalidInput;
    } else if (name == "Unknown") {
        return StopReason::Unknown;
    } else {
        throw std::invalid_argument("stringToStopReason: Invalid stop-reason string: " + name);
    }
}

bool SolverStatus::getValidSolution() const {
    return validSolution_;
}

void SolverStatus::setValidSolution(bool valid) {
    validSolution_ = valid;
}

bool SolverStatus::getIsConverged() const {
    return isConverged_;
}

void SolverStatus::setIsConverged(bool converged) {
    isConverged_ = converged;
}

int SolverStatus::getNumIterations() const {
    return numIterations_;
}

void SolverStatus::setNumIterations(int n) {
    if (n < 0) {
        throw std::invalid_argument("Number of iterations must be non-negative.");
    }
    numIterations_ = n;
}   

double SolverStatus::getFinalResidualNorm() const {
    return finalResidualNorm_;
}

void SolverStatus::setFinalResidualNorm(double r) {
    if (r < 0.0 || !std::isfinite(r)) {
        throw std::invalid_argument("Final residual norm must be non-negative and finite.");
    }
    finalResidualNorm_ = r;
}

double SolverStatus::getSolveTime() const {
    return solveTime_;
}

void SolverStatus::setSolveTime(double t) {
    if (t < 0.0 || !std::isfinite(t)) {
        throw std::invalid_argument("Solve time must be non-negative and finite.");
    }
    solveTime_ = t;
}

const std::vector<double>& SolverStatus::getResidualHistory() const {
    return residualHistory_;
}

void SolverStatus::setResidualHistory(const std::vector<double>& history) {
    Utils::validateHistoryVector(history, "residualHistory");
    residualHistory_ = history;
}

bool SolverStatus::getIsHistoryEnabled() const {
    return isHistoryEnabled_;
}

void SolverStatus::setIsHistoryEnabled(bool enabled) {
    isHistoryEnabled_ = enabled;
}

SolverStatus::StopReason SolverStatus::getStopReason() const {
    return stopReason_;
}

void SolverStatus::setStopReason(SolverStatus::StopReason reason) {
    stopReason_ = reason;
}