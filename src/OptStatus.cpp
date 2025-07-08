#include "OptStatus.hpp"
#include "json.hpp"
#include "Utils.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>

void OptStatus::saveToJson(const std::filesystem::path& filepath) const {
    std::ofstream file(filepath);
    if (!file) {
        throw std::runtime_error("Failed to open file for writing: " + filepath.string());
    }

    nlohmann::json j;

    j["optVector"] = std::vector<double>(getOptVector().begin(), getOptVector().end());
    j["optValue"] = getOptValue();
    j["optGradNorm"] = getOptGradNorm();
    j["isOptConverged"] = getIsOptConverged();
    j["optStopReason"] = stopReasonToString(getOptStopReason());

    j["optTime"] = getOptTime();
    j["optIterations"] = getOptIterations();

    j["fitnessHistory"] = getFitnessHistory();
    j["gradNormHistory"] = getGradNormHistory();
    j["timeHistory"] = getTimeHistory();

    j["numSolverCalls"] = getNumSolverCalls();
    j["numAdjointCalls"] = getNumAdjointCalls();
    j["solverCallsPerIter"] = getSolverCallsPerIter();
    j["adjointCallsPerIter"] = getAdjointCallsPerIter();

    j["finalResidualNorm"] = getFinalResidualNorm();
    j["finalAdjointResidual"] = getFinalAdjointResidual();

    j["algorithmType"] = algorithmTypeToString(getAlgorithmType());
    j["isHistoryEnabled"] = getIsHistoryEnabled();

    file << std::setw(4) << j << std::endl;
}

OptStatus OptStatus::loadFromJson(const std::filesystem::path& filepath) {
    std::ifstream file(filepath);
    if (!file) {
        throw std::runtime_error("Failed to open file for reading: " + filepath.string());
    }

    nlohmann::json j;
    file >> j;

    OptStatus status;

    // === Final Results ===
    status.setOptVector(arma::vec(j.at("optVector").get<std::vector<double>>()));
    status.setOptValue(j.at("optValue").get<double>());
    status.setOptGradNorm(j.at("optGradNorm").get<double>());
    status.setIsOptConverged(j.at("isOptConverged").get<bool>());
    status.setOptStopReason(stringToStopReason(j.at("optStopReason").get<std::string>()));

    // === Performance Metrics ===
    status.setOptTime(j.at("optTime").get<double>());
    status.setOptIterations(j.at("optIterations").get<int>());

    // === Algorithm Type ===
    status.setAlgorithmType(stringToAlgorithmType(j.at("algorithmType").get<std::string>()));

    // === Optional: History and Solver Info ===
    bool enableHistory = j.value("isHistoryEnabled", true);
    status.setIsHistoryEnabled(enableHistory);

    if (enableHistory) {
        status.setFitnessHistory(j.at("fitnessHistory").get<std::vector<double>>());
        status.setGradNormHistory(j.at("gradNormHistory").get<std::vector<double>>());
        status.setTimeHistory(j.at("timeHistory").get<std::vector<double>>());
        status.setSolverCallsPerIter(j.at("solverCallsPerIter").get<std::vector<int>>());
        status.setAdjointCallsPerIter(j.at("adjointCallsPerIter").get<std::vector<int>>());
    }

    // === Residual and Solver Calls ===
    status.setNumSolverCalls(j.at("numSolverCalls").get<int>());
    status.setNumAdjointCalls(j.at("numAdjointCalls").get<int>());
    status.setFinalResidualNorm(j.at("finalResidualNorm").get<double>());
    status.setFinalAdjointResidual(j.at("finalAdjointResidual").get<double>());

    return status;
}

void OptStatus::saveToCsv(const std::filesystem::path& filepath) const {
    if (!getIsHistoryEnabled()) {
        return; // History disabled, nothing to save
    }

    std::ofstream file(filepath);
    if (!file) {
        throw std::runtime_error("Failed to open file for writing: " + filepath.string());
    }

    // === Write Metadata ===
    file << "# Algorithm: " << algorithmTypeToString(getAlgorithmType()) << "\n";
    file << "# Stop Reason: " << stopReasonToString(getOptStopReason()) << "\n";
    file << "# Converged: " << (getIsOptConverged() ? "true" : "false") << "\n";
    file << "# Final Value: " << getOptValue() << "\n";
    file << "# Final Gradient Norm: " << getOptGradNorm() << "\n";
    file << "# Final Residual Norm: " << getFinalResidualNorm() << "\n";
    file << "# Final Adjoint Residual: " << getFinalAdjointResidual() << "\n";
    file << "# Total Time (s): " << getOptTime() << "\n";
    file << "# Iterations: " << getOptIterations() << "\n";
    file << "# Solver Calls: " << getNumSolverCalls() << "\n";
    file << "# Adjoint Calls: " << getNumAdjointCalls() << "\n";
    file << "\n";

    // === Column Header ===
    file << "Iter,Fitness,GradNorm,Time,SolverCalls,AdjointCalls\n";

    const auto& fitness = getFitnessHistory();
    const auto& gradNorms = getGradNormHistory();
    const auto& times = getTimeHistory();
    const auto& solverCalls = getSolverCallsPerIter();
    const auto& adjointCalls = getAdjointCallsPerIter();

    std::size_t N = fitness.size();
    for (std::size_t k = 0; k < N; ++k) {
        file << k << ","
             << std::setprecision(10) << fitness[k] << ","
             << gradNorms.at(k) << ","
             << times.at(k) << ",";

        if (k < solverCalls.size())
            file << solverCalls[k];
        file << ",";

        if (k < adjointCalls.size())
            file << adjointCalls[k];

        file << "\n";
    }
}

std::string OptStatus::toString(bool singleLine) const {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(6);

    if (singleLine) {
        oss << std::left
            << "Algorithm: "        << std::setw(12) << algorithmTypeToString(getAlgorithmType())   << " | "
            << "Stop: "             << std::setw(12) << stopReasonToString(getOptStopReason())       << " | "
            << "Conv: "             << std::setw(3)  << (getIsOptConverged() ? "Yes" : "No")          << " | "
            << "Iters: "            << std::setw(4)  << getOptIterations()                            << " | "
            << "Time(s): "          << std::setw(10) << getOptTime()                                  << " | "
            << "Obj: "              << std::setw(12) << getOptValue()                                 << " | "
            << "GradNorm: "         << std::setw(12) << getOptGradNorm()                              << " | "
            << "ResNorm: "          << std::setw(12) << getFinalResidualNorm()                        << " | "
            << "AdjRes: "           << std::setw(12) << getFinalAdjointResidual()                     << " | "
            << "Solves: "           << std::setw(4)  << getNumSolverCalls()                           << " | "
            << "Adjoints: "         << getNumAdjointCalls() 
            << std::endl;
    } else {
        oss << "========== Optimization Summary ==========\n";
        oss << "Algorithm          : " << algorithmTypeToString(getAlgorithmType()) << "\n";
        oss << "Stop Reason        : " << stopReasonToString(getOptStopReason()) << "\n";
        oss << "Converged          : " << (getIsOptConverged() ? "Yes" : "No") << "\n";
        oss << "Iterations         : " << getOptIterations() << "\n";
        oss << "Time (s)           : " << getOptTime() << "\n";
        oss << "Objective Value    : " << getOptValue() << "\n";
        oss << "Gradient Norm      : " << getOptGradNorm() << "\n";
        oss << "Residual Norm      : " << getFinalResidualNorm() << "\n";
        oss << "Adjoint Residual   : " << getFinalAdjointResidual() << "\n";
        oss << "Solver Calls       : " << getNumSolverCalls() << "\n";
        oss << "Adjoint Calls      : " << getNumAdjointCalls() << "\n";
        oss << "==========================================";
        oss << std::endl;
    }

    return oss.str();
}


std::ostream& operator<<(std::ostream& os, const OptStatus& status) {
    os << status.toString();
    return os;
}

bool OptStatus::operator==(const OptStatus& other) const {
    return Utils::areVectorsEqual(getOptVector(), other.getOptVector()) &&
           Utils::areDoublesEqual(getOptValue(), other.getOptValue()) &&
           Utils::areDoublesEqual(getOptGradNorm(), other.getOptGradNorm()) &&
           getIsOptConverged() == other.getIsOptConverged() &&
           getOptStopReason() == other.getOptStopReason() &&
           Utils::areDoublesEqual(getOptTime(), other.getOptTime()) &&
           getOptIterations() == other.getOptIterations() &&
           Utils::areVectorsEqual(getFitnessHistory(), other.getFitnessHistory()) &&
           Utils::areVectorsEqual(getGradNormHistory(), other.getGradNormHistory()) &&
           Utils::areVectorsEqual(getTimeHistory(), other.getTimeHistory()) &&
           getNumSolverCalls() == other.getNumSolverCalls() &&
           getNumAdjointCalls() == other.getNumAdjointCalls() &&
           getSolverCallsPerIter() == other.getSolverCallsPerIter() &&
           getAdjointCallsPerIter() == other.getAdjointCallsPerIter() &&
           Utils::areDoublesEqual(getFinalResidualNorm(), other.getFinalResidualNorm()) &&
           Utils::areDoublesEqual(getFinalAdjointResidual(), other.getFinalAdjointResidual()) &&
           getAlgorithmType() == other.getAlgorithmType() &&
           getIsHistoryEnabled() == other.getIsHistoryEnabled();
}

std::string OptStatus::algorithmTypeToString(AlgorithmType type) {
    switch (type) {
        case AlgorithmType::Exact: return "Exact";
        case AlgorithmType::Inexact: return "Inexact";
        case AlgorithmType::InexactBFGS: return "Inexact BFGS";
        default: throw std::invalid_argument("Unknown AlgorithmType.");
    }
}

OptStatus::AlgorithmType OptStatus::stringToAlgorithmType(const std::string& name) {
    if (name == "Exact") return AlgorithmType::Exact;
    if (name == "Inexact") return AlgorithmType::Inexact;
    if (name == "Inexact BFGS") return AlgorithmType::InexactBFGS;
    throw std::invalid_argument("Invalid algorithm type: " + name);
}

std::string OptStatus::stopReasonToString(StopReason reason) {
    switch (reason) {
        case StopReason::Converged: return "Converged";
        case StopReason::MaxIterations: return "MaxIterations";
        case StopReason::MaxTime: return "MaxTime";
        case StopReason::Diverged: return "Diverged";
        case StopReason::Unknown: return "Unknown";
        default: throw std::invalid_argument("Unknown StopReason.");
    }
}

OptStatus::StopReason OptStatus::stringToStopReason(const std::string& name) {
    if (name == "Converged") return StopReason::Converged;
    if (name == "MaxIterations") return StopReason::MaxIterations;
    if (name == "MaxTime") return StopReason::MaxTime;
    if (name == "Diverged") return StopReason::Diverged;
    if (name == "Unknown") return StopReason::Unknown;
    throw std::invalid_argument("Invalid stop reason: " + name);
}

#include "OptStatus.hpp"
#include "Utils.hpp"

void OptStatus::setOptVector(const arma::vec& vec) {
    if (vec.n_elem == 0 || !vec.is_finite()) {
        throw std::invalid_argument("optVector must be non-empty and finite.");
    }
    optVector = vec;
}

void OptStatus::setOptValue(double val) {
    if (!std::isfinite(val)) {
        throw std::invalid_argument("optValue must be finite.");
    }
    optValue = val;
}

void OptStatus::setOptGradNorm(double norm) {
    if (norm < 0.0 || !std::isfinite(norm)) {
        throw std::invalid_argument("optGradNorm must be non-negative and finite.");
    }
    optGradNorm = norm;
}

void OptStatus::setIsOptConverged(bool flag) {
    isOptConverged = flag;
}

void OptStatus::setOptStopReason(StopReason reason) {
    optStopReason = reason;
}

void OptStatus::setOptTime(double t) {
    if (t < 0.0 || !std::isfinite(t)) {
        throw std::invalid_argument("optTime must be non-negative and finite.");
    }
    optTime = t;
}

void OptStatus::setOptIterations(int iters) {
    if (iters < 0) {
        throw std::invalid_argument("optIterations must be non-negative.");
    }
    optIterations = iters;
}

void OptStatus::setFitnessHistory(const std::vector<double>& history) {
    Utils::validateHistoryVector(history, "fitnessHistory");
    if (!history.empty() && history.size() != static_cast<std::size_t>(optIterations)) {
        throw std::invalid_argument("fitnessHistory size must match optIterations.");
    }
    fitnessHistory = history;
}

void OptStatus::setGradNormHistory(const std::vector<double>& history) {
    Utils::validateHistoryVector(history, "gradNormHistory");
    if (!history.empty() && history.size() != static_cast<std::size_t>(optIterations)) {
        throw std::invalid_argument("gradNormHistory size must match optIterations.");
    }
    gradNormHistory = history;
}

void OptStatus::setTimeHistory(const std::vector<double>& history) {
    Utils::validateHistoryVector(history, "timeHistory");
    if (!history.empty() && history.size() != static_cast<std::size_t>(optIterations)) {
        throw std::invalid_argument("timeHistory size must match optIterations.");
    }
    timeHistory = history;
}

void OptStatus::setNumSolverCalls(int n) {
    if (n < 0) {
        throw std::invalid_argument("numSolverCalls must be non-negative.");
    }
    numSolverCalls = n;
}

void OptStatus::setNumAdjointCalls(int n) {
    if (n < 0) {
        throw std::invalid_argument("numAdjointCalls must be non-negative.");
    }
    numAdjointCalls = n;
}

void OptStatus::setSolverCallsPerIter(const std::vector<int>& v) {
    Utils::validateIntVector(v, "solverCallsPerIter");
    if (!v.empty() && v.size() != static_cast<std::size_t>(optIterations)) {
        throw std::invalid_argument("solverCallsPerIter size must match optIterations.");
    }
    solverCallsPerIter = v;
}

void OptStatus::setAdjointCallsPerIter(const std::vector<int>& v) {
    Utils::validateIntVector(v, "adjointCallsPerIter");
    if (!v.empty() && v.size() != static_cast<std::size_t>(optIterations)) {
        throw std::invalid_argument("adjointCallsPerIter size must match optIterations.");
    }
    adjointCallsPerIter = v;
}

void OptStatus::setFinalResidualNorm(double r) {
    if (r < 0.0 || !std::isfinite(r)) {
        throw std::invalid_argument("finalResidualNorm must be non-negative and finite.");
    }
    finalResidualNorm = r;
}

void OptStatus::setFinalAdjointResidual(double r) {
    if (r < 0.0 || !std::isfinite(r)) {
        throw std::invalid_argument("finalAdjointResidual must be non-negative and finite.");
    }
    finalAdjointResidual = r;
}

void OptStatus::setAlgorithmType(AlgorithmType type) {
    algorithmType = type;
}

void OptStatus::setIsHistoryEnabled(bool enabled) {
    isHistoryEnabled = enabled;
}


const arma::vec& OptStatus::getOptVector() const {
    return optVector;
}

double OptStatus::getOptValue() const {
    return optValue;
}

double OptStatus::getOptGradNorm() const {
    return optGradNorm;
}

bool OptStatus::getIsOptConverged() const {
    return isOptConverged;
}

OptStatus::StopReason OptStatus::getOptStopReason() const {
    return optStopReason;
}

double OptStatus::getOptTime() const {
    return optTime;
}

int OptStatus::getOptIterations() const {
    return optIterations;
}

const std::vector<double>& OptStatus::getFitnessHistory() const {
    return fitnessHistory;
}

const std::vector<double>& OptStatus::getGradNormHistory() const {
    return gradNormHistory;
}

const std::vector<double>& OptStatus::getTimeHistory() const {
    return timeHistory;
}

int OptStatus::getNumSolverCalls() const {
    return numSolverCalls;
}

int OptStatus::getNumAdjointCalls() const {
    return numAdjointCalls;
}

const std::vector<int>& OptStatus::getSolverCallsPerIter() const {
    return solverCallsPerIter;
}

const std::vector<int>& OptStatus::getAdjointCallsPerIter() const {
    return adjointCallsPerIter;
}

double OptStatus::getFinalResidualNorm() const {
    return finalResidualNorm;
}

double OptStatus::getFinalAdjointResidual() const {
    return finalAdjointResidual;
}

OptStatus::AlgorithmType OptStatus::getAlgorithmType() const {
    return algorithmType;
}

bool OptStatus::getIsHistoryEnabled() const {
    return isHistoryEnabled;
}