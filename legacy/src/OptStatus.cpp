#include "OptStatus.hpp"
#include "json.hpp"
#include "Utils.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>

void OptStatus::toCsv(const std::filesystem::path& filepath) const {
    std::ofstream file(filepath);
    if (!file)
        throw std::runtime_error("Failed to open file for writing: " + filepath.string());

    file << std::scientific << std::setprecision(10);

    // === [1] Metadata ===
    file << "# Algorithm: "              << algorithmTypeToString(getAlgorithmType())      << "\n";
    file << "# Stop Reason: "            << stopReasonToString(getOptStopReason())         << "\n";
    file << "# Converged: "              << (getIsOptConverged() ? "true" : "false")       << "\n";
    file << "# Final Value: "            << getOptValue()                                   << "\n";
    file << "# Final Gradient Norm: "    << getOptGradNorm()                                << "\n";
    file << "# Final Residual Norm: "    << getFinalResidualNorm()                          << "\n";
    file << "# Final Adjoint Residual: " << getFinalAdjointResidual()                       << "\n";
    file << "# Total Time (s): "         << getOptTime()                                    << "\n";
    file << "# Iterations: "             << getOptIterations()                              << "\n";
    file << "# Solver Calls: "           << getNumSolverCalls()                             << "\n";
    file << "# Adjoint Calls: "          << getNumAdjointCalls()                            << "\n";
    file << "# History Enabled: "        << (getIsHistoryEnabled() ? "true" : "false")      << "\n";
    file << "\n";

    // === [2] History ===
    if (getIsHistoryEnabled()) {
        file << "Iter,Fitness,GradNorm,Time,SolverCalls,AdjointCalls\n";

        const auto& fitness       = getFitnessHistory();
        const auto& gradNorms     = getGradNormHistory();
        const auto& times         = getTimeHistory();
        const auto& solverCalls   = getSolverCallsPerIter();
        const auto& adjointCalls  = getAdjointCallsPerIter();

        std::size_t N = fitness.size();
        for (std::size_t k = 0; k < N; ++k) {
            file << k << ","
                 << fitness.at(k) << ","
                 << gradNorms.at(k) << ","
                 << times.at(k) << ",";

            if (k < solverCalls.size())
                file << solverCalls.at(k);
            file << ",";

            if (k < adjointCalls.size())
                file << adjointCalls.at(k);

            file << "\n";
        }

        // === [3] Design Vectors ===
        const auto& designHistory = getDesignHistory();
        if (!designHistory.empty()) {
            file << "\n# Design Vectors (z^k)\n";
            for (std::size_t k = 0; k < designHistory.size(); ++k) {
                file << "z_" << k << ",";
                const arma::vec& zk = designHistory.at(k);
                for (std::size_t j = 0; j < zk.n_elem; ++j) {
                    file << zk(j);
                    if (j + 1 < zk.n_elem) file << ",";
                }
                file << "\n";
            }
        }
    }
}

void OptStatus::toJson(const std::filesystem::path& filepath) const {
    std::ofstream file(filepath);
    if (!file)
        throw std::runtime_error("Failed to open file for writing: " + filepath.string());

    nlohmann::json j;

    // === [1] Scalar Metadata ===
    j["optValue"]             = getOptValue();
    j["optGradNorm"]          = getOptGradNorm();
    j["isOptConverged"]       = getIsOptConverged();
    j["optStopReason"]        = stopReasonToString(getOptStopReason());
    j["optTime"]              = getOptTime();
    j["optIterations"]        = getOptIterations();
    j["numSolverCalls"]       = getNumSolverCalls();
    j["numAdjointCalls"]      = getNumAdjointCalls();
    j["finalResidualNorm"]    = getFinalResidualNorm();
    j["finalAdjointResidual"] = getFinalAdjointResidual();
    j["algorithmType"]        = algorithmTypeToString(getAlgorithmType());
    j["isHistoryEnabled"]     = getIsHistoryEnabled();

    // === [2] Optimal Design Vector ===
    j["optVector"] = std::vector<double>(getOptVector().begin(), getOptVector().end());

    // === [3] History (only if enabled) ===
    if (getIsHistoryEnabled()) {
        j["fitnessHistory"]      = getFitnessHistory();
        j["gradNormHistory"]     = getGradNormHistory();
        j["timeHistory"]         = getTimeHistory();
        j["solverCallsPerIter"]  = getSolverCallsPerIter();
        j["adjointCallsPerIter"] = getAdjointCallsPerIter();

        // Design history: store each z^(k) as a list of lists
        const auto& designHistory = getDesignHistory();
        j["designHistory"] = nlohmann::json::array();
        for (const auto& zk : designHistory) {
            j["designHistory"].push_back(std::vector<double>(zk.begin(), zk.end()));
        }
    }

    file << std::setw(4) << j << std::endl;
}

void OptStatus::toTxt(const std::filesystem::path& filepath) const {
    std::ofstream file(filepath);
    if (!file)
        throw std::runtime_error("Failed to open metadata file: " + filepath.string());

    file << "=====================================================\n";
    file << "             OPTIMIZATION STATUS SUMMARY\n";
    file << "=====================================================\n\n";

    file << std::left << std::setw(30) << "Algorithm"             << " : " << algorithmTypeToString(getAlgorithmType()) << "\n";
    file << std::left << std::setw(30) << "Stop Reason"           << " : " << stopReasonToString(getOptStopReason())    << "\n";
    file << std::left << std::setw(30) << "Converged"             << " : " << (getIsOptConverged() ? "Yes" : "No")       << "\n";

    file << std::scientific << std::setprecision(6);
    file << std::left << std::setw(30) << "Objective Value"       << " : " << getOptValue()            << "\n";
    file << std::left << std::setw(30) << "Gradient Norm"         << " : " << getOptGradNorm()         << "\n";
    file << std::left << std::setw(30) << "Final Residual Norm"   << " : " << getFinalResidualNorm()   << "\n";
    file << std::left << std::setw(30) << "Final Adjoint Residual"<< " : " << getFinalAdjointResidual()<< "\n";
    file << std::left << std::setw(30) << "Total Time (s)"        << " : " << getOptTime()             << "\n";

    file << std::fixed;
    file << std::left << std::setw(30) << "Iterations"            << " : " << getOptIterations()       << "\n";
    file << std::left << std::setw(30) << "Solver Calls"          << " : " << getNumSolverCalls()      << "\n";
    file << std::left << std::setw(30) << "Adjoint Calls"         << " : " << getNumAdjointCalls()     << "\n";
    file << std::left << std::setw(30) << "History Enabled"       << " : " << (getIsHistoryEnabled() ? "Yes" : "No") << "\n";

    file << "\n=====================================================\n";

    file.flush();
}

void OptStatus::fromJson(const std::filesystem::path& filepath) {
    std::ifstream file(filepath);
    if (!file)
        throw std::runtime_error("Failed to open file for reading: " + filepath.string());

    nlohmann::json j;
    file >> j;

    // === Final Results ===
    setOptVector(arma::vec(j.at("optVector").get<std::vector<double>>()));
    setOptValue(j.at("optValue").get<double>());
    setOptGradNorm(j.at("optGradNorm").get<double>());
    setIsOptConverged(j.at("isOptConverged").get<bool>());
    setOptStopReason(stringToStopReason(j.at("optStopReason").get<std::string>()));

    // === Performance Metrics ===
    setOptTime(j.at("optTime").get<double>());
    setOptIterations(j.at("optIterations").get<int>());

    // === Algorithm Type ===
    setAlgorithmType(stringToAlgorithmType(j.at("algorithmType").get<std::string>()));

    // === Residual and Solver Call Metrics ===
    setNumSolverCalls(j.at("numSolverCalls").get<int>());
    setNumAdjointCalls(j.at("numAdjointCalls").get<int>());
    setFinalResidualNorm(j.at("finalResidualNorm").get<double>());
    setFinalAdjointResidual(j.at("finalAdjointResidual").get<double>());

    // === History (optional) ===
    bool enableHistory = j.value("isHistoryEnabled", true);
    setIsHistoryEnabled(enableHistory);

    if (enableHistory) {
        setFitnessHistory(j.at("fitnessHistory").get<std::vector<double>>());
        setGradNormHistory(j.at("gradNormHistory").get<std::vector<double>>());
        setTimeHistory(j.at("timeHistory").get<std::vector<double>>());
        setSolverCallsPerIter(j.at("solverCallsPerIter").get<std::vector<int>>());
        setAdjointCallsPerIter(j.at("adjointCallsPerIter").get<std::vector<int>>());

        // === Design History ===
        if (j.contains("designHistory")) {
            std::vector<arma::vec> designHistory;
            for (const auto& zk : j.at("designHistory")) {
                designHistory.emplace_back(arma::vec(zk.get<std::vector<double>>()));
            }
            setDesignHistory(designHistory);
        }
    }
}

void OptStatus::toAll(const std::filesystem::path& csvFolder,
                      const std::filesystem::path& metadataFolder) const {
    // === Save CSV (includes history if enabled) ===
    toCsv(csvFolder / "status.csv");

    // === Save metadata: human-readable + full JSON ===
    toTxt(metadataFolder / "status.txt");
    toJson(metadataFolder / "status.json");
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
        case StopReason::Converged:        return "Converged";
        case StopReason::MaxIterations:    return "MaxIterations";
        case StopReason::MaxTime:          return "MaxTime";
        case StopReason::Diverged:         return "Diverged";
        case StopReason::PrimalFailure:     return "PrimalFailure";
        case StopReason::NumericalFailure: return "NumericalFailure";
        case StopReason::Unknown:          return "Unknown";
        default: throw std::invalid_argument("Unknown StopReason.");
    }
}

OptStatus::StopReason OptStatus::stringToStopReason(const std::string& name) {
    if (name == "Converged")         return StopReason::Converged;
    if (name == "MaxIterations")     return StopReason::MaxIterations;
    if (name == "MaxTime")           return StopReason::MaxTime;
    if (name == "Diverged")          return StopReason::Diverged;
    if (name == "PrimalFailure")    return StopReason::PrimalFailure;
    if (name == "NumericalFailure")  return StopReason::NumericalFailure;
    if (name == "Unknown")           return StopReason::Unknown;
    throw std::invalid_argument("Invalid stop reason: " + name);
}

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
    if (!history.empty() && history.size() != static_cast<std::size_t>(optIterations+1)) {
        throw std::invalid_argument("fitnessHistory size must match optIterations.");
    }
    fitnessHistory = history;
}

void OptStatus::setGradNormHistory(const std::vector<double>& history) {
    Utils::validateHistoryVector(history, "gradNormHistory");
    if (!history.empty() && history.size() != static_cast<std::size_t>(optIterations+1)) {
        throw std::invalid_argument("gradNormHistory size must match optIterations.");
    }
    gradNormHistory = history;
}

void OptStatus::setTimeHistory(const std::vector<double>& history) {
    Utils::validateHistoryVector(history, "timeHistory");
    if (!history.empty() && history.size() != static_cast<std::size_t>(optIterations+1)) {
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
    if (!v.empty() && v.size() != static_cast<std::size_t>(optIterations+1)) {
        throw std::invalid_argument("solverCallsPerIter size must match optIterations.");
    }
    solverCallsPerIter = v;
}

void OptStatus::setAdjointCallsPerIter(const std::vector<int>& v) {
    Utils::validateIntVector(v, "adjointCallsPerIter");
    if (!v.empty() && v.size() != static_cast<std::size_t>(optIterations+1)) {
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

void OptStatus::appendDesign(const arma::vec& z) {
    designHistory_.push_back(z);
}

const std::vector<arma::vec>& OptStatus::getDesignHistory() const {
    return designHistory_;
}

void OptStatus::clearDesignHistory() {
    designHistory_.clear();
}

void OptStatus::setDesignHistory(const std::vector<arma::vec>& history) {
    designHistory_ = history;
}