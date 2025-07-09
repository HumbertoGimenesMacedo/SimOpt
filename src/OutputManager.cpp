#include "OutputManager.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <fstream>

OutputManager::OutputManager(std::filesystem::path baseFolder)
    : baseFolder_(std::move(baseFolder))
{
    createOutputFolders();
}

void OutputManager::registerObject(OutputRole role, std::shared_ptr<Serializable> object) {
    registry_[role].emplace_back(std::move(object));
}

void OutputManager::saveAll() const {
    for (const auto& [role, objects] : registry_) {
        std::filesystem::path roleFolder = timestampedFolder_ / getFolderName(role);
        for (const auto& obj : objects) {
            obj->toAll(roleFolder, roleFolder);  // Use same folder for CSV and metadata
        }
    }
}

void OutputManager::runPostProcessing() const {
    // Optional: implement script trigger here if needed, e.g.:
    // std::system((timestampedFolder_ / "plot_from_info.py").string().c_str());
}

const std::filesystem::path& OutputManager::getTimestampedFolder() const {
    return timestampedFolder_;
}

void OutputManager::createOutputFolders() {
    std::string timestamp = generateTimestamp();
    timestampedFolder_ = baseFolder_ / timestamp;
    std::filesystem::create_directories(timestampedFolder_ / "input");
    std::filesystem::create_directories(timestampedFolder_ / "output");
}

std::string OutputManager::generateTimestamp() {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);
    std::tm tm = *std::localtime(&time);

    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string OutputManager::getFolderName(OutputRole role) {
    switch (role) {
        case OutputRole::Input: return "input";
        case OutputRole::Output: return "output";
        default: return "unknown";
    }
}