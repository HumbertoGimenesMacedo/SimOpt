#ifndef SERIALIZABLE_HPP
#define SERIALIZABLE_HPP

#include <filesystem>

/**
 * @brief Abstract interface for classes that support serialization to/from disk.
 *
 * Provides standard methods to export internal state to CSV, JSON, or TXT,
 * and to load from a JSON file.
 */
class Serializable {
public:
    virtual ~Serializable() = default;

    /**
     * @brief Export summary-level data to a CSV file.
     *
     * @param path Destination path for the CSV file.
     */
    virtual void toCsv(const std::filesystem::path& path) const = 0;

    /**
     * @brief Export the full internal state to a JSON file.
     *
     * @param path Destination path for the JSON file.
     */
    virtual void toJson(const std::filesystem::path& path) const = 0;

    /**
     * @brief Import internal state from a JSON file.
     *
     * @param path Source path for the JSON file.
     */
    virtual void fromJson(const std::filesystem::path& path) = 0;

    /**
     * @brief Export a human-readable summary to a TXT file.
     *
     * @param path Destination path for the TXT file.
     */
    virtual void toTxt(const std::filesystem::path& path) const = 0;

    /**
     * @brief Export all supported formats to appropriate folders.
     *
     * @param csvFolder Folder where CSV files will be saved.
     * @param metadataFolder Folder for TXT and JSON files.
     */
    virtual void toAll(const std::filesystem::path& csvFolder,
                       const std::filesystem::path& metadataFolder) const = 0;
};

#endif  // SERIALIZABLE_HPP