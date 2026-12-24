#include "corpus.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <nlohmann/json.hpp>

namespace tengen::vision::analysis {
namespace {

bool isImage(const std::filesystem::path& path) {
	const auto extension = path.extension().string();
	return extension == ".png" || extension == ".jpeg" || extension == ".jpg";
}

//! Order "move_2" before "move_10" by comparing digit runs as numbers.
bool naturalLess(const std::string& lhs, const std::string& rhs) {
	std::size_t i = 0u;
	std::size_t j = 0u;
	while (i < lhs.size() && j < rhs.size()) {
		const bool bothDigits = std::isdigit(static_cast<unsigned char>(lhs[i])) && std::isdigit(static_cast<unsigned char>(rhs[j]));
		if (bothDigits) {
			std::size_t lhsEnd = i;
			std::size_t rhsEnd = j;
			while (lhsEnd < lhs.size() && std::isdigit(static_cast<unsigned char>(lhs[lhsEnd]))) {
				++lhsEnd;
			}
			while (rhsEnd < rhs.size() && std::isdigit(static_cast<unsigned char>(rhs[rhsEnd]))) {
				++rhsEnd;
			}

			const unsigned long lhsValue = std::stoul(lhs.substr(i, lhsEnd - i));
			const unsigned long rhsValue = std::stoul(rhs.substr(j, rhsEnd - j));
			if (lhsValue != rhsValue) {
				return lhsValue < rhsValue;
			}
			i = lhsEnd;
			j = rhsEnd;
		} else if (lhs[i] != rhs[j]) {
			return lhs[i] < rhs[j];
		} else {
			++i;
			++j;
		}
	}
	return (lhs.size() - i) < (rhs.size() - j);
}

Corners parseCorners(const nlohmann::json& array) {
	Corners corners{};
	for (std::size_t i = 0u; i < corners.size(); ++i) {
		corners[i] = {array.at(i).at(0).get<float>(), array.at(i).at(1).get<float>()};
	}
	return corners;
}

} // namespace

std::vector<ImageSet> discoverImageSets(const std::filesystem::path& root) {
	std::vector<ImageSet> sets;
	if (!std::filesystem::is_directory(root)) {
		return sets;
	}

	std::vector<std::filesystem::path> directories{root}; // Photos may lie right there.
	for (const auto& entry: std::filesystem::recursive_directory_iterator(root)) {
		if (entry.is_directory()) {
			directories.push_back(entry.path());
		}
	}

	for (const auto& directory: directories) {
		ImageSet set{};
		set.name = std::filesystem::relative(directory, root).generic_string();
		for (const auto& file: std::filesystem::directory_iterator(directory)) {
			if (file.is_regular_file() && isImage(file.path())) {
				set.images.push_back(file.path());
			}
		}
		if (set.images.empty()) {
			continue;
		}

		const auto unlabelled = [](const std::filesystem::path& image) { return !loadGroundTruth(image); };
		set.labelled          = !std::ranges::all_of(set.images, unlabelled);
		if (set.labelled) {
			std::erase_if(set.images, unlabelled);
		}
		std::ranges::sort(set.images, [](const std::filesystem::path& lhs, const std::filesystem::path& rhs) {
			return naturalLess(lhs.filename().string(), rhs.filename().string());
		});
		sets.push_back(std::move(set));
	}

	std::ranges::sort(sets, [](const ImageSet& lhs, const ImageSet& rhs) { return lhs.name < rhs.name; });
	return sets;
}

std::optional<GroundTruth> loadGroundTruth(const std::filesystem::path& imagePath) {
	std::filesystem::path jsonPath = imagePath;
	jsonPath.replace_extension(".json");

	std::ifstream stream(jsonPath);
	if (!stream) {
		return std::nullopt;
	}

	const nlohmann::json json = nlohmann::json::parse(stream, nullptr, false);
	if (json.is_discarded() || !json.contains("gridCorners")) {
		return std::nullopt;
	}

	return GroundTruth{json.value("boardSize", 0u), parseCorners(json.at("gridCorners"))};
}

} // namespace tengen::vision::analysis
