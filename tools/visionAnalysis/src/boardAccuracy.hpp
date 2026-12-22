#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

namespace tengen::vision::analysis {

//! BoardFinder outcomes for one disturbance of the photos, over all labelled images.
struct BoardAccuracy {
	std::string_view disturbance;       //!< What was done to each photo before BoardFinder ran.
	std::size_t correct{};              //!< Quad on the labelled grid corners (cornerOffset() below ON_GRID_LINE).
	std::size_t wrong{};                //!< Quad elsewhere.
	std::size_t none{};                 //!< No quad.
	std::vector<double> milliseconds{}; //!< BoardFinder runtime of each run.
};

//! Run BoardFinder on every labelled image as photographed and under what a camera does to a photo: other orientations and
//! resolutions, poor exposure and contrast, blur, noise, compression, a board filling the frame.
std::vector<BoardAccuracy> measureBoardAccuracy(const std::vector<std::filesystem::path>& labelledImages);

} // namespace tengen::vision::analysis
