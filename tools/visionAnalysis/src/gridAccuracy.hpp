#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

namespace tengen::vision::analysis {

//! GridFinder outcomes for one kind of input quad, over all images and all 4 turns of B_0.
struct GridAccuracy {
	std::string_view input;  //!< Where GridFinder's input quad comes from.
	std::size_t correct{};   //!< Right board size, every outer grid corner on its labelled grid line.
	std::size_t shifted{};   //!< Right board size, but off the labelled grid lines.
	std::size_t wrongSize{}; //!< Wrong board size.
	std::size_t refused{};   //!< No quad or no grid found. Right for corners on other lines.
};

//! Run GridFinder on every labelled image from BoardFinder's quad and from exact and moved labelled corners, each in all
//! 4 turns of B_0. The labelled corners isolate GridFinder from BoardFinder, the moved ones show how well it copes with
//! sloppy corners and whether it refuses wrong ones.
std::vector<GridAccuracy> measureGridAccuracy(const std::vector<std::filesystem::path>& labelledImages);

} // namespace tengen::vision::analysis
