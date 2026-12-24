#include "gridAccuracy.hpp"

#include "measure.hpp"
#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <opencv2/opencv.hpp>
#include <random>

namespace tengen::vision::analysis {
namespace {

constexpr std::size_t TURNS = 4u; //!< Every quarter turn of B_0, since the first picked corner decides its orientation.

//! The labelled grid corners, each moved by what \p move returns for its lattice coordinates, in grid lines.
Corners movedCorners(const GroundTruth& truth, const std::function<cv::Point2f(cv::Point2f)>& move) {
	Corners grid             = truth.grid; // Labelled in any order, so sort them around the board first.
	const cv::Point2f centre = 0.25f * (grid[0] + grid[1] + grid[2] + grid[3]);
	std::ranges::sort(grid, {}, [centre](const cv::Point2f corner) { return std::atan2(corner.y - centre.y, corner.x - centre.x); });

	const float last      = static_cast<float>(truth.boardSize - 1u);
	const Corners lattice = {{{0.f, 0.f}, {last, 0.f}, {last, last}, {0.f, last}}};
	std::vector<cv::Point2f> moved;
	moved.reserve(lattice.size());
	for (const auto& corner: lattice) {
		moved.push_back(corner + move(corner));
	}
	std::vector<cv::Point2f> corners;
	cv::perspectiveTransform(moved, corners, cv::getPerspectiveTransform(lattice.data(), grid.data()));
	return {corners[0], corners[1], corners[2], corners[3]};
}

//! The labelled grid corners, each moved by up to \p lines grid lines along both axes.
Corners jittered(const GroundTruth& truth, const float lines, std::mt19937& random) {
	std::uniform_real_distribution<float> offset(-lines, lines);
	return movedCorners(truth, [&](cv::Point2f) { return cv::Point2f{offset(random), offset(random)}; });
}

//! The labelled grid corners, all moved \p lines grid lines towards the centre. Negative moves outwards.
Corners inset(const GroundTruth& truth, const float lines) {
	return movedCorners(truth, [lines](const cv::Point2f corner) { return cv::Point2f{corner.x == 0.f ? lines : -lines, corner.y == 0.f ? lines : -lines}; });
}

//! \p warp with B_0 turned 90° clockwise, the way BoardReader turns it into the game orientation.
core::WarpResult turnedClockwise(const core::WarpResult& warp) {
	const double last = warp.imageB0.rows - 1;
	const cv::Matx33d turn(0, -1, last, 1, 0, 0, 0, 0, 1); // (x, y) -> (last - y, x)

	core::WarpResult result{.imageB0 = {}, .H0 = cv::Mat(turn) * warp.H0, .contourCorners = warp.contourCorners};
	cv::rotate(warp.imageB0, result.imageB0, cv::ROTATE_90_CLOCKWISE);
	return result;
}

void countOutcome(GridAccuracy& accuracy, const core::WarpResult& warp, const GroundTruth& truth) {
	const core::BoardGeometry geometry = core::analyseGeometry(warp);
	if (!core::isValidGeometry(geometry)) {
		++accuracy.refused;
	} else if (geometry.boardSize != truth.boardSize) {
		++accuracy.wrongSize;
	} else if (gridOffset(geometry, truth) < ON_GRID_LINE) {
		++accuracy.correct;
	} else {
		++accuracy.shifted;
	}
}

} // namespace

std::vector<GridAccuracy> measureGridAccuracy(const std::vector<std::filesystem::path>& labelledImages) {
	std::mt19937 random(1u); // NOLINT(bugprone-random-generator-seed): Fixed, so the same image selection always gets the same offsets.

	using QuadSource = std::function<std::optional<Corners>(const cv::Mat& image, const GroundTruth& truth)>;
	const std::vector<std::pair<std::string_view, QuadSource>> sources{
	        {"BoardFinder", [](const cv::Mat& image, const GroundTruth&) { return core::findBoardCorners(image); }},
	        {"grid corners", [](const cv::Mat&, const GroundTruth& truth) { return truth.grid; }},
	        {"off by 0.2 lines", [&random](const cv::Mat&, const GroundTruth& truth) { return jittered(truth, 0.2f, random); }},
	        {"off by 0.4 lines", [&random](const cv::Mat&, const GroundTruth& truth) { return jittered(truth, 0.4f, random); }},
	        {"off by 0.8 lines", [&random](const cv::Mat&, const GroundTruth& truth) { return jittered(truth, 0.8f, random); }},
	        {"1 line inside", [](const cv::Mat&, const GroundTruth& truth) { return inset(truth, 1.f); }},
	        {"1 line outside", [](const cv::Mat&, const GroundTruth& truth) { return inset(truth, -1.f); }},
	        {"1 line sideways", [](const cv::Mat&, const GroundTruth& truth) { return movedCorners(truth, [](cv::Point2f) { return cv::Point2f{1.f, 0.f}; }); }},
	};

	std::vector<GridAccuracy> accuracies;
	accuracies.reserve(sources.size());
	for (const auto& source: sources) {
		accuracies.push_back({.input = source.first});
	}

	for (const auto& imagePath: labelledImages) {
		const cv::Mat image                    = cv::imread(imagePath.string());
		const std::optional<GroundTruth> truth = loadGroundTruth(imagePath);
		if (image.empty() || !truth) {
			continue;
		}

		for (std::size_t s = 0u; s < sources.size(); ++s) {
			const std::optional<Corners> quad = sources[s].second(image, *truth);
			if (!quad) {
				continue; // BoardFinder's failure, see its own table.
			}

			core::WarpResult warp = core::warpToCorners(image, *quad);
			for (std::size_t turn = 0u; turn < TURNS; ++turn) {
				countOutcome(accuracies[s], warp, *truth);
				warp = turnedClockwise(warp);
			}
		}
	}
	return accuracies;
}

} // namespace tengen::vision::analysis
