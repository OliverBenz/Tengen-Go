#include "gridAccuracy.hpp"

#include "measure.hpp"
#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"

#include <functional>
#include <opencv2/opencv.hpp>
#include <random>

namespace tengen::vision::analysis {
namespace {

constexpr std::size_t TURNS = 4u; //!< Every quarter turn of B_0, since the first picked corner decides its orientation.

//! \p corners scaled about their centre by \p factor.
Corners scaled(Corners corners, const float factor) {
	const cv::Point2f centre = 0.25f * (corners[0] + corners[1] + corners[2] + corners[3]);
	for (auto& corner: corners) {
		corner = centre + factor * (corner - centre);
	}
	return corners;
}

//! \p corners each moved by a random offset of about \p fraction of its distance to the centre.
Corners jittered(Corners corners, const float fraction, std::mt19937& random) {
	const cv::Point2f centre = 0.25f * (corners[0] + corners[1] + corners[2] + corners[3]);
	std::normal_distribution<float> offset(0.f, fraction);
	for (auto& corner: corners) {
		const auto radius = static_cast<float>(cv::norm(corner - centre));
		corner += radius * cv::Point2f{offset(random), offset(random)};
	}
	return corners;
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
		++accuracy.failed;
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
	        {"board corners", [](const cv::Mat&, const GroundTruth& truth) { return truth.board; }},
	        {"grid corners", [](const cv::Mat&, const GroundTruth& truth) { return truth.grid; }},
	        {"grid x0.97", [](const cv::Mat&, const GroundTruth& truth) { return scaled(truth.grid, 0.97f); }},
	        {"board x1.10", [](const cv::Mat&, const GroundTruth& truth) { return scaled(truth.board, 1.10f); }},
	        {"board jitter 3%", [&random](const cv::Mat&, const GroundTruth& truth) { return jittered(truth.board, 0.03f, random); }},
	        {"board jitter 6%", [&random](const cv::Mat&, const GroundTruth& truth) { return jittered(truth.board, 0.06f, random); }},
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
				accuracies[s].failed += TURNS;
				continue;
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
