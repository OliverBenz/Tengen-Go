#include "vision/boardWarp.hpp"

#include "vision/core/boardFinder.hpp"

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

namespace tengen::vision {

static constexpr double MIN_AREA_SHARE = 0.01; //!< Of the frame. Less is a misclick, or a board with too few pixels to read.

//! True if the corners span a board: none picked twice, no three on a line, not all on almost one spot. Takes them in any order.
static bool spanBoard(const std::array<cv::Point2f, 4>& corners, const cv::Size frame) {
	std::vector<cv::Point2f> hull;
	cv::convexHull(corners, hull);
	return hull.size() == corners.size() && cv::contourArea(hull) >= MIN_AREA_SHARE * frame.area();
}

Image warpPickedBoard(const Image& frame, const BoardCorners& corners) {
	assert(frame.data.size() == static_cast<std::size_t>(frame.width) * static_cast<std::size_t>(frame.height) * 3); // Else the Mat below reads past it.
	if (frame.data.empty()) {
		return {};
	}
	const cv::Mat bgrImage(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.data.data())); // Only read.
	std::array<cv::Point2f, 4> quad{};
	std::ranges::transform(corners, quad.begin(), [](const Point corner) { return cv::Point2f(corner.x, corner.y); });

	if (!spanBoard(quad, bgrImage.size())) {
		return {};
	}

	const cv::Mat board = core::warpToCorners(bgrImage, quad).imageB0;
	return {.width = board.cols, .height = board.rows, .data = std::vector<std::uint8_t>(board.data, board.data + board.total() * board.elemSize())};
}

std::optional<BoardCorners> suggestCorners(const Image& frame) {
	assert(frame.data.size() == static_cast<std::size_t>(frame.width) * static_cast<std::size_t>(frame.height) * 3); // Else the Mat below reads past it.
	if (frame.data.empty()) {
		return std::nullopt;
	}
	const cv::Mat bgrImage(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.data.data())); // Only read.

	const auto found = core::findBoardCorners(bgrImage);
	if (!found) {
		return std::nullopt;
	}
	BoardCorners corners{};
	std::ranges::transform(*found, corners.begin(), [](const cv::Point2f corner) { return Point{.x = corner.x, .y = corner.y}; });
	std::ranges::rotate(corners, corners.begin() + 2); // Found from the top left around the board, so the opposite one is two further.
	return corners;
}

} // namespace tengen::vision
