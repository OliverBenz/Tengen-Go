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

//! Turns the warped board so the corner first ends up at the top left.
static cv::Mat turnToFirst(const core::WarpResult& warped, const cv::Point2f first) {
	const auto corner = std::ranges::find(warped.contourCorners, first) - warped.contourCorners.begin(); // TL, TR, BR, BL.
	if (corner == 0) {
		return warped.imageB0;
	}

	static constexpr std::array TURNS{cv::ROTATE_90_COUNTERCLOCKWISE, cv::ROTATE_180, cv::ROTATE_90_CLOCKWISE};
	cv::Mat turned;
	cv::rotate(warped.imageB0, turned, TURNS[static_cast<std::size_t>(corner - 1)]);
	return turned;
}

Image warpPickedBoard(const Image& frame, const BoardCorners& corners) {
	assert(frame.rgb.size() == static_cast<std::size_t>(frame.width) * static_cast<std::size_t>(frame.height) * 3); // Else the Mat below reads past it.
	if (frame.rgb.empty()) {
		return {};
	}
	const cv::Mat rgb(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.rgb.data())); // Only read.
	std::array<cv::Point2f, 4> quad{};
	std::ranges::transform(corners, quad.begin(), [](const Point corner) { return cv::Point2f(corner.x, corner.y); });

	if (!spanBoard(quad, rgb.size())) {
		return {};
	}

	// core::warpToCorners orders the corners by where they lie in the frame: the warped board is upright as the camera sees it.
	// The game needs it upright as the player picked it, the first corner at the top left. So turn it once more.
	const core::WarpResult warped = core::warpToCorners(rgb, quad); // Keeps the channel order: RGB in, RGB out.
	const cv::Mat board           = turnToFirst(warped, quad.front());
	return {.width = board.cols, .height = board.rows, .rgb = std::vector<std::uint8_t>(board.data, board.data + board.total() * board.elemSize())};
}

} // namespace tengen::vision
