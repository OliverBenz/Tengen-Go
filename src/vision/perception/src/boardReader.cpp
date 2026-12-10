#include "vision/boardReader.hpp"

#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"
#include "vision/core/stoneFinder.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace tengen::vision {

static Stone toStone(const core::StoneState state) {
	switch (state) {
	case core::StoneState::Black:
		return Stone::Black;
	case core::StoneState::White:
		return Stone::White;
	case core::StoneState::Empty:
		break;
	}
	return Stone::Empty;
}

//! Turns the image counterclockwise by the given number of quarter turns. The points on it turn along.
static cv::Mat turn(const cv::Mat& image, std::vector<Point>& points, const std::ptrdiff_t quarters) {
	static constexpr std::array TURNS{cv::ROTATE_90_COUNTERCLOCKWISE, cv::ROTATE_180, cv::ROTATE_90_CLOCKWISE};
	if (quarters == 0) {
		return image;
	}
	const float right  = static_cast<float>(image.cols - 1);
	const float bottom = static_cast<float>(image.rows - 1);
	for (Point& p: points) {
		switch (quarters) {
		case 1:
			p = {.x = p.y, .y = right - p.x};
			break;
		case 2:
			p = {.x = right - p.x, .y = bottom - p.y};
			break;
		default:
			p = {.x = bottom - p.y, .y = p.x};
			break;
		}
	}
	cv::Mat turned;
	cv::rotate(image, turned, TURNS[static_cast<std::size_t>(quarters - 1)]);
	return turned;
}

BoardReader::BoardReader()
    : m_classifier(std::make_unique<core::StoneClassifier>()) {
}

BoardReader::~BoardReader() = default;

BoardReading BoardReader::read(const Image& frame, const BoardCorners& corners) {
	BoardReading reading{.board = warpPickedBoard(frame, corners)};
	if (reading.board.rgb.empty()) {
		return reading;
	}

	// Core reads BGR.
	const cv::Mat rgb(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.rgb.data())); // Only read.
	cv::Mat bgr;
	cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
	core::Corners quad{};
	std::ranges::transform(corners, quad.begin(), [](const Point corner) { return cv::Point2f(corner.x, corner.y); });

	const core::WarpResult warped        = core::warpToCorners(bgr, quad);
	const core::BoardGeometry geometry   = core::analyseGeometry(warped);
	const core::RectifiedBoard rectified = core::transformImage(bgr, geometry);
	if (!core::isValidRectifiedBoard(rectified)) {
		return reading;
	}
	const core::StoneResult result = core::analyseBoard(rectified, *m_classifier);
	if (!result.success) {
		return reading;
	}

	reading.size = geometry.boardSize;
	std::ranges::transform(geometry.intersections, std::back_inserter(reading.intersections), [](const cv::Point2f p) { return Point{.x = p.x, .y = p.y}; });
	std::ranges::transform(result.stones, std::back_inserter(reading.stones), toStone);

	// Core keeps the camera's top left, see warpPickedBoard.
	cv::Mat rgbBoard;
	cv::cvtColor(rectified.imageB, rgbBoard, cv::COLOR_BGR2RGB);
	const auto firstCorner = std::ranges::find(warped.contourCorners, quad.front()) - warped.contourCorners.begin(); // TL, TR, BR, BL.
	const cv::Mat board    = turn(rgbBoard, reading.intersections, firstCorner);
	reading.board          = {.width = board.cols, .height = board.rows, .rgb = std::vector<std::uint8_t>(board.data, board.data + board.total() * board.elemSize())};
	return reading;
}

} // namespace tengen::vision
