#include "vision/boardReader.hpp"

#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"
#include "vision/core/stoneFinder.hpp"

#include <algorithm>
#include <array>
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

BoardReader::BoardReader()
    : m_classifier(std::make_unique<core::StoneClassifier>()) {
}

BoardReader::~BoardReader() = default;

BoardReading BoardReader::read(const Image& frame, const BoardCorners& corners) {
	BoardReading reading{.board = warpPickedBoard(frame, corners)};
	if (reading.board.data.empty()) {
		return reading;
	}

	const cv::Mat bgrImage(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.data.data())); // Only read.
	core::Corners quad{};
	std::ranges::transform(corners, quad.begin(), [](const Point corner) { return cv::Point2f(corner.x, corner.y); });

	const core::WarpResult warped        = core::warpToCorners(bgrImage, quad);
	const core::BoardGeometry geometry   = core::analyseGeometry(warped);
	const core::RectifiedBoard rectified = core::transformImage(bgrImage, geometry);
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

	const cv::Mat& board = rectified.imageB;
	reading.board        = {.width = board.cols, .height = board.rows, .data = std::vector<std::uint8_t>(board.data, board.data + board.total() * board.elemSize())};
	return reading;
}

} // namespace tengen::vision
