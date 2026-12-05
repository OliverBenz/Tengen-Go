#include "vision/boardReader.hpp"

#include "boardWarpInternal.hpp"
#include "vision/core/gridFinder.hpp"

#include <opencv2/imgproc.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace tengen::vision {

struct BoardReader::State {
	BoardCorners corners{};                      //!< Of the last read.
	std::optional<core::BoardGeometry> geometry; //!< Found within the corners, turned like the board. None while looking for it.
};

//! The frame as core reads it: BGR, like OpenCV.
static cv::Mat toBgr(const Image& frame) {
	assert(!frame.rgb.empty());                                                                                     // Frames are never empty.
	assert(frame.rgb.size() == static_cast<std::size_t>(frame.width) * static_cast<std::size_t>(frame.height) * 3); // Else the Mat below reads past it.
	const cv::Mat rgb(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.rgb.data()));             // Only read.
	cv::Mat bgr;
	cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
	return bgr;
}

static Image toImage(const cv::Mat& bgr) {
	cv::Mat rgb;
	cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
	return {.width = rgb.cols, .height = rgb.rows, .rgb = std::vector<std::uint8_t>(rgb.data, rgb.data + rgb.total() * rgb.elemSize())};
}

//! The grid as the game counts, row after row. Core keeps the intersections column after column.
static Grid toGrid(const core::BoardGeometry& geometry) {
	const unsigned size = geometry.boardSize;
	Grid grid{.size = size, .intersections = std::vector<Point>(std::size_t{size} * size)};
	for (unsigned x = 0; x < size; ++x) {
		for (unsigned y = 0; y < size; ++y) {
			const std::size_t i                           = std::size_t{x} * size + y;
			grid.intersections[std::size_t{y} * size + x] = {.x = geometry.intersections[i].x, .y = geometry.intersections[i].y};
		}
	}
	return grid;
}

BoardReader::BoardReader()
    : m_state(std::make_unique<State>()) {
}

BoardReader::~BoardReader() = default;

Reading BoardReader::read(const Image& frame, const BoardCorners& corners) {
	// Picked again.
	if (corners != m_state->corners) {
		m_state->corners = corners;
		m_state->geometry.reset();
	}
	const cv::Mat bgr = toBgr(frame);

	// Same corners, same board: a grid once found holds for the frames after.
	if (!m_state->geometry) {
		const std::optional<core::WarpResult> warped = internal::warpToPicked(bgr, corners);
		if (!warped) {
			return {};
		}
		core::BoardGeometry geometry = core::analyseGeometry(*warped);
		if (!core::isValidGeometry(geometry)) {
			return {.board = toImage(warped->imageB0), .grid = std::nullopt};
		}
		m_state->geometry = std::move(geometry);
	}

	const core::RectifiedBoard board = core::transformImage(bgr, *m_state->geometry);
	return {.board = toImage(board.imageB), .grid = toGrid(board.geometry)};
}

} // namespace tengen::vision
