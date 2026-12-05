#include "vision/boardReader.hpp"

#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"
#include "vision/core/stoneClassifier.hpp"
#include "vision/core/stoneFinder.hpp"

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace tengen::vision {

namespace {

//! One intersection's stone. Changes once another one, or none, is seen STABLE_FRAMES frames in a row, like Debounce in tools/stoneClassifier/live_preview.py.
struct Debounced {
	Board::Stone shown{Board::Stone::Empty};
	Board::Stone seen{Board::Stone::Empty}; //!< In the last frame.
	unsigned streak{0};                     //!< Frames in a row that showed seen, up to STABLE_FRAMES.

	void see(const Board::Stone stone) {
		streak = stone == seen ? std::min(streak + 1, BoardReader::STABLE_FRAMES) : 1;
		seen   = stone;
		if (streak == BoardReader::STABLE_FRAMES) {
			shown = stone;
		}
	}
};

} // namespace

struct BoardReader::State {
	core::StoneClassifier classifier;
	BoardCorners corners{};                      //!< Of the last read.
	std::optional<core::BoardGeometry> geometry; //!< Found within the corners, turned like the board. None while looking for it.
	std::vector<Debounced> stones;               //!< One per intersection of the geometry, in its order.
};

static constexpr double MIN_AREA_SHARE = 0.01; //!< Of the frame. Less is a misclick, or a board with too few pixels to read.

//! True if the corners span a board: none picked twice, no three on a line, not all on almost one spot. Takes them in any order.
static bool spanBoard(const std::array<cv::Point2f, 4>& corners, const cv::Size frame) {
	std::vector<cv::Point2f> hull;
	cv::convexHull(corners, hull);
	return hull.size() == corners.size() && cv::contourArea(hull) >= MIN_AREA_SHARE * frame.area();
}

//! Turns the warped board so the corner first ends up at the top left. H_0 and the contour corners turn along.
static core::WarpResult turnToFirst(const core::WarpResult& warped, const cv::Point2f first) {
	const auto corner = std::ranges::find(warped.contourCorners, first) - warped.contourCorners.begin(); // TL, TR, BR, BL.
	if (corner == 0) {
		return warped;
	}

	// Where each turn moves a pixel (x, y). right and bottom: the last column and row.
	const double right  = warped.imageB0.cols - 1;
	const double bottom = warped.imageB0.rows - 1;
	static constexpr std::array TURNS{cv::ROTATE_90_COUNTERCLOCKWISE, cv::ROTATE_180, cv::ROTATE_90_CLOCKWISE};
	const std::array moves{
	        cv::Matx33d(0.0, 1.0, 0.0, -1.0, 0.0, right, 0.0, 0.0, 1.0),     // To (y, right - x).
	        cv::Matx33d(-1.0, 0.0, right, 0.0, -1.0, bottom, 0.0, 0.0, 1.0), // To (right - x, bottom - y).
	        cv::Matx33d(0.0, -1.0, bottom, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),    // To (bottom - y, x).
	};
	const auto turn = static_cast<std::size_t>(corner - 1);

	core::WarpResult turned{.imageB0 = {}, .H0 = cv::Mat(moves[turn]) * warped.H0, .contourCorners = warped.contourCorners};
	cv::rotate(warped.imageB0, turned.imageB0, TURNS[turn]);
	std::ranges::rotate(turned.contourCorners, turned.contourCorners.begin() + corner);
	return turned;
}

//! The board within the corners as core::warpToCorners warps it, but turned so the first corner is at the top left.
//! H_0 maps the frame onto the turned board. None if the corners span no board.
static std::optional<core::WarpResult> warpToPicked(const cv::Mat& frame, const BoardCorners& corners) {
	std::array<cv::Point2f, 4> quad{};
	std::ranges::transform(corners, quad.begin(), [](const Point corner) { return cv::Point2f(corner.x, corner.y); });

	if (!spanBoard(quad, frame.size())) {
		return std::nullopt;
	}

	// core::warpToCorners orders the corners by where they lie in the frame: the warped board is upright as the camera sees it.
	// The game needs it upright as the player picked it, the first corner at the top left. So turn it once more.
	return turnToFirst(core::warpToCorners(frame, quad), quad.front());
}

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

static Board::Stone toStone(const core::StoneState state) {
	switch (state) {
	case core::StoneState::Black:
		return Board::Stone::Black;
	case core::StoneState::White:
		return Board::Stone::White;
	case core::StoneState::Empty:
		return Board::Stone::Empty;
	}
	return Board::Stone::Empty;
}

//! The grid as the game counts, row after row. Core keeps intersections and stones column after column.
static Grid toGrid(const core::BoardGeometry& geometry, const std::vector<Debounced>& stones) {
	const unsigned size = geometry.boardSize;
	Grid grid{.size = size, .intersections = std::vector<Point>(std::size_t{size} * size), .stones = Board(size)};
	for (unsigned x = 0; x < size; ++x) {
		for (unsigned y = 0; y < size; ++y) {
			const std::size_t i                           = std::size_t{x} * size + y;
			grid.intersections[std::size_t{y} * size + x] = {.x = geometry.intersections[i].x, .y = geometry.intersections[i].y};
			if (stones[i].shown != Board::Stone::Empty) {
				grid.stones.place({.x = x, .y = y}, stones[i].shown);
			}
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
		const std::optional<core::WarpResult> warped = warpToPicked(bgr, corners);
		if (!warped) {
			return {};
		}
		core::BoardGeometry geometry = core::analyseGeometry(*warped);
		if (!core::isValidGeometry(geometry)) {
			return {.board = toImage(warped->imageB0), .grid = std::nullopt};
		}
		m_state->stones.assign(geometry.intersections.size(), {}); // None seen yet.
		m_state->geometry = std::move(geometry);
	}

	const core::RectifiedBoard board = core::transformImage(bgr, *m_state->geometry);
	const core::StoneResult found    = core::analyseBoard(board, m_state->classifier);
	assert(found.success); // The geometry is valid, the frame not empty.
	for (std::size_t i = 0; i < found.stones.size(); ++i) {
		m_state->stones[i].see(toStone(found.stones[i]));
	}
	return {.board = toImage(board.imageB), .grid = toGrid(board.geometry, m_state->stones)};
}

} // namespace tengen::vision
