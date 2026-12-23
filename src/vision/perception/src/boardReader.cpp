#include "vision/boardReader.hpp"

#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"
#include "vision/core/stoneFinder.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>

namespace tengen::vision {

static constexpr int COMPARE_SIDE = 160; //!< Side of the small grey copies of the board. Small also smooths camera noise.

static Board::Stone toStone(const core::StoneState state) {
	switch (state) {
	case core::StoneState::Black:
		return Board::Stone::Black;
	case core::StoneState::White:
		return Board::Stone::White;
	case core::StoneState::Empty:
		break;
	}
	return Board::Stone::Empty;
}

static Image toImage(const cv::Mat& image) {
	return {.width = image.cols, .height = image.rows, .data = std::vector<std::uint8_t>(image.data, image.data + image.total() * image.elemSize())};
}

static std::vector<Point> toPoints(const std::vector<cv::Point2f>& points) {
	std::vector<Point> result;
	std::ranges::transform(points, std::back_inserter(result), [](const cv::Point2f p) { return Point{.x = p.x, .y = p.y}; });
	return result;
}

//! Whether enough pixels of the small grey view changed against the earlier one: more than camera noise and a few stones.
static bool differs(const cv::Mat& view, std::vector<std::uint8_t>& earlier) {
	static constexpr int PIXEL_CHANGE     = 30;   //!< Grey levels a pixel changes by to count. Above camera noise.
	static constexpr double CHANGED_SHARE = 0.03; //!< Share of changed pixels. Above a few stones and small shadow shifts, below a hand.

	cv::Mat change;
	cv::absdiff(view, cv::Mat(COMPARE_SIDE, COMPARE_SIDE, CV_8UC1, earlier.data()), change);
	return cv::countNonZero(change > PIXEL_CHANGE) > CHANGED_SHARE * static_cast<double>(change.total());
}

//! Changes only once the same stone, or none, is seen a few frames in a row.
struct BoardReader::DebouncedStone {
	Board::Stone shown{Board::Stone::Empty};
	Board::Stone seen{Board::Stone::Empty}; //!< In the last frame.
	unsigned streak{0};                     //!< Frames in a row that showed seen.

	void see(const Board::Stone stone) {
		static constexpr unsigned STABLE_FRAMES = 5; //!< Half a second. Outlasts flicker and short glare.

		streak = stone == seen ? streak + 1 : 1;
		seen   = stone;
		if (streak >= STABLE_FRAMES) {
			shown = seen;
		}
	}
};

BoardReader::BoardReader()
    : m_classifier(std::make_unique<core::StoneClassifier>()) {
}

BoardReader::~BoardReader() = default;

BoardReading BoardReader::read(const Image& frame, const BoardCorners& corners) {
	assert(frame.data.size() == static_cast<std::size_t>(frame.width) * static_cast<std::size_t>(frame.height) * 3); // Else the Mats below read past it.
	if (frame.data.empty()) {
		return {};
	}
	if (corners != m_corners) {
		forget(); // New corners, new board.
		m_corners = corners;
	}
	if (!m_grid) {
		Image warped = warpPickedBoard(frame, corners);
		if (warped.data.empty() || !findGrid(frame)) {
			return {.image = std::move(warped)}; // No board within the corners, or no grid found on it yet.
		}
	}

	const cv::Mat bgrImage(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.data.data()));
	const core::RectifiedBoard board = core::transformImage(bgrImage, *m_grid);
	if (somethingOverBoard(board)) {
		for (DebouncedStone& stone: m_stones) {
			stone.streak = 0; // What shows once it is gone has to be seen anew.
		}
		return {.image = toImage(board.imageB), .covered = true};
	}

	seeStones(board);
	return {.image = toImage(board.imageB), .intersections = toPoints(m_grid->intersections), .board = shownStones()};
}

void BoardReader::forget() {
	m_corners = {};
	m_grid.reset();
	m_stones.clear();
	m_clearBoard = std::vector<std::uint8_t>(); // Frees the pixels, clear() would keep them.
	m_view       = std::vector<std::uint8_t>();
}

bool BoardReader::findGrid(const Image& frame) {
	const cv::Mat bgrImage(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.data.data()));
	core::Corners quad{};
	std::ranges::transform(m_corners, quad.begin(), [](const Point corner) { return cv::Point2f(corner.x, corner.y); });

	const core::BoardGeometry grid = core::analyseGeometry(core::warpToCorners(bgrImage, quad));
	if (!core::isValidGeometry(grid)) {
		return false;
	}

	m_grid = std::make_unique<core::BoardGeometry>(grid);
	m_stones.assign(grid.intersections.size(), {});
	return true;
}

bool BoardReader::somethingOverBoard(const core::RectifiedBoard& board) {
	static constexpr unsigned NEW_BOARD_FRAMES = 20; //!< Two seconds. A changed board that stays this long is the new clear board, e.g. after captures or in other light. A hand is rarely held this still.

	cv::Mat view;
	cv::resize(board.imageB, view, {COMPARE_SIDE, COMPARE_SIDE}, 0, 0, cv::INTER_AREA);
	cv::cvtColor(view, view, cv::COLOR_BGR2GRAY);

	// How long the view stays the same.
	if (m_view.empty() || differs(view, m_view)) {
		m_view.assign(view.datastart, view.dataend);
		m_viewFrames = 0;
	} else {
		++m_viewFrames;
	}

	if (m_clearBoard.empty() || m_viewFrames >= NEW_BOARD_FRAMES) {
		m_clearBoard.assign(view.datastart, view.dataend); // Not m_view: single stones would add up against it.
	}

	return differs(view, m_clearBoard);
}

void BoardReader::seeStones(const core::RectifiedBoard& board) {
	static constexpr float MIN_STONE_CONFIDENCE = 0.8f; //!< Below, the reading is skipped, e.g. a soft shadow. Real stones in the test photos are above 0.81.

	const core::StoneResult result = core::analyseBoard(board, *m_classifier);
	if (!result.success) {
		return; // This frame does not count.
	}
	assert(result.stones.size() == m_stones.size());

	for (unsigned i = 0; i < m_stones.size(); ++i) {
		if (result.confidence[i] < MIN_STONE_CONFIDENCE) {
			continue; // Unsure: this frame does not count for the spot.
		}
		m_stones[i].see(toStone(result.stones[i]));
	}
}

Board BoardReader::shownStones() const {
	const unsigned size = m_grid->boardSize;

	Board board(size);
	for (unsigned i = 0; i < m_stones.size(); ++i) {
		if (m_stones[i].shown != Board::Stone::Empty) {
			board.place(Coord{.x = i / size, .y = i % size}, m_stones[i].shown); // Column by column.
		}
	}
	return board;
}

} // namespace tengen::vision
