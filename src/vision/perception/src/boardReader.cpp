#include "vision/boardReader.hpp"

#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"
#include "vision/core/stoneFinder.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iterator>
#include <utility>

namespace tengen::vision {

static constexpr unsigned STABLE_FRAMES = 10; //!< Outlasts flicker and short glare.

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

//! Changes only once the same stone, or none, is seen STABLE_FRAMES frames in a row.
struct BoardReader::DebouncedStone {
	Board::Stone shown{Board::Stone::Empty};
	Board::Stone seen{Board::Stone::Empty}; //!< In the last frame.
	unsigned streak{0};                     //!< Frames in a row that showed seen.

	void see(const Board::Stone stone) {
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
	// Map to openCV style image
	const cv::Mat bgrImage(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.data.data()));

	// New corners, new grid.
	if (corners != m_corners) {
		m_corners = corners;
		m_grid.reset();
	}
	if (!m_grid) {
		Image warped = warpPickedBoard(frame, corners);
		if (warped.data.empty()) {
			return {}; // The corners span no board.
		}

		core::Corners quad{};
		std::ranges::transform(corners, quad.begin(), [](const Point corner) { return cv::Point2f(corner.x, corner.y); });
		const core::BoardGeometry grid = core::analyseGeometry(core::warpToCorners(bgrImage, quad));
		if (!core::isValidGeometry(grid)) {
			return {.image = std::move(warped)}; // Try again on the next frame.
		}
		m_grid = std::make_unique<core::BoardGeometry>(grid);
		m_stones.assign(grid.intersections.size(), {}); // None seen yet.
	}

	// Find the stones.
	const core::RectifiedBoard rectified = core::transformImage(bgrImage, *m_grid);
	const core::StoneResult result       = core::analyseBoard(rectified, *m_classifier);
	assert(result.stones.size() == m_stones.size());
	const unsigned size = m_grid->boardSize;
	Board board(size);
	for (unsigned i = 0; i < m_stones.size(); ++i) {
		m_stones[i].see(toStone(result.stones[i]));
		if (m_stones[i].shown != Board::Stone::Empty) {
			board.place(Coord{.x = i / size, .y = i % size}, m_stones[i].shown); // Column by column.
		}
	}

	// Prepare the output.
	const cv::Mat& image = rectified.imageB;
	BoardReading reading{
	        .image = {.width = image.cols, .height = image.rows, .data = std::vector<std::uint8_t>(image.data, image.data + image.total() * image.elemSize())},
	        .board = std::move(board),
	};
	std::ranges::transform(m_grid->intersections, std::back_inserter(reading.intersections), [](const cv::Point2f p) { return Point{.x = p.x, .y = p.y}; });
	return reading;
}

} // namespace tengen::vision
