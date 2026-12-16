#include "vision/boardReader.hpp"

#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"
#include "vision/core/stoneFinder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace tengen::vision {

static constexpr unsigned STABLE_FRAMES = 10; //!< Outlasts flicker and short glare.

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

//! Changes only once the same stone, or none, is seen STABLE_FRAMES frames in a row.
struct BoardReader::DebouncedStone {
	Stone shown{Stone::Empty};
	Stone seen{Stone::Empty}; //!< In the last frame.
	unsigned streak{0};       //!< Frames in a row that showed seen.

	void see(const Stone stone) {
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
	BoardReading reading{.board = warpPickedBoard(frame, corners)};
	if (reading.board.data.empty()) {
		return reading;
	}

	const cv::Mat bgrImage(frame.height, frame.width, CV_8UC3, const_cast<std::uint8_t*>(frame.data.data())); // Only read.
	core::Corners quad{};
	std::ranges::transform(corners, quad.begin(), [](const Point corner) { return cv::Point2f(corner.x, corner.y); });


	// Update corners if new ones selectec
	if (corners != m_corners) {
		m_corners = corners;
		m_grid.reset();
	}

	// Only do geometry detection if not done yet
	if (!m_grid) {
		const core::BoardGeometry grid = core::analyseGeometry(core::warpToCorners(bgrImage, quad));
		if (!core::isValidGeometry(grid)) {
			return reading; // Try again on the next frame.
		}
		m_grid = std::make_unique<core::BoardGeometry>(grid);
		m_stones.assign(grid.intersections.size(), {}); // None seen yet.
	}

	// Image transformation and stone finding
	const core::RectifiedBoard rectified = core::transformImage(bgrImage, *m_grid);
	if (!core::isValidRectifiedBoard(rectified)) {
		return reading;
	}
	const core::StoneResult result = core::analyseBoard(rectified, *m_classifier);
	if (!result.success) {
		return reading;
	}

	for (std::size_t i = 0; i < m_stones.size(); ++i) {
		m_stones[i].see(toStone(result.stones[i]));
	}

	// Prepare output
	reading.size = m_grid->boardSize;
	std::ranges::transform(m_grid->intersections, std::back_inserter(reading.intersections), [](const cv::Point2f p) { return Point{.x = p.x, .y = p.y}; });
	std::ranges::transform(m_stones, std::back_inserter(reading.stones), &DebouncedStone::shown);

	const cv::Mat& board = rectified.imageB;
	reading.board        = {.width = board.cols, .height = board.rows, .data = std::vector<std::uint8_t>(board.data, board.data + board.total() * board.elemSize())};

	return reading;
}

} // namespace tengen::vision
