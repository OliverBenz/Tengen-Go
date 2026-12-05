#pragma once

#include "vision/boardWarp.hpp"
#include "vision/image.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace tengen::vision {

//! The grid lines of a board, given by their intersections.
struct Grid {
	unsigned size{0};                 //!< Lines per side.
	std::vector<Point> intersections; //!< Row after row: Coord{x, y} at y * size + x.
};

//! What a frame shows of the board, turned so the first corner is at the top left.
struct Reading {
	Image board;              //!< Once the grid is found, cut to it with half a line spacing around. Before, the board within the corners. Empty if they span no board.
	std::optional<Grid> grid; //!< Positions in board. None until found.
};

//! Reads a physical board from the frames of a camera. Finds its grid once, then keeps it for all frames after. Keeps no frame.
//! Not thread-safe: one read() at a time.
class BoardReader {
public:
	BoardReader();
	~BoardReader();

	Reading read(const Image& frame, const BoardCorners& corners); //!< Corners other than last time's start over: the grid is looked for again.

private:
	struct State;
	std::unique_ptr<State> m_state; //!< Hides core and OpenCV.
};

} // namespace tengen::vision
