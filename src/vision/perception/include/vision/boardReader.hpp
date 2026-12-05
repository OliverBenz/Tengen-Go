#pragma once

#include "model/board.hpp"
#include "vision/image.hpp"

#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace tengen::vision {

//! A point in image coordinates.
struct Point {
	float x{0.f};
	float y{0.f};

	bool operator==(const Point&) const = default;
};

//! The board corners as picked on a frame. The first one is where the game has Coord{0, 0}, the others in any order.
using BoardCorners = std::array<Point, 4>;

//! The grid lines of a board, given by their intersections, and the stones on them.
struct Grid {
	unsigned size{0};                 //!< Lines per side.
	std::vector<Point> intersections; //!< Row after row: Coord{x, y} at y * size + x.
	Board stones;                     //!< An intersection changes once it shows another stone, or none, STABLE_FRAMES frames in a row. At first all are empty.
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
	static constexpr unsigned STABLE_FRAMES = 5; //!< Light flickers and hands pass over the board: a single frame does not count.

	BoardReader(); //!< \throws std::runtime_error if the stone model does not load.
	~BoardReader();

	Reading read(const Image& frame, const BoardCorners& corners); //!< Corners other than last time's start over: grid and stones are looked for again.

private:
	struct State;
	std::unique_ptr<State> m_state; //!< Hides core and OpenCV.
};

} // namespace tengen::vision
