#pragma once

#include "vision/image.hpp"

#include <array>
#include <optional>

namespace tengen::vision {

//! A point in image coordinates.
struct Point {
	float x{0.f};
	float y{0.f};

	bool operator==(const Point&) const = default;
};

//! The outermost grid intersections as picked on a frame. The first one is where the game has Coord{0, 0}, the others in any order.
using BoardCorners = std::array<Point, 4>;

//! The board within the corners, warped square with the first corner at the top left, as the game shows it.
//! Empty if the corners span no board.
Image warpPickedBoard(const Image& frame, const BoardCorners& corners);

//! The corners of the board found on the frame, for the user to check. Empty if none was found.
//! The first one is at the bottom right: the player's top left if the camera looks at the board from the opposite side.
std::optional<BoardCorners> suggestCorners(const Image& frame);

} // namespace tengen::vision
