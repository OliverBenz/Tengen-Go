#pragma once

#include "vision/image.hpp"

#include <array>

namespace tengen::vision {

//! A point in image coordinates.
struct Point {
	float x{0.f};
	float y{0.f};

	bool operator==(const Point&) const = default;
};

//! The board corners as picked on a frame. The first one is where the game has Coord{0, 0}, the others in any order.
using BoardCorners = std::array<Point, 4>;

//! The board within the corners, warped square with the first corner at the top left, as the game shows it.
//! Unlike core::warpToCorners, which keeps the camera's top left. Empty if the corners span no board.
Image warpPickedBoard(const Image& frame, const BoardCorners& corners);

} // namespace tengen::vision
