#pragma once

namespace tengen {

//! Coordinate pair for the board.
struct Coord {
	unsigned x;
	unsigned y;

	bool operator==(const Coord&) const = default;
};

} // namespace tengen