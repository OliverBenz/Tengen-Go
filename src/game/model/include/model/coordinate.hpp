#pragma once

#include <string_view>

namespace tengen {

//! Column labels as players read them. Common rule to skip 'I'.
inline constexpr std::string_view COLUMN_LETTERS = "ABCDEFGHJKLMNOPQRST";

//! Coordinate pair for the board.
struct Coord {
	unsigned x;
	unsigned y;

	bool operator==(const Coord&) const = default;
};

} // namespace tengen
