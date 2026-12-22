#include "gtp.hpp"

#include <gtest/gtest.h>

#include <expected>
#include <optional>
#include <string>
#include <variant>

namespace tengen::gtest {

using namespace engine;

//! Board coordinate of a parsed vertex. Nullopt when the move is not a placement.
static std::optional<Coord> placedAt(const std::string& vertex, const unsigned boardSize) {
	const auto move   = gtp::parseMove(vertex, boardSize);
	const auto* place = move ? std::get_if<Place>(&*move) : nullptr;
	return place ? std::optional{place->coord} : std::nullopt;
}

TEST(GtpResponse, StandardUsage) {
	EXPECT_EQ(gtp::parseResponse("= D4\n\n"), "D4");
	EXPECT_EQ(gtp::parseResponse("=\n\n"), "");                                           // Success without a value, e.g. play.
	EXPECT_EQ(gtp::parseResponse("? illegal move\n\n"), std::unexpected("illegal move")); // Reason becomes the error.
}

TEST(GtpResponse, EdgeCases) {
	EXPECT_EQ(gtp::parseResponse("= 2\n\n"), "2");                                               // Numeric value is not taken for an id.
	EXPECT_EQ(gtp::parseResponse("=3 pass\n\n"), "pass");                                        // Id is skipped.
	EXPECT_EQ(gtp::parseResponse("?7 unknown command\n\n"), std::unexpected("unknown command")); // Id is skipped on failure too.
	EXPECT_EQ(gtp::parseResponse("= play\nquit\n\n"), "play\nquit");                             // Multi-line value is kept.

	EXPECT_FALSE(gtp::parseResponse("?\n\n").has_value()); // Failure without a reason.
	EXPECT_FALSE(gtp::parseResponse("").has_value());
	EXPECT_FALSE(gtp::parseResponse(" \t\r\n\n").has_value());
	EXPECT_FALSE(gtp::parseResponse("Segmentation fault\n\n").has_value()); // Not GTP at all.
}

TEST(GtpMove, StandardUsage) {
	EXPECT_TRUE(std::holds_alternative<Pass>(gtp::parseMove("pass", 9u).value()));
	EXPECT_TRUE(std::holds_alternative<engine::Resign>(gtp::parseMove("resign", 9u).value()));
	EXPECT_EQ(placedAt("D4", 9u), (Coord{3u, 5u})); // Rows count from the bottom in GTP, from the top on our board.
}

TEST(GtpMove, EdgeCases) {
	// Keywords and vertices ignore case.
	EXPECT_TRUE(std::holds_alternative<Pass>(gtp::parseMove("PASS", 9u).value()));
	EXPECT_TRUE(std::holds_alternative<engine::Resign>(gtp::parseMove("Resign", 9u).value()));
	EXPECT_EQ(placedAt("d4", 9u), (Coord{3u, 5u}));

	// Corners.
	EXPECT_EQ(placedAt("A1", 9u), (Coord{0u, 8u}));
	EXPECT_EQ(placedAt("A9", 9u), (Coord{0u, 0u}));
	EXPECT_EQ(placedAt("T19", 19u), (Coord{18u, 0u}));

	// GTP skips 'I', so 'J' is the ninth column.
	EXPECT_EQ(placedAt("H1", 9u), (Coord{7u, 8u}));
	EXPECT_EQ(placedAt("J1", 9u), (Coord{8u, 8u}));
	EXPECT_FALSE(gtp::parseMove("I5", 9u).has_value());

	EXPECT_FALSE(gtp::parseMove("K1", 9u).has_value());          // Column past the board.
	EXPECT_FALSE(gtp::parseMove("A0", 9u).has_value());          // Row zero.
	EXPECT_FALSE(gtp::parseMove("A10", 9u).has_value());         // Row past the board.
	EXPECT_FALSE(gtp::parseMove("A4294967296", 9u).has_value()); // Row overflows unsigned.
	EXPECT_FALSE(gtp::parseMove("A-1", 9u).has_value());
	EXPECT_FALSE(gtp::parseMove("", 9u).has_value());
	EXPECT_FALSE(gtp::parseMove("D", 9u).has_value());   // Column without row.
	EXPECT_FALSE(gtp::parseMove("4", 9u).has_value());   // Row without column.
	EXPECT_FALSE(gtp::parseMove("D4x", 9u).has_value()); // Trailing text.
}

} // namespace tengen::gtest
