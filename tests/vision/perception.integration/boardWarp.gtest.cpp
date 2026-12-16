#include "vision/boardWarp.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

namespace tengen::vision {
namespace gtest {

static constexpr int SIDE = 100;
static constexpr BoardCorners CORNERS{{{10.f, 10.f}, {90.f, 10.f}, {90.f, 90.f}, {10.f, 90.f}}}; //!< TL, TR, BR, BL.

//! Red value of the quadrant corner i of CORNERS lies in.
static constexpr std::uint8_t shade(const std::size_t i) {
	return static_cast<std::uint8_t>(50u * (i + 1u));
}

static Image quadrants() {
	Image image{.width = SIDE, .height = SIDE, .data = {}};
	for (int y = 0; y < SIDE; ++y) {
		for (int x = 0; x < SIDE; ++x) {
			const bool right = x >= SIDE / 2;
			const bool lower = y >= SIDE / 2;
			image.data.insert(image.data.end(), {shade(lower ? (right ? 2u : 3u) : (right ? 1u : 0u)), 0u, 0u});
		}
	}
	return image;
}

TEST(BoardWarp, FirstCorner_EndsUpTopLeft) {
	for (std::size_t first = 0; first < CORNERS.size(); ++first) {
		BoardCorners picked{};
		for (std::size_t i = 0; i < picked.size(); ++i) {
			picked[i] = CORNERS[(first + i) % CORNERS.size()];
		}
		const Image board = warpPickedBoard(quadrants(), picked);
		ASSERT_FALSE(board.data.empty());
		EXPECT_EQ(board.data.front(), shade(first)) << "first corner " << first;
	}
}

TEST(BoardWarp, NoFrame_Empty) {
	EXPECT_TRUE(warpPickedBoard({}, CORNERS).data.empty());
}

TEST(BoardWarp, NoBoard_Empty) {
	EXPECT_TRUE(warpPickedBoard(quadrants(), {CORNERS[0], CORNERS[0], CORNERS[1], CORNERS[2]}).data.empty());           // Same corner twice.
	EXPECT_TRUE(warpPickedBoard(quadrants(), {{{10.f, 10.f}, {50.f, 10.f}, {90.f, 10.f}, {50.f, 90.f}}}).data.empty()); // Three on a line.
	EXPECT_TRUE(warpPickedBoard(quadrants(), {{{10.f, 10.f}, {12.f, 10.f}, {12.f, 12.f}, {10.f, 12.f}}}).data.empty()); // Almost one spot.
	EXPECT_TRUE(warpPickedBoard(quadrants(), {{{10.f, 10.f}, {90.f, 10.f}, {50.f, 30.f}, {50.f, 90.f}}}).data.empty()); // One inside the others.
}

} // namespace gtest
} // namespace tengen::vision
