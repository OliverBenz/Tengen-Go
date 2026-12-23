#include "vision/boardWarp.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>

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

//! The camera faces the player, so the player's top left is at the bottom right of the photo.
TEST(SuggestCorners, StartsAtTheBottomRight) {
	const cv::Mat photo = cv::imread(PATH_TEST_IMG "empty_angle_small/size_13.jpeg");
	ASSERT_FALSE(photo.empty());

	const auto corners = suggestCorners({.width = photo.cols, .height = photo.rows, .data = {photo.datastart, photo.dataend}});
	ASSERT_TRUE(corners.has_value());

	static constexpr float TOLERANCE = 30.f;           //!< [px] About half a grid spacing.
	EXPECT_NEAR(corners->front().x, 997.f, TOLERANCE); // Grid corners as labelled in size_13.json.
	EXPECT_NEAR(corners->front().y, 1360.f, TOLERANCE);
	EXPECT_NEAR((*corners)[2].x, 208.f, TOLERANCE); // The opposite one.
	EXPECT_NEAR((*corners)[2].y, 591.f, TOLERANCE);
}

TEST(SuggestCorners, NoFrame_Empty) {
	EXPECT_FALSE(suggestCorners({}).has_value());
}

TEST(SuggestCorners, NoBoard_Empty) {
	EXPECT_FALSE(suggestCorners(quadrants()).has_value());
}

} // namespace gtest
} // namespace tengen::vision
