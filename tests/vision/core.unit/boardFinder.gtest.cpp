#include "syntheticBoard.hpp"

#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>

namespace tengen::vision::core {
namespace gtest {

// The board finder returns the outermost grid intersections, the top left one first.
TEST(ProcessSynthetic, Find_Board_FullFramePerspective) {
	static constexpr double HALF_SPACING = 30.0; //!< Pixels, the grid lines lie about 65 px apart.

	const SyntheticScene scene = makeFullFrameSyntheticScene();
	ASSERT_FALSE(scene.image.empty());

	const auto corners = findBoardCorners(scene.image);
	ASSERT_TRUE(corners.has_value());
	EXPECT_LT(cv::norm(corners->front() - scene.gridCorners[0]), HALF_SPACING);
	for (const cv::Point2f& gridCorner: scene.gridCorners) {
		EXPECT_TRUE(std::ranges::any_of(*corners, [&](const cv::Point2f corner) { return cv::norm(corner - gridCorner) < HALF_SPACING; })) << gridCorner;
	}

	const auto warpResult = warpToCorners(scene.image, *corners);
	const auto geometry   = analyseGeometry(warpResult);
	const auto rectified  = transformImage(scene.image, geometry);
	EXPECT_FALSE(rectified.imageB.empty());
	EXPECT_FALSE(rectified.geometry.H.empty());
	EXPECT_EQ(rectified.geometry.boardSize, 13u);
}

// The board finder looks for the grid, so an outline without one is no board.
TEST(ProcessSynthetic, Find_Board_OutlineOnly) {
	const cv::Mat image = makeOutlineOnlySyntheticScene();
	ASSERT_FALSE(image.empty());

	EXPECT_FALSE(findBoardCorners(image).has_value());
}

// A board cut by the image border shows no complete grid, so it is no board rather than a smaller or shifted one.
TEST(ProcessSynthetic, Find_Board_CutByBorder_OneLine) {
	// 19x19 lines 42 px apart from x = 542: the last one, at x = 1298, lies outside the 1280 px wide image.
	const SyntheticScene scene = makeBoardScene(19u, {1280, 960}, {{{470.f, 30.f}, {1370.f, 30.f}, {1370.f, 930.f}, {470.f, 930.f}}});

	EXPECT_FALSE(findBoardCorners(scene.image).has_value());
}

TEST(ProcessSynthetic, Find_Board_CutByBorder_TwoLines) {
	// 13x13 lines 63 px apart from y = 302: the last two, at y = 995 and 1058, lie outside the 960 px high image.
	const SyntheticScene scene = makeBoardScene(13u, {1280, 960}, {{{190.f, 230.f}, {1090.f, 230.f}, {1090.f, 1130.f}, {190.f, 1130.f}}});

	EXPECT_FALSE(findBoardCorners(scene.image).has_value());
}

// Only the board's edge is cut: the grid and the empty margin around it are in the image, so the board is found.
TEST(ProcessSynthetic, Find_Board_EdgeCutByBorder) {
	static constexpr double HALF_SPACING = 20.0; //!< Pixels, the grid lines lie 42 px apart.

	// 19x19 lines 42 px apart from x = 462 to 1218, 1.5 spacings off the image border. The board edge, at x = 1289, is not.
	const SyntheticScene scene = makeBoardScene(19u, {1280, 960}, {{{390.f, 30.f}, {1290.f, 30.f}, {1290.f, 930.f}, {390.f, 930.f}}});

	const auto corners = findBoardCorners(scene.image);
	ASSERT_TRUE(corners.has_value());
	for (const cv::Point2f& gridCorner: scene.gridCorners) {
		EXPECT_TRUE(std::ranges::any_of(*corners, [&](const cv::Point2f corner) { return cv::norm(corner - gridCorner) < HALF_SPACING; })) << gridCorner;
	}
}

// A board small in a large frame: its lines lie 42 px apart, too close for the usual working size of a 4K image.
TEST(ProcessSynthetic, Find_Board_SmallInFrame) {
	static constexpr double HALF_SPACING = 20.0; //!< Pixels.

	const SyntheticScene scene = makeBoardScene(9u, {3840, 2160}, {{{1700.f, 900.f}, {2100.f, 900.f}, {2100.f, 1300.f}, {1700.f, 1300.f}}});

	const auto corners = findBoardCorners(scene.image);
	ASSERT_TRUE(corners.has_value());
	for (const cv::Point2f& gridCorner: scene.gridCorners) {
		EXPECT_TRUE(std::ranges::any_of(*corners, [&](const cv::Point2f corner) { return cv::norm(corner - gridCorner) < HALF_SPACING; })) << gridCorner;
	}
}

// Any bit depth: a 16-bit image shows the same board as its 8-bit original.
TEST(ProcessSynthetic, Find_Board_16Bit) {
	const SyntheticScene scene = makeFullFrameSyntheticScene();
	cv::Mat image16;
	scene.image.convertTo(image16, CV_16U, 257.0);

	const auto corners   = findBoardCorners(scene.image);
	const auto corners16 = findBoardCorners(image16);
	ASSERT_TRUE(corners.has_value());
	ASSERT_TRUE(corners16.has_value());
	for (std::size_t k = 0; k < corners->size(); ++k) {
		EXPECT_LT(cv::norm((*corners16)[k] - (*corners)[k]), 1.0);
	}
}

// An image far too narrow for a board holds none.
TEST(ProcessSynthetic, Find_Board_Sliver) {
	const cv::Mat image(2, 3000, CV_8UC3, cv::Scalar(145, 180, 208));

	EXPECT_FALSE(findBoardCorners(image).has_value());
}

// A steep view of a turned board, where one corner is both the leftmost and the topmost, still warps in order.
TEST(ProcessSynthetic, Warp_SteepTurnedBoard_KeepsCornerOrder) {
	const Corners clockwise{{{100.f, 211.f}, {316.f, 123.f}, {754.f, 323.f}, {827.f, 547.f}}};
	const cv::Mat image(600, 900, CV_8UC3, cv::Scalar::all(0));

	const auto warpResult = warpToCorners(image, {clockwise[0], clockwise[2], clockwise[1], clockwise[3]});
	EXPECT_EQ(warpResult.contourCorners, clockwise);
}

} // namespace gtest
} // namespace tengen::vision::core
