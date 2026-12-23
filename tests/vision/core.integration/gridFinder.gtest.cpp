#include "vision/core/gridFinder.hpp"

#include "geometryGroundTruth.hpp"
#include "testDataHelpers.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <gtest/gtest.h>
#include <opencv2/core/types.hpp>

// TODO: Can we perform more tests on the transformed image?
// TODO: The two runTest functions only differ by how we WarpToBoard. Could merge the functions.

// The gridFinder tests only verify that, given an image of a go board, we can detect the grid in the image.
// This is done using the .json files next to each image containing the board and grid coordiantes in two ways:
//  1) We make the boardFinder output from the labelled corners: the board, the grid or a sloppy board quad, each corner first once.
//  2) We use the actual output of the boardFinder step.
// These tests require a pair: (<image>.jpg, <image>.json) where the json describes the geometry as documented.
namespace tengen::vision::core {
namespace gtest {

static constexpr float TOLERANCE_FRACTION = 0.1f; //!< Percentage of acceptable error relative to the contour bounding box / spacing.

//! The quad handed to the gridFinder step, made from the labelled geometry.
using QuadFrom = Corners (*)(const GeometryGroundTruth& geometry);

static Corners labelledBoard(const GeometryGroundTruth& geometry) {
	return geometry.boardCorners;
}

static Corners labelledGrid(const GeometryGroundTruth& geometry) {
	return geometry.gridCorners;
}

//! The labelled board corners, each moved by 5% of the board size in a fixed pattern: a sloppy quad, as picked by hand.
static Corners skewedBoard(const GeometryGroundTruth& geometry) {
	static constexpr float SKEW                        = 0.05f;
	static const std::array<cv::Point2f, 4> DIRECTIONS = {{{1.f, 0.5f}, {-0.5f, 1.f}, {-1.f, -0.5f}, {0.5f, -1.f}}};

	const float boardSize = minimumCornerPointDistance(geometry.boardCorners);
	Corners corners       = geometry.boardCorners;
	for (std::size_t i = 0; i < corners.size(); ++i) {
		corners[i] += SKEW * boardSize * DIRECTIONS[i];
	}
	return corners;
}

//! 1) Given an input image, warps it to the quad \p quadFrom makes from the labelled geometry, once with each corner first,
//!    then tests the gridFinder step with this prepared image.
static void runIdealTest(const std::string& testSetName, unsigned imageCount, const QuadFrom quadFrom) {
	const auto TEST_PATH = std::filesystem::path(PATH_TEST_IMG) / testSetName;

	// Load images file
	const auto images = getImagesInDirectory(TEST_PATH);
	ASSERT_EQ(images.size(), imageCount);
	ensureJsonExists(images);

	// Get the corner points of the board
	for (const auto& imagePath: images) {
		SCOPED_TRACE(imagePath.string());

		// A) Prepare the test
		// Load image
		const cv::Mat image = cv::imread(imagePath.string());
		if (image.empty()) {
			ADD_FAILURE() << "Could not load " << imagePath << "\n";
			continue;
		}

		// Load geometry information
		const auto jsonPath                = std::filesystem::path(imagePath).replace_extension(".json");
		const GeometryGroundTruth geometry = GeometryGroundTruth::loadFromFile(jsonPath);
		const Corners quad                 = quadFrom(geometry);
		const float quadTolerance          = TOLERANCE_FRACTION * minimumCornerPointDistance(quad);

		// The first corner decides the orientation of the warped image, so the grid must not depend on it.
		for (std::size_t first = 0; first < quad.size(); ++first) {
			SCOPED_TRACE(std::format("corner {} first", first));
			Corners turnedQuad = quad;
			std::ranges::rotate(turnedQuad, turnedQuad.begin() + static_cast<std::ptrdiff_t>(first));

			const WarpResult warpResult = warpToCorners(image, turnedQuad);
			if (!pointSetsMatch(warpResult.contourCorners, quad, quadTolerance)) {
				ADD_FAILURE() << "Ideal warp did not reproduce the quad for " << imagePath << "\n";
				continue;
			}

			// B) Start of the geometry test
			const BoardGeometry result = analyseGeometry(warpResult);
			EXPECT_TRUE(isValidGeometry(result));
			verifyBoardGeometry(result, geometry, TOLERANCE_FRACTION);

			// TODO: Can we do some tests on the transformed image?
			const RectifiedBoard board = transformImage(image, result);
			EXPECT_TRUE(isValidRectifiedBoard(board));
			verifyRectifiedBoard(board, geometry);
		}
	}
}

//! 2) Given in input image, performs the boardFinder step, then tests the gridFinder step with the output of the boardFinder.
static void runFullTest(const std::string& testSetName, unsigned imageCount) {
	const auto TEST_PATH = std::filesystem::path(PATH_TEST_IMG) / testSetName;

	// Load images file
	const auto images = getImagesInDirectory(TEST_PATH);
	ASSERT_EQ(images.size(), imageCount);
	ensureJsonExists(images);

	// Get the corner points of the board
	for (const auto& imagePath: images) {
		SCOPED_TRACE(imagePath.string());

		// A) Prepare the test
		// Load image
		const cv::Mat image = cv::imread(imagePath.string());
		if (image.empty()) {
			ADD_FAILURE() << "Could not load " << imagePath << "\n";
			continue;
		}

		// Load geometry information
		const auto jsonPath                = std::filesystem::path(imagePath).replace_extension(".json");
		const GeometryGroundTruth geometry = GeometryGroundTruth::loadFromFile(jsonPath);

		// Check that we found the grid corners.
		const WarpResult warpResult = warpToBoard(image);
		if (!cornersMatchGrid(warpResult.contourCorners, geometry)) {
			ADD_FAILURE() << "BoardFinder corners are not the grid corners for " << imagePath << "\n";
			continue;
		}

		// B) Start of the geometry test
		const BoardGeometry result = analyseGeometry(warpResult);
		EXPECT_TRUE(isValidGeometry(result));
		verifyBoardGeometry(result, geometry, TOLERANCE_FRACTION);

		// TODO: Can we do some tests on the transformed image?
		const RectifiedBoard board = transformImage(image, result);
		EXPECT_TRUE(isValidRectifiedBoard(board));
		verifyRectifiedBoard(board, geometry);
	}
}


// Ideal tests
TEST(GridFinder, Ideal_Angled_Easy) {
	runIdealTest("angled_easy", 6u, labelledBoard);
}
TEST(GridFinder, Ideal_Angled_Hard) {
	runIdealTest("angled_hard", 8u, labelledBoard);
}
TEST(GridFinder, Ideal_Angled_Hard_Lighting) {
	runIdealTest("angled_hard_lighting", 6u, labelledBoard);
}

// Grid framed: the boardFinder step may return the grid outline instead of the board's.
TEST(GridFinder, GridFramed_Angled_Easy) {
	runIdealTest("angled_easy", 6u, labelledGrid);
}
TEST(GridFinder, GridFramed_Angled_Hard) {
	runIdealTest("angled_hard", 8u, labelledGrid);
}
TEST(GridFinder, GridFramed_Angled_Hard_Lighting) {
	runIdealTest("angled_hard_lighting", 6u, labelledGrid);
}

// Skewed: a sloppy quad leaves the grid lines slanting in the warped image.
TEST(GridFinder, Skewed_Angled_Easy) {
	runIdealTest("angled_easy", 6u, skewedBoard);
}
TEST(GridFinder, Skewed_Angled_Hard) {
	runIdealTest("angled_hard", 8u, skewedBoard);
}
TEST(GridFinder, Skewed_Angled_Hard_Lighting) {
	runIdealTest("angled_hard_lighting", 6u, skewedBoard);
}
// The empty sets hold a 9x9, a 13x13 and a 19x19 board each.
TEST(GridFinder, Skewed_Empty_Angle_None) {
	runIdealTest("empty_angle_none", 3u, skewedBoard);
}
TEST(GridFinder, Skewed_Empty_Angle_Small) {
	runIdealTest("empty_angle_small", 3u, skewedBoard);
}

// Full tests
TEST(GridFinder, Full_Angled_Easy) {
	runFullTest("angled_easy", 6u);
}
TEST(GridFinder, Full_Angled_Hard) {
	runFullTest("angled_hard", 8u);
}
TEST(GridFinder, Full_Angled_Hard_Lighting) {
	runFullTest("angled_hard_lighting", 6u);
}

} // namespace gtest
} // namespace tengen::vision::core
