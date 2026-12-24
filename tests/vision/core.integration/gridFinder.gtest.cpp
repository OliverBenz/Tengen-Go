#include "vision/core/gridFinder.hpp"

#include "geometryGroundTruth.hpp"
#include "testDataHelpers.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>
#include <vector>

// The gridFinder tests verify that, given the outer corners of the grid, we find the grid between them, and none if the
// corners lie elsewhere. The corners come from the .json file next to each image, so the boardFinder is not involved.
namespace tengen::vision::core {
namespace gtest {

//! The labelled photos of the test sets: 9x9, 13x13 and 19x19 boards, empty or with a few stones.
static std::vector<std::filesystem::path> labelledImages() {
	std::vector<std::filesystem::path> images;
	for (const auto* testSet: {"angled_easy", "angled_hard", "angled_hard_lighting", "empty_angle_none", "empty_angle_small"}) {
		images.append_range(getImagesInDirectory(std::filesystem::path(PATH_TEST_IMG) / testSet));
	}
	EXPECT_EQ(images.size(), 26u);
	return images;
}

static GeometryGroundTruth loadGeometry(const std::filesystem::path& imagePath) {
	return GeometryGroundTruth::loadFromFile(std::filesystem::path(imagePath).replace_extension(".json"));
}

//! The labelled grid corners, each moved outwards by \p lines grid lines along both its sides. Negative moves inwards.
static Corners cornersMovedBy(const GeometryGroundTruth& geometry, const std::array<cv::Point2f, 4>& lines) {
	static const std::array<cv::Point2f, 4> OUTWARDS = {{{-1.f, -1.f}, {1.f, -1.f}, {1.f, 1.f}, {-1.f, 1.f}}};
	const float last                                 = static_cast<float>(geometry.boardSize) - 1.f;
	const Corners lattice                            = {{{0.f, 0.f}, {last, 0.f}, {last, last}, {0.f, last}}};

	std::vector<cv::Point2f> moved;
	moved.reserve(lattice.size());
	for (std::size_t i = 0; i < lattice.size(); ++i) {
		moved.push_back(lattice[i] + cv::Point2f(OUTWARDS[i].x * lines[i].x, OUTWARDS[i].y * lines[i].y));
	}
	std::vector<cv::Point2f> corners;
	cv::perspectiveTransform(moved, corners, cv::getPerspectiveTransform(lattice.data(), geometry.gridCorners.data()));
	return {corners[0], corners[1], corners[2], corners[3]};
}

//! Expects the labelled grid from the corners moved by \p lines. The first corner decides the orientation of the warped
//! image, so each is first once.
static void expectGrid(const std::vector<std::filesystem::path>& images, const std::array<cv::Point2f, 4>& lines) {
	for (const auto& imagePath: images) {
		const cv::Mat image = cv::imread(imagePath.string());
		ASSERT_FALSE(image.empty()) << "Could not load " << imagePath;
		const GeometryGroundTruth geometry = loadGeometry(imagePath);

		Corners corners = cornersMovedBy(geometry, lines);
		for (std::size_t first = 0; first < corners.size(); ++first) {
			SCOPED_TRACE(std::format("{}, corner {} first", imagePath.string(), first));
			const RectifiedBoard board = transformImage(image, analyseGeometry(warpToCorners(image, corners)));
			std::ranges::rotate(corners, corners.begin() + 1);
			if (!isValidRectifiedBoard(board)) {
				ADD_FAILURE() << "No grid found";
				continue;
			}
			verifyRectifiedBoard(board, geometry);
		}
	}
}

TEST(GridFinder, CornersOnGrid) {
	expectGrid(labelledImages(), {});
}

// Nobody drags a corner onto the exact pixel. Some land outside the grid, some inside.
TEST(GridFinder, CornersSlightlyOff) {
	expectGrid(labelledImages(), {{{0.4f, 0.1f}, {-0.3f, 0.3f}, {0.f, -0.4f}, {0.3f, 0.2f}}});
}

// Stones hide most of the lines.
TEST(GridFinder, CrowdedBoard) {
	const std::filesystem::path trainingData = PATH_TRAINING_IMG;
	expectGrid({trainingData / "board_3/angle_1.jpg", trainingData / "board_3/angle_5.jpg", trainingData / "board_3/angle_13.jpg",
	            trainingData / "board_4/angle_3.jpg", trainingData / "board_4/angle_10.jpg", trainingData / "board_4/angle_16.jpg"},
	           {});
}

// E.g. by an arm. The grid is kept once found, so one guessed from the visible half would stay wrong.
TEST(GridFinder, HalfCoveredBoard_NoGrid) {
	for (const auto& imagePath: labelledImages()) {
		SCOPED_TRACE(imagePath.string());
		cv::Mat image = cv::imread(imagePath.string());
		ASSERT_FALSE(image.empty());
		const GeometryGroundTruth geometry = loadGeometry(imagePath);

		const float half      = 0.5f * (static_cast<float>(geometry.boardSize) - 1.f);
		const Corners covered = cornersMovedBy(geometry, {{{1.f, 1.f}, {-half, 1.f}, {-half, 1.f}, {1.f, 1.f}}});
		cv::fillConvexPoly(image, std::vector<cv::Point>(covered.begin(), covered.end()), cv::Scalar(120, 150, 200));
		EXPECT_FALSE(isValidGeometry(analyseGeometry(warpToCorners(image, geometry.gridCorners))));
	}
}

// A grid that does not end at the corners must not pass for one: every stone would be read one line off.
// Not covered: all corners moved by one line the same way still pass, as that looks like a grid too.
TEST(GridFinder, CornersOnOtherLines_NoGrid) {
	for (const auto& imagePath: labelledImages()) {
		SCOPED_TRACE(imagePath.string());
		const cv::Mat image = cv::imread(imagePath.string());
		ASSERT_FALSE(image.empty());
		const GeometryGroundTruth geometry = loadGeometry(imagePath);

		const auto findsGrid = [&](const Corners& corners) { return isValidGeometry(analyseGeometry(warpToCorners(image, corners))); };
		EXPECT_FALSE(findsGrid(geometry.boardCorners)) << "On the edge of the board";
		EXPECT_FALSE(findsGrid(cornersMovedBy(geometry, {{{-1.f, -1.f}, {-1.f, -1.f}, {-1.f, -1.f}, {-1.f, -1.f}}}))) << "One line inside the grid";
		EXPECT_FALSE(findsGrid(cornersMovedBy(geometry, {{{-1.f, -1.f}, {}, {}, {}}}))) << "One corner one line inside the grid";
	}
}

} // namespace gtest
} // namespace tengen::vision::core
