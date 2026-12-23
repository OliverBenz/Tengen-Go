#include "vision/core/boardFinder.hpp"

#include "geometryGroundTruth.hpp"
#include "testDataHelpers.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>
#include <string>

// The boardFinder tests only verify that, given an image of a go board, we can detect the board in the image: its
// outermost grid intersections, as labelled in the .json file next to each image.
namespace tengen::vision::core {
namespace gtest {

//! Format a corner set for a failure message.
static std::string formatCorners(const std::array<cv::Point2f, 4>& points) {
	std::string text;
	for (const auto& p: points) {
		text += std::format(" ({:.1f}, {:.1f})", p.x, p.y);
	}
	return text;
}


//! Load the png files in the given resource subdirectory.
static void runTest(const std::string& testSetName, unsigned imageCount) {
	const auto TEST_PATH = std::filesystem::path(PATH_TEST_IMG) / testSetName;

	// Get test images and ensure valid
	const auto images = getImagesInDirectory(TEST_PATH);
	ASSERT_EQ(images.size(), imageCount);
	ensureJsonExists(images);

	// Checks below are non-fatal so one bad image does not hide the results of the remaining ones.
	for (const auto& imagePath: images) {
		// Load image
		const cv::Mat image = cv::imread(imagePath.string());
		if (image.empty()) {
			ADD_FAILURE() << "Could not load " << imagePath << "\n";
			continue;
		}

		// Find the Go board
		const auto corners = findBoardCorners(image);
		if (!corners) {
			ADD_FAILURE() << "BoardFinder found no board in " << imagePath << "\n";
			continue;
		}

		// Load the real geometry from the json file
		const auto jsonPath                = std::filesystem::path(imagePath).replace_extension(".json");
		const GeometryGroundTruth geometry = GeometryGroundTruth::loadFromFile(jsonPath);

		// Check that we found the grid corners, the top left one first.
		EXPECT_TRUE(cornersMatchGrid(*corners, geometry)) << "Corners are not the grid corners in '" << imagePath.string() << "'.\n"
		                                                  << "  corners:" << formatCorners(*corners) << "\n"
		                                                  << "  grid:   " << formatCorners(geometry.gridCorners);
		const auto topLeft = std::ranges::min_element(*corners, {}, [](const cv::Point2f corner) { return corner.x + corner.y; });
		EXPECT_EQ(topLeft, corners->begin()) << "The first corner is not the top left one in '" << imagePath.string() << "'.";
	}
}

TEST(BoardFinder, Angled_Easy) {
	runTest("angled_easy", 6u);
}

TEST(BoardFinder, Angled_Hard) {
	runTest("angled_hard", 8u);
}

TEST(BoardFinder, Angled_Hard_Lighting) {
	runTest("angled_hard_lighting", 6u);
}

TEST(BoardFinder, Empty_Angle_None) {
	runTest("empty_angle_none", 3u);
}

TEST(BoardFinder, Empty_Angle_Small) {
	runTest("empty_angle_small", 3u);
}

// TODO: Test the two games. These do not have json files yet.

} // namespace gtest
} // namespace tengen::vision::core
