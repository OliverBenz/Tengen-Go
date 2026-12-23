#include "vision/core/stoneFinder.hpp"

#include "geometryGroundTruth.hpp"
#include "testDataHelpers.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <gtest/gtest.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <utility>

// The stoneFinder tests only verify that, given an image of a go board, we can detect the stones lying on it.
// The board corners defined in the .json file next to each image are used to warp an ideal board image, the same way
// the gridFinder tests do. The stone detection therefore works on a perfect input and a failure here is a stone
// detection problem rather than a board or grid detection problem.
// These test sets require a triple: (<image>.jpeg, <image>.json, <layout>.txt) as documented in resource/README.md.
namespace tengen::vision::core {
namespace gtest {

static constexpr float TOLERANCE_FRACTION = 0.1f; //!< Percentage of acceptable error relative to the contour bounding box.

//! Given an input image, prepares an ideal board image based on the defined board corners, then tests the stone detection with this prepared image.
static void runTest(const std::string& testSetName, unsigned imageCount) {
	const auto TEST_PATH = std::filesystem::path(PATH_TEST_IMG) / testSetName;

	// Get test images and ensure valid
	const auto images = getImagesInDirectory(TEST_PATH);
	ASSERT_EQ(images.size(), imageCount);
	ensureJsonExists(images);

	// Checks below are non-fatal so one bad image does not hide the results of the remaining ones.
	StoneClassifier classifier;
	for (const auto& imagePath: images) {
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
		const float boardTolerance         = TOLERANCE_FRACTION * minimumCornerPointDistance(geometry.boardCorners);

		// Warp the image onto the defined board corners to get an ideal boardFinder output.
		const WarpResult warpResult = warpToCorners(image, geometry.boardCorners);
		if (!pointSetsMatch(warpResult.contourCorners, geometry.boardCorners, boardTolerance)) {
			ADD_FAILURE() << "Ideal warp did not reproduce the labelled board corners for " << imagePath << "\n";
			continue;
		}

		// B) Start of the stone detection test
		const PipelineResult result = runPipeline(image, warpResult, classifier);
		if (!isValidPipelineResult(result)) {
			ADD_FAILURE() << "Stone detection produced no usable result for " << imagePath << "\n";
			continue;
		}

		// The detected stones are indexed by the detected grid, so a wrong board size makes the comparison meaningless.
		if (result.rectified.geometry.boardSize != geometry.boardSize) {
			ADD_FAILURE() << "Detected board size " << result.rectified.geometry.boardSize << " instead of " << geometry.boardSize << " for " << imagePath
			              << "\n";
			continue;
		}

		expectStonesMatchBoard(result.stoneStep.stones, loadExpectedBoard(imagePath), imagePath.string());
	}
}


//! The single stone lying on the board, or Empty if the board does not hold exactly one stone.
static StoneState singleStoneOf(const StoneResult& result) {
	const auto isStone = [](const StoneState state) { return state == StoneState::Black || state == StoneState::White; };

	const auto stone = std::ranges::find_if(result.stones, isStone);
	if (stone == result.stones.end() || std::any_of(std::next(stone), result.stones.end(), isStone)) {
		return StoneState::Empty;
	}
	return *stone;
}

//! The setup images are already top-down views, so fall back to the unchanged image if no board contour is found.
static WarpResult warpSetupImage(const cv::Mat& image) {
	WarpResult warpResult = warpToBoard(image);
	if (isValidBoard(warpResult)) {
		return warpResult;
	}
	return {image, cv::Mat::eye(3, 3, CV_64F), {}};
}


TEST(StoneFinder, Ideal_Empty_Angle_None) {
	runTest("empty_angle_none", 3u);
}

TEST(StoneFinder, Ideal_Empty_Angle_Small) {
	runTest("empty_angle_small", 3u);
}

TEST(StoneFinder, Ideal_Angled_Easy) {
	runTest("angled_easy", 6u);
}

TEST(StoneFinder, Ideal_Angled_Hard_Lighting) {
	runTest("angled_hard_lighting", 6u);
}

// TODO: The classifier misreads one point in angle_2, angle_4, angle_7 and angle_8: seen this flat, an empty point hides
//       behind the body of its white neighbour, and a black stone's highlight reads as white.
TEST(StoneFinder, DISABLED_Ideal_Angled_Hard) {
	runTest("angled_hard", 8u);
}

// The photo ends just left of the outermost line. What lies beyond it is no stone.
TEST(StoneFinder, BoardReachesFrameEdge_NoStones) {
	static constexpr double KEPT = 0.1; //!< Share of a line spacing still in the photo.

	const cv::Mat image = cv::imread((std::filesystem::path(PATH_TEST_IMG) / "empty_angle_none/size_19.jpeg").string());
	ASSERT_FALSE(image.empty());
	const WarpResult warp  = warpToBoard(image);
	BoardGeometry geometry = analyseGeometry(warp);
	ASSERT_TRUE(isValidGeometry(geometry));

	const Corners& corners = warp.contourCorners;
	const double spacing   = cv::norm(corners[1] - corners[0]) / (geometry.boardSize - 1u);
	const int cut          = static_cast<int>(static_cast<double>(std::ranges::min(corners, {}, &cv::Point2f::x).x) - KEPT * spacing);
	ASSERT_GT(cut, 0);
	const cv::Mat photo = image.colRange(cut, image.cols);
	geometry.H          = geometry.H * cv::Mat(cv::Matx33d(1.0, 0.0, cut, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)); // The same board in the cut photo.

	StoneClassifier classifier;
	const StoneResult result = analyseBoard(transformImage(photo, geometry), classifier);
	ASSERT_TRUE(result.success);
	EXPECT_TRUE(std::ranges::all_of(result.stones, [](const StoneState stone) { return stone == StoneState::Empty; }));
}

// The setup images show a single stone on an empty board and are used to set up the perception algorithm.
// We only check here that the gauge stone is detected. The more complex checks on these images are in the perception tests.
TEST(StoneFinder, Setup_SingleStone) {
	static constexpr std::array<std::pair<std::string_view, StoneState>, 11> CASES = {{
	        {"C2_1.png", StoneState::Black},
	        {"C2_2.png", StoneState::Black},
	        {"C2_3.png", StoneState::Black},
	        {"C2_4.png", StoneState::Black},
	        {"E3_1.png", StoneState::Black},
	        {"E3_2.png", StoneState::Black},
	        {"E3_4.png", StoneState::Black},
	        {"C2_1_white.png", StoneState::White},
	        {"C2_2_white.png", StoneState::White},
	        {"C2_3_white.png", StoneState::White},
	        {"C2_4_white.png", StoneState::White},
	}};

	StoneClassifier classifier;
	for (const auto& [fileName, expectedState]: CASES) {
		const auto imagePath = std::filesystem::path(PATH_TEST_IMG) / "setup" / std::string(fileName);

		const cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_COLOR);
		if (image.empty()) {
			ADD_FAILURE() << "Could not load " << imagePath << "\n";
			continue;
		}

		const PipelineResult result = runPipeline(image, warpSetupImage(image), classifier);
		if (!isValidPipelineResult(result)) {
			ADD_FAILURE() << "Stone detection produced no usable result for " << imagePath << "\n";
			continue;
		}

		EXPECT_EQ(singleStoneOf(result.stoneStep), expectedState) << imagePath;
	}
}

} // namespace gtest
} // namespace tengen::vision::core
