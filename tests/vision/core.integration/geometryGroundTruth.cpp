#include "geometryGroundTruth.hpp"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>

namespace tengen::vision::core {
namespace gtest {

static std::array<cv::Point2f, 4> parsePoints(const nlohmann::json& array) {
	assert(array.size() == 4); // Malformed json data. Invalid test.

	std::size_t id = 0u;
	std::array<cv::Point2f, 4> points{};
	for (const auto& p: array) {
		points[id] = {p.at(0).get<float>(), p.at(1).get<float>()};
		++id;
	}
	return points;
}

//! Permutation of \p actual minimizing the total matching distance to \p expected.
static std::array<std::size_t, 4> bestMatchPermutation(const std::array<cv::Point2f, 4>& expected, const std::array<cv::Point2f, 4>& actual) {
	std::array<std::size_t, 4> perm{};
	std::ranges::iota(perm, std::size_t{0});

	std::array<std::size_t, 4> bestPerm = perm;
	double bestCost                     = std::numeric_limits<double>::max();
	do {
		double cost = 0.0;
		for (std::size_t i = 0; i < expected.size(); ++i) {
			cost += cv::norm(expected[i] - actual[perm[i]]);
		}
		if (cost < bestCost) {
			bestCost = cost;
			bestPerm = perm;
		}
	} while (std::ranges::next_permutation(perm).found);

	return bestPerm;
}

GeometryGroundTruth GeometryGroundTruth::loadFromFile(const std::filesystem::path& jsonPath) {
	GeometryGroundTruth geometry{};

	std::ifstream file(jsonPath);
	if (!file.is_open()) {

		std::cerr << "Failed to open json file: " << jsonPath.string();
		return {};
	}

	const nlohmann::json j = nlohmann::json::parse(file, nullptr, false);
	EXPECT_FALSE(j.is_discarded()) << "Invalid JSON: " << jsonPath.string();

	geometry.boardSize    = j.value("boardSize", 0u);
	geometry.boardCorners = parsePoints(j.at("boardCorners"));
	geometry.gridCorners  = parsePoints(j.at("gridCorners"));
	return geometry;
}

bool pointSetsMatch(const std::array<cv::Point2f, 4>& expected, const std::array<cv::Point2f, 4>& actual, float tolerance) {
	const std::array<std::size_t, 4> bestPerm = bestMatchPermutation(expected, actual);

	bool match = true;
	for (std::size_t i = 0; i < expected.size(); ++i) {
		const double distance = cv::norm(expected[i] - actual[bestPerm[i]]);
		match &= distance <= static_cast<double>(tolerance);
	}
	return match;
}

//! Grid spacing in image pixels: the shortest distance between two labelled grid corners, divided by the lines between them.
static float gridSpacing(const GeometryGroundTruth& geometry) {
	const std::array<cv::Point2f, 4>& corners = geometry.gridCorners;

	float shortest = std::numeric_limits<float>::max();
	for (std::size_t a = 0; a < corners.size(); ++a) {
		for (std::size_t b = a + 1; b < corners.size(); ++b) {
			shortest = std::min(shortest, static_cast<float>(cv::norm(corners[a] - corners[b])));
		}
	}
	return shortest / static_cast<float>(geometry.boardSize - 1u);
}

bool cornersMatchGrid(const std::array<cv::Point2f, 4>& corners, const GeometryGroundTruth& geometry) {
	static constexpr float ON_INTERSECTION = 0.2f; //!< Corner deviation in spacings below which it lies on its labelled intersection.
	return pointSetsMatch(geometry.gridCorners, corners, ON_INTERSECTION * gridSpacing(geometry));
}


//! The labelled grid corners mapped into the refined board space of \p H.
static std::array<cv::Point2f, 4> warpedGridCorners(const GeometryGroundTruth& geometry, const cv::Mat& H) {
	// perspectiveTransform() needs a resizable point container; a fixed-size std::array as input trips an
	// OpenCV 5.0 assertion (NAryMatIterator size check) when it allocates the output.
	const std::vector<cv::Point2f> gridCorners(geometry.gridCorners.begin(), geometry.gridCorners.end());
	std::vector<cv::Point2f> warpedCorners;
	cv::perspectiveTransform(gridCorners, warpedCorners, H);
	return {warpedCorners[0], warpedCorners[1], warpedCorners[2], warpedCorners[3]};
}

void verifyBoardGeometry(const BoardGeometry& result, const GeometryGroundTruth& geometry, const float pointDeviationPercentage) {
	static constexpr float ON_GRID_LINE = 0.2f; //!< Corner deviation in spacings below which it lies on the labelled grid line.

	EXPECT_EQ(result.boardSize, geometry.boardSize);
	ASSERT_EQ(result.intersections.size(), std::size_t{result.boardSize} * result.boardSize);

	const std::array<cv::Point2f, 4> labelledCorners = warpedGridCorners(geometry, result.H);
	const double spacing                             = static_cast<double>(minimumCornerPointDistance(labelledCorners)) / static_cast<double>(geometry.boardSize - 1);
	EXPECT_NEAR(result.spacing, spacing, static_cast<double>(pointDeviationPercentage) * spacing);

	// A grid shifted by whole lines keeps its spacing, so the outermost intersections must sit on the labelled corners.
	const std::size_t N                              = result.boardSize;
	const std::vector<cv::Point2f>& intersections    = result.intersections;
	const std::array<cv::Point2f, 4> detectedCorners = {intersections[0], intersections[N - 1], intersections[(N - 1) * N], intersections[N * N - 1]};
	EXPECT_TRUE(pointSetsMatch(labelledCorners, detectedCorners, ON_GRID_LINE * static_cast<float>(spacing)))
	        << "Detected grid is shifted against the labelled grid corners";
}

void verifyRectifiedBoard(const RectifiedBoard& board, const GeometryGroundTruth& geometry) {
	verifyBoardGeometry(board.geometry, geometry);

	// The image ends half a spacing around the grid, so stones on its edge show in full.
	ASSERT_FALSE(board.geometry.intersections.empty());
	const double spacing = board.geometry.spacing;
	EXPECT_NEAR(board.geometry.intersections.front().x, 0.5 * spacing, 0.1 * spacing);
	EXPECT_NEAR(board.geometry.intersections.front().y, 0.5 * spacing, 0.1 * spacing);
}

//! Min-dimension of the axis-aligned bounding box of 4 points, in image-space pixels.
float minimumCornerPointDistance(const std::array<cv::Point2f, 4>& points) {
	float minX = points[0].x;
	float maxX = points[0].x;
	float minY = points[0].y;
	float maxY = points[0].y;
	for (const auto& p: points) {
		minX = std::min(minX, p.x);
		maxX = std::max(maxX, p.x);
		minY = std::min(minY, p.y);
		maxY = std::max(maxY, p.y);
	}
	return std::min(maxX - minX, maxY - minY);
}


} // namespace gtest
} // namespace tengen::vision::core
