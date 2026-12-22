#include "vision/core/gridFinder.hpp"

#include "vision/core/boardFinder.hpp"

#include "boardFinderInternal.hpp"
#include "gridLatticeFinder.hpp"
#include "statistics.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <optional>

#if defined(VISION_DEBUG_LOGGING) && defined(VISION_LOG_GRIDFINDER)
#define DEBUG_LOG(x) std::cout << x;
#else
#define DEBUG_LOG(x) ((void)0);
#endif

namespace tengen::vision::core {
namespace debugging {

//! Draw lines onto an image.
static cv::Mat drawLines(const cv::Mat& image, const std::vector<double>& vertical, const std::vector<double>& horizontal) {
	cv::Mat drawnLines = image.clone(); // Use warped image ideally

	for (const double x: vertical) {
		const int xi = static_cast<int>(std::lround(x));
		cv::line(drawnLines, cv::Point(xi, 0), cv::Point(xi, drawnLines.rows - 1), cv::Scalar(255, 0, 0), 3);
	}

	// Draw clustered horizontal grid lines (thick yellow)
	for (const double y: horizontal) {
		const int yi = static_cast<int>(std::lround(y));
		cv::line(drawnLines, cv::Point(0, yi), cv::Point(drawnLines.cols - 1, yi), cv::Scalar(100, 0, 150), 3);
	}
	return drawnLines;
}

} // namespace debugging

namespace {

struct Line1D {
	double pos;    // x for vertical, y for horizontal
	double weight; // e.g. segment length
};

} // namespace

static bool isValidBoardSize(std::size_t n) {
	return n == 9u || n == 13u || n == 19u;
}

static std::vector<double> clusterWeighted1D(std::vector<Line1D> values, double eps) {
	if (values.empty()) {
		return {};
	};

	// Sort lines by position
	std::ranges::sort(values, [](const Line1D& a, const Line1D& b) { return a.pos < b.pos; });

	std::vector<double> centers;
	double wSum = values[0].weight;
	double pSum = values[0].pos * values[0].weight;
	for (size_t i = 1; i < values.size(); ++i) {
		if (std::abs(values[i].pos - values[i - 1].pos) <= eps) {
			wSum += values[i].weight;
			pSum += values[i].pos * values[i].weight;
		} else {
			centers.push_back(pSum / wSum);
			wSum = values[i].weight;
			pSum = values[i].pos * values[i].weight;
		}
	}
	centers.push_back(pSum / wSum);

	return centers;
}

static double computeMedianSpacing(const std::vector<double>& grid) {
	if (grid.size() < 2u) {
		return 0.0;
	}

	std::vector<double> diffs;
	diffs.reserve(grid.size() - 1);
	for (size_t i = 1; i < grid.size(); ++i) {
		diffs.push_back(grid[i] - grid[i - 1]);
	}

	return median(diffs);
}

static constexpr int kOutputImageSize = 1000;

namespace {

//! Line segments found in the warped image, split by direction.
struct LineSegments {
	std::vector<cv::Vec4i> vertical;
	std::vector<cv::Vec4i> horizontal;
};

//! Grid line positions: x of the vertical lines, y of the horizontal lines.
struct GridLines {
	std::vector<double> vertical;
	std::vector<double> horizontal;
};

} // namespace

//! Edges of the grid lines in the warped image.
static cv::Mat detectEdges(const cv::Mat& imageB0, DebugVisualizer* debugger) {
	cv::Mat gray;
	cv::Mat blur;
	cv::Mat edges;
	cv::cvtColor(internal::enhanceWarpContrast(imageB0), gray, cv::COLOR_BGR2GRAY); // Greyscale
	if (debugger) {
		debugger->add("Grayscale", gray);
	}

	cv::GaussianBlur(gray, blur, cv::Size(9, 9), 1.5); // Blur to reduce noise
	if (debugger) {
		debugger->add("Gaussian Blur", blur);
	}

	cv::Canny(blur, edges, 50, 120); // Edge detection
	if (debugger) {
		debugger->add("Canny Edge", edges);
	}

	cv::dilate(edges, edges, cv::Mat(), cv::Point(-1, -1), 1); // Cleanup detected edges
	if (debugger) {
		debugger->add("Dilate Canny", edges);
	}
	return edges;
}

//! Find the roughly horizontal and vertical line segments in the edge image.
static LineSegments findLineSegments(const cv::Mat& edges) {
	std::vector<cv::Vec4i> lines;
	cv::HoughLinesP(edges, lines,
	                1,                       // rho resolution
	                std::numbers::pi / 180., // theta resolution
	                80,                      // threshold (votes)
	                100,                     // minLineLength
	                20                       // maxLineGap
	);

	LineSegments segments;
	for (const auto& l: lines) {
		const float dx = static_cast<float>(l[2] - l[0]);
		const float dy = static_cast<float>(l[3] - l[1]);

		float angle = std::atan2(dy, dx) * 180.0f / std::numbers::pi_v<float>;

		// Normalize angle to [-90, 90]
		while (angle < -90) {
			angle += 180;
		}
		while (angle > 90) {
			angle -= 180;
		}

		if (std::abs(angle) < 15) {
			segments.horizontal.push_back(l);
		} else if (std::abs(angle) > 75) {
			segments.vertical.push_back(l);
		}
	}
	DEBUG_LOG("Vertical lines: " << segments.vertical.size() << "\n Horizontal lines: " << segments.horizontal.size());
	return segments;
}

//! Merge the segments of one direction into line positions. One grid line has a finite thickness and is detected as many segments.
static std::vector<double> mergeSegments(const std::vector<cv::Vec4i>& segments, const bool vertical) {
	const auto segLen = [](const cv::Vec4i& l) {
		const double dx = l[2] - l[0];
		const double dy = l[3] - l[1];
		return std::sqrt(dx * dx + dy * dy);
	};

	std::vector<Line1D> lines;
	lines.reserve(segments.size());
	for (const auto& l: segments) {
		const double position = vertical ? 0.5 * (l[0] + l[2]) : 0.5 * (l[1] + l[3]);
		lines.push_back({position, segLen(l)});
	}

	const double mergeEps = 15.0; //!< In pixels
	return clusterWeighted1D(lines, mergeEps);
}

//! Drop the physical board border from the line positions of one direction.
//! A true grid line is crossed by many orthogonal line segments, while the physical board border is not.
static void pruneBorderArtifacts(std::vector<double>& centers, const std::vector<cv::Vec4i>& orthSegments, const bool centersAreX) {
	const double coverTol = 8.0;
	std::vector<int> counts(centers.size(), 0);
	for (std::size_t i = 0; i < centers.size(); ++i) {
		const double c = centers[i];
		int cnt        = 0;
		for (const auto& s: orthSegments) {
			const double a  = centersAreX ? static_cast<double>(s[0]) : static_cast<double>(s[1]);
			const double b  = centersAreX ? static_cast<double>(s[2]) : static_cast<double>(s[3]);
			const double mn = std::min(a, b) - coverTol;
			const double mx = std::max(a, b) + coverTol;
			if (c >= mn && c <= mx) {
				++cnt;
			}
		}
		counts[i] = cnt;
	}

	if (centers.size() < 3) {
		return;
	}
	const int maxCount = *std::ranges::max_element(counts);
	if (maxCount <= 0) {
		return;
	}

	// Only prune obvious low-coverage artifacts at the edges.
	const int thresh = std::max(1, static_cast<int>(std::lround(0.15 * static_cast<double>(maxCount))));

	std::vector<double> pruned;
	pruned.reserve(centers.size());
	for (std::size_t i = 0; i < centers.size(); ++i) {
		const bool isEdge = (i == 0u) || (i + 1u == centers.size());
		if (isEdge && counts[i] < thresh) {
			continue;
		}
		pruned.push_back(centers[i]);
	}

	// Only accept pruning if we still have a plausible board dimension.
	if (pruned.size() >= 9u) {
		centers.swap(pruned);
	}
}

//! Turn the line candidates into a proper grid. Nullopt if no valid grid was found.
static std::optional<GridLines> fitGrid(const GridLines& candidates, const cv::Size imageSize) {
	const auto Nv = candidates.vertical.size();
	const auto Nh = candidates.horizontal.size();
	DEBUG_LOG("Unique vertical candidates: " << Nv);
	DEBUG_LOG("Unique horizontal candidates: " << Nh);

	// Check if grid found. Else try with another algorithm.
	GridLines grid;
	if (Nv == Nh && (Nv == 9 || Nv == 13 || Nv == 19)) {
		DEBUG_LOG("Board size determined directly: " << Nv);
		grid = candidates;

#ifndef NDEBUG
		// Debug: Verify if the grid is found with a second algorithm.
		std::vector<double> vGridTest{};
		std::vector<double> hGridTest{};
		const std::vector<std::size_t> validationNs = {Nv};
		const bool validated                        = findGrid(candidates.vertical, candidates.horizontal, vGridTest, hGridTest, validationNs, static_cast<double>(imageSize.width),
		                                                       static_cast<double>(imageSize.height));
		if (!validated) {
			std::cerr << "DEBUG: Could not validate the detected grid with the second algorithm for N=" << Nv << ".\n";
		} else if (vGridTest.size() != hGridTest.size() || vGridTest.size() != Nv || hGridTest.size() != Nh) {
			std::cerr << "DEBUG: Validation grid size mismatch. directN=" << Nv << " validatedN=" << vGridTest.size() << ".\n";
		}
#endif
	} else {
		DEBUG_LOG("Could not detect the board size trivially. Performing further steps.");

		if (!findGrid(candidates.vertical, candidates.horizontal, grid.vertical, grid.horizontal, static_cast<double>(imageSize.width),
		              static_cast<double>(imageSize.height))) {
			std::cerr << "Could not detect a valid grid. Stopping!\n";
			return std::nullopt;
		}
	}

	if (grid.vertical.size() != grid.horizontal.size() || !isValidBoardSize(grid.vertical.size())) {
		std::cerr << "Invalid grid size after fitting.\n";
		return std::nullopt;
	}
	return grid;
}

//! Homography from the original image onto the output image, cropped to the grid plus half a stone at every edge.
static cv::Mat refinedHomography(const GridLines& grid, const cv::Mat& H0_inv) {
	const double spacingX = computeMedianSpacing(grid.vertical);
	const double spacingY = computeMedianSpacing(grid.horizontal);
	const double spacing  = 0.5 * (spacingX + spacingY); //!< Spacing between grid lines.

	const double stoneBuffer = 0.5 * spacing; // NOTE: Could adjust 0.5 to account for imperfect placement.

	const float xmin = static_cast<float>(grid.vertical.front() - stoneBuffer);
	const float xmax = static_cast<float>(grid.vertical.back() + stoneBuffer);
	const float ymin = static_cast<float>(grid.horizontal.front() - stoneBuffer);
	const float ymax = static_cast<float>(grid.horizontal.back() + stoneBuffer);

	// Determine the refined board bounds in the original image.
	const std::vector<cv::Point2f> boardB0 = {{xmin, ymin}, {xmax, ymin}, {xmax, ymax}, {xmin, ymax}}; //!< Board coordinate in the B_0 space

	// Invert the previous warping so we can apply our new warp on the original image.
	std::vector<cv::Point2f> boardIB; //!< Board coordinates in the I_B space
	cv::perspectiveTransform(boardB0, boardIB, H0_inv);

	// Output range
	const std::vector<cv::Point2f> boardB = {{0.f, 0.f},
	                                         {static_cast<float>(kOutputImageSize) - 1.f, 0.f},
	                                         {static_cast<float>(kOutputImageSize) - 1.f, static_cast<float>(kOutputImageSize) - 1.f},
	                                         {0.f, static_cast<float>(kOutputImageSize) - 1.f}}; //!< Board coordinates in the B space

	return cv::getPerspectiveTransform(boardIB, boardB); //!< H: I_B \to B
}

//! Grid intersections in the output image, column by column.
static std::vector<cv::Point2f> refinedIntersections(const GridLines& grid, const cv::Mat& H0_inv, const cv::Mat& H) {
	std::vector<cv::Point2f> intersectionsWarped;
	intersectionsWarped.reserve(grid.vertical.size() * grid.horizontal.size());

	for (const double x: grid.vertical) {
		for (const double y: grid.horizontal) {
			intersectionsWarped.emplace_back(static_cast<float>(x), static_cast<float>(y));
		}
	}

	// Warp back to Original
	std::vector<cv::Point2f> intersectionsOriginal;
	cv::perspectiveTransform(intersectionsWarped, intersectionsOriginal, H0_inv);

	// Map to refined image
	std::vector<cv::Point2f> intersectionsRefined;
	cv::perspectiveTransform(intersectionsOriginal, intersectionsRefined, H);
	return intersectionsRefined;
}

//! Median distance between adjacent intersections of an N x N grid. 0 if there is none.
static double intersectionSpacing(const std::vector<cv::Point2f>& intersections, const std::size_t N) {
	std::vector<double> spacingSamples;
	if (N >= 2 && intersections.size() == N * N) {
		spacingSamples.reserve(2 * N * (N - 1));

		for (std::size_t x = 0; x < N; ++x) {
			for (std::size_t y = 0; y + 1 < N; ++y) {
				const double d = cv::norm(intersections[x * N + (y + 1)] - intersections[x * N + y]);
				if (std::isfinite(d) && d > 0.0) {
					spacingSamples.push_back(d);
				}
			}
		}
		for (std::size_t x = 0; x + 1 < N; ++x) {
			for (std::size_t y = 0; y < N; ++y) {
				const double d = cv::norm(intersections[(x + 1) * N + y] - intersections[x * N + y]);
				if (std::isfinite(d) && d > 0.0) {
					spacingSamples.push_back(d);
				}
			}
		}
	}

	return spacingSamples.empty() ? 0.0 : median(spacingSamples);
}

//! Analyse a warped Go board image and compute the refined board geometry.
//! \note The border of the image is the outermost grid line + tolerance for the edge stones.
//! \note Variable and space name terminology defined in the README.
BoardGeometry analyseGeometry(const WarpResult& input, DebugVisualizer* debugger) {
	if (input.imageB0.empty() || input.H0.empty()) {
		std::cerr << "Invalid warp result for geometry analysis.\n";
		return {};
	}

	if (debugger) {
		debugger->beginStage("Analyse Geometry");
		debugger->add("Input", input.imageB0);
	}

	// TODO: Properly rotate at some point. Roughly rotate in warpToBoard() and fine rotate here.

	// 1. Line candidates. Close together lines are merged, but they are not necessarily our grid yet.
	const cv::Mat edges         = detectEdges(input.imageB0, debugger);
	const LineSegments segments = findLineSegments(edges);
	GridLines candidates{.vertical = mergeSegments(segments.vertical, true), .horizontal = mergeSegments(segments.horizontal, false)};
	pruneBorderArtifacts(candidates.vertical, segments.horizontal, /*centersAreX=*/true);
	pruneBorderArtifacts(candidates.horizontal, segments.vertical, /*centersAreX=*/false);
	if (debugger) {
		debugger->add("Grid Candidates", debugging::drawLines(input.imageB0, candidates.vertical, candidates.horizontal));
	}

	// 2. Grid candidates to proper grid.
	const auto grid = fitGrid(candidates, input.imageB0.size());
	if (!grid) {
		return {};
	}

	// 3. Refined homography and the intersections in the refined image.
	const cv::Mat H0_inv                                = input.H0.inv();
	const cv::Mat H                                     = refinedHomography(*grid, H0_inv);
	const std::vector<cv::Point2f> intersectionsRefined = refinedIntersections(*grid, H0_inv, H);
	const auto N                                        = grid->vertical.size(); //!< Board size (9,13,19).

	// TODO: Rotate nicely horizontally

	if (debugger) {
		debugger->endStage();
	}

	BoardGeometry result{H, intersectionsRefined, intersectionSpacing(intersectionsRefined, N), static_cast<unsigned>(N)};
	assert(!result.H.empty());
	assert(result.intersections.size() == static_cast<std::size_t>(N) * static_cast<std::size_t>(N));

	return result;
}

RectifiedBoard transformImage(const cv::Mat& originalImg, const BoardGeometry& geometry, DebugVisualizer* debugger) {
	RectifiedBoard result{};
	result.geometry = geometry;

	if (originalImg.empty() || geometry.H.empty()) {
		std::cerr << "Invalid input for image transformation.\n";
		return result;
	}

	if (debugger) {
		debugger->beginStage("Transform Image");
		debugger->add("Input", originalImg);
	}

	cv::warpPerspective(originalImg, result.imageB, geometry.H, cv::Size(kOutputImageSize, kOutputImageSize));
	if (debugger) {
		debugger->add("Warp Image", result.imageB);
		if (!geometry.intersections.empty()) {
			cv::Mat vis = result.imageB.clone();
			for (const auto& p: geometry.intersections) {
				cv::circle(vis, p, 4, cv::Scalar(255, 0, 0), -1);
			}
			debugger->add("Intersections Ref.", vis);
		}
		debugger->endStage();
	}

	return result;
}


bool isValidGeometry(const BoardGeometry& g) {
	const bool validH         = !g.H.empty(); // TODO: Other checks?
	const bool validBoardSize = g.boardSize == 9 || g.boardSize == 13 || g.boardSize == 19;
	const bool validIntersect = g.intersections.size() == std::size_t{g.boardSize} * g.boardSize; // TODO: Check approx x,y alignment etc.
	const bool validSpacing   = true;                                                             // TODO:

	return validH && validBoardSize && validIntersect && validSpacing;
}

bool isValidRectifiedBoard(const RectifiedBoard& board) {
	return !board.imageB.empty() && isValidGeometry(board.geometry);
}


} // namespace tengen::vision::core
