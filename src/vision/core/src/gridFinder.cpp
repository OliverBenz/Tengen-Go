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
#include <tuple>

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

//! Pixels of the grid lines in the warped image.
static cv::Mat detectLines(const cv::Mat& imageB0, DebugVisualizer* debugger) {
	static constexpr int LINE_WIDTH = 15; //!< Pixels in B_0. Wider than a magnified grid line, narrower than a stone.

	cv::Mat gray;
	cv::Mat blur;
	cv::Mat darkLines;
	cv::Mat lines;
	cv::cvtColor(internal::enhanceWarpContrast(imageB0), gray, cv::COLOR_BGR2GRAY); // Greyscale
	if (debugger) {
		debugger->add("Grayscale", gray);
	}

	cv::GaussianBlur(gray, blur, cv::Size(9, 9), 1.5); // Blur to reduce noise
	if (debugger) {
		debugger->add("Gaussian Blur", blur);
	}

	// What is darker than its surroundings and narrower than the kernel, whatever the light. Fixed Canny thresholds lost
	// the soft lines of a small board magnified into B_0.
	cv::morphologyEx(blur, darkLines, cv::MORPH_BLACKHAT, cv::getStructuringElement(cv::MORPH_RECT, {LINE_WIDTH, LINE_WIDTH}));
	cv::threshold(darkLines, lines, 0.0, 255.0, cv::THRESH_BINARY | cv::THRESH_OTSU);
	if (debugger) {
		debugger->add("Dark Lines", lines);
	}

	cv::dilate(lines, lines, cv::Mat(), cv::Point(-1, -1), 1); // Close small gaps
	if (debugger) {
		debugger->add("Dilate Lines", lines);
	}
	return lines;
}

//! Find the roughly horizontal and vertical line segments in the line pixels.
static LineSegments findLineSegments(const cv::Mat& linePixels) {
	std::vector<cv::Vec4i> lines;
	cv::HoughLinesP(linePixels, lines,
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

//! Vanishing point of a family of roughly parallel segments, homogeneous in coordinates normalised to the image centre and
//! half side. Least squares on the line equations, refitted on the segments that point at it, so clutter drops out.
static std::optional<cv::Vec3d> vanishingPoint(const std::vector<cv::Vec4i>& segments, const cv::Size size) {
	static constexpr std::size_t MIN_SEGMENTS = 4u;
	static constexpr int REFITS               = 2;
	static constexpr double MAX_SIN_ANGLE     = 0.026; //!< Sine of 1.5°, the largest angle of a used segment off the vanishing point.

	struct Line {
		cv::Vec3d equation;    //!< a x + b y + c = 0 with (a, b) of unit length.
		cv::Point2d middle;    //!< Midpoint of the segment.
		cv::Point2d direction; //!< Unit direction of the segment.
		double length;
	};

	const double centre = 0.5 * size.width;
	const double scale  = 0.5 * size.width;
	std::vector<Line> lines;
	lines.reserve(segments.size());
	for (const auto& segment: segments) {
		const cv::Point2d p((segment[0] - centre) / scale, (segment[1] - centre) / scale);
		const cv::Point2d q((segment[2] - centre) / scale, (segment[3] - centre) / scale);
		const double length = cv::norm(q - p);
		if (length > 0.0) {
			const cv::Vec3d equation = cv::Vec3d(p.x, p.y, 1.0).cross(cv::Vec3d(q.x, q.y, 1.0));
			lines.push_back({equation / std::hypot(equation[0], equation[1]), 0.5 * (p + q), (q - p) / length, length});
		}
	}

	std::vector<bool> used(lines.size(), true);
	cv::Vec3d point;
	for (int fit = 0; fit <= REFITS; ++fit) {
		cv::Matx33d scatter   = cv::Matx33d::zeros();
		std::size_t usedCount = 0u;
		for (std::size_t i = 0; i < lines.size(); ++i) {
			if (used[i]) {
				scatter += lines[i].length * (lines[i].equation * lines[i].equation.t());
				++usedCount;
			}
		}
		if (usedCount < MIN_SEGMENTS) {
			return std::nullopt;
		}

		// The point closest to all lines: the eigenvector of the smallest eigenvalue (sorted descending).
		cv::Mat eigenvalues;
		cv::Mat eigenvectors;
		cv::eigen(cv::Mat(scatter), eigenvalues, eigenvectors);
		point = cv::Vec3d(eigenvectors.at<double>(2, 0), eigenvectors.at<double>(2, 1), eigenvectors.at<double>(2, 2));

		const bool atInfinity = std::abs(point[2]) < 1e-9;
		for (std::size_t i = 0; i < lines.size(); ++i) {
			const cv::Point2d towards = atInfinity ? cv::Point2d(point[0], point[1]) : cv::Point2d(point[0] / point[2], point[1] / point[2]) - lines[i].middle;
			const double distance     = cv::norm(towards);
			used[i]                   = distance > 0.0 && std::abs(lines[i].direction.cross(towards)) / distance < MAX_SIN_ANGLE;
		}
	}
	return point;
}

//! Homography that turns both line families axis-parallel again, undoing the perspective error of a sloppy quad.
//! Without it, grid lines slant in B_0 and blur into each other. Empty if the vanishing points are not reliable.
static cv::Mat rectification(const LineSegments& segments, const cv::Size size) {
	static constexpr double REFERENCE = 0.8; //!< Half side of the reference square, normalised.
	static constexpr double MAX_SHIFT = 0.2; //!< Largest plausible move of a reference corner, as a share of the image side.

	const auto vertical   = vanishingPoint(segments.vertical, size);
	const auto horizontal = vanishingPoint(segments.horizontal, size);
	if (!vertical || !horizontal) {
		return {};
	}

	// A quad whose sides lie on lines through the vanishing points, mapped onto the reference square: every line through
	// a vanishing point then ends up parallel to the square's sides.
	const auto through    = [](const cv::Vec3d& vanishing, const double x, const double y) { return vanishing.cross(cv::Vec3d(x, y, 1.0)); };
	const cv::Vec3d left  = through(*vertical, -REFERENCE, 0.0);
	const cv::Vec3d right = through(*vertical, REFERENCE, 0.0);
	const cv::Vec3d top   = through(*horizontal, 0.0, -REFERENCE);
	const cv::Vec3d below = through(*horizontal, 0.0, REFERENCE);

	const double centre = 0.5 * size.width;
	const double scale  = 0.5 * size.width;
	const auto toImage  = [&](const double x, const double y) { return cv::Point2f(static_cast<float>(centre + scale * x), static_cast<float>(centre + scale * y)); };

	std::vector<cv::Point2f> quad;
	std::vector<cv::Point2f> square;
	for (const auto& [sideA, sideB, x, y]: {std::tuple{left, top, -REFERENCE, -REFERENCE}, std::tuple{right, top, REFERENCE, -REFERENCE},
	                                        std::tuple{right, below, REFERENCE, REFERENCE}, std::tuple{left, below, -REFERENCE, REFERENCE}}) {
		const cv::Vec3d corner = sideA.cross(sideB);
		if (std::abs(corner[2]) < 1e-12) {
			return {};
		}
		quad.push_back(toImage(corner[0] / corner[2], corner[1] / corner[2]));
		square.push_back(toImage(x, y));
		if (cv::norm(quad.back() - square.back()) > MAX_SHIFT * size.width) {
			return {};
		}
	}
	return cv::getPerspectiveTransform(quad, square);
}

//! \p input re-warped so both line families of its \p segments are axis-parallel. \p input itself if that is not reliable.
static WarpResult rectified(const WarpResult& input, const LineSegments& segments) {
	const cv::Mat R = rectification(segments, input.imageB0.size());
	if (R.empty()) {
		return input;
	}

	WarpResult result{.imageB0 = {}, .H0 = R * input.H0, .contourCorners = input.contourCorners};
	cv::warpPerspective(input.imageB0, result.imageB0, R, input.imageB0.size());
	return result;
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

//! Share of the \p crossing lines whose pixels run through the middle half of the gap [from, to] between two candidates.
//! Inside the grid the crossing lines run through every gap, between the outermost line and the board edge they do not.
//! \note See [Hirsimäki 2005] §3.3.
static double gapSupport(const cv::Mat& linePixels, const double from, const double to, const std::vector<double>& crossing, const bool gapAlongX) {
	static constexpr int HALF_WIDTH = 2; //!< Pixels a crossing line may lie off its position.

	const double quarter = 0.25 * (to - from);
	const int start      = static_cast<int>(std::lround(from + quarter));
	const int length     = static_cast<int>(std::lround(to - quarter)) - start + 1;

	double supportSum = 0.0;
	for (const double line: crossing) {
		const int across     = static_cast<int>(std::lround(line)) - HALF_WIDTH;
		const cv::Rect band  = gapAlongX ? cv::Rect(start, across, length, 2 * HALF_WIDTH + 1) : cv::Rect(across, start, 2 * HALF_WIDTH + 1, length);
		const cv::Mat inside = linePixels(band & cv::Rect(cv::Point(0, 0), linePixels.size()));
		if (inside.empty()) {
			continue;
		}

		cv::Mat hits; // Per position along the gap: is the line there?
		cv::reduce(inside, hits, gapAlongX ? 0 : 1, cv::REDUCE_MAX);
		supportSum += static_cast<double>(cv::countNonZero(hits)) / static_cast<double>(length);
	}
	return crossing.empty() ? 0.0 : supportSum / static_cast<double>(crossing.size());
}

//! The longest run of \p centers whose gaps the \p crossing lines run through: the grid, without board edge or table edges.
static std::vector<double> trimmedToGrid(const std::vector<double>& centers, const std::vector<double>& crossing, const cv::Mat& linePixels, const bool centersAreX) {
	static constexpr double SUPPORTED = 0.5; //!< Share of the best gap's support a gap needs to lie inside the grid.
	if (centers.size() < 2u) {
		return centers;
	}

	std::vector<double> support;
	support.reserve(centers.size() - 1u);
	for (std::size_t i = 0; i + 1 < centers.size(); ++i) {
		support.push_back(gapSupport(linePixels, centers[i], centers[i + 1], crossing, centersAreX));
	}
	const double threshold = SUPPORTED * *std::ranges::max_element(support);

	std::size_t bestFirst = 0u;
	std::size_t bestGaps  = 0u;
	for (std::size_t first = 0u; first < support.size();) {
		std::size_t last = first;
		while (last < support.size() && support[last] >= threshold) {
			++last;
		}
		if (last - first > bestGaps) {
			bestFirst = first;
			bestGaps  = last - first;
		}
		first = last + 1u;
	}

	const auto runBegin = centers.begin() + static_cast<std::ptrdiff_t>(bestFirst);
	return {runBegin, runBegin + static_cast<std::ptrdiff_t>(bestGaps) + 1};
}

//! Turn the line candidates into a proper grid. Nullopt if no valid grid was found.
//! \param quadSize Size of the quad in B_0, the expected extent of the grid.
static std::optional<GridLines> fitGrid(const GridLines& candidates, const cv::Size quadSize) {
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
		const bool validated                        = findGrid(candidates.vertical, candidates.horizontal, vGridTest, hGridTest, validationNs, static_cast<double>(quadSize.width),
		                                                       static_cast<double>(quadSize.height));
		if (!validated) {
			std::cerr << "DEBUG: Could not validate the detected grid with the second algorithm for N=" << Nv << ".\n";
		} else if (vGridTest.size() != hGridTest.size() || vGridTest.size() != Nv || hGridTest.size() != Nh) {
			std::cerr << "DEBUG: Validation grid size mismatch. directN=" << Nv << " validatedN=" << vGridTest.size() << ".\n";
		}
#endif
	} else {
		DEBUG_LOG("Could not detect the board size trivially. Performing further steps.");

		if (!findGrid(candidates.vertical, candidates.horizontal, grid.vertical, grid.horizontal, static_cast<double>(quadSize.width),
		              static_cast<double>(quadSize.height))) {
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

	// 1. Straighten B_0. A sloppy quad leaves the grid lines slanting, so they would blur into each other below.
	const WarpResult board = rectified(input, findLineSegments(detectLines(input.imageB0, nullptr)));
	if (debugger) {
		debugger->add("Rectified", board.imageB0);
	}

	// 2. Line candidates. Close together lines are merged and only the run the crossing lines run through is kept.
	const cv::Mat linePixels    = detectLines(board.imageB0, debugger);
	const LineSegments segments = findLineSegments(linePixels);
	const GridLines merged{.vertical = mergeSegments(segments.vertical, true), .horizontal = mergeSegments(segments.horizontal, false)};
	const GridLines candidates{.vertical   = trimmedToGrid(merged.vertical, merged.horizontal, linePixels, /*centersAreX=*/true),
	                           .horizontal = trimmedToGrid(merged.horizontal, merged.vertical, linePixels, /*centersAreX=*/false)};
	if (debugger) {
		debugger->add("Grid Candidates", debugging::drawLines(board.imageB0, candidates.vertical, candidates.horizontal));
	}

	// 3. Grid candidates to proper grid.
	const int margins   = static_cast<int>(2.f * internal::WARP_MARGIN);
	const cv::Size quad = board.imageB0.size() - cv::Size(margins, margins);
	const auto grid     = fitGrid(candidates, quad);
	if (!grid) {
		return {};
	}

	// 4. Refined homography and the intersections in the refined image.
	const cv::Mat H0_inv                                = board.H0.inv();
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
