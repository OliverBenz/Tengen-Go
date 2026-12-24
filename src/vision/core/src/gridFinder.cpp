#include "vision/core/gridFinder.hpp"

#include "boardFinderInternal.hpp"
#include "boardLattice.hpp"

#include <algorithm>
#include <iostream>
#include <optional>
#include <utility>
#include <vector>

#include <opencv2/geometry.hpp>
#include <opencv2/opencv.hpp>

namespace tengen::vision::core {

static constexpr int OUTPUT_SIZE = 1000; //!< Pixels per side of the final board image.

static bool isBoardSize(const int size) {
	return size == 9 || size == 13 || size == 19;
}

//! Map from lattice coordinates to an image with the first line at \p first and neighbouring lines \p spacing apart.
static cv::Matx33d latticeToImage(const double first, const double spacing) {
	return {spacing, 0.0, first, 0.0, spacing, first, 0.0, 0.0, 1.0};
}

namespace {

//! The grid of \p size lines spanned by the corners of the warped board, fitted to the crossings near its intersections.
struct FittedGrid {
	int size{};
	cv::Matx33d H;      //!< Lattice coordinates to B_0.
	double agreement{}; //!< From 0 to 1: Dice overlap of the grid's intersections with the crossings in the image.
	bool reliable{};    //!< It ends at the corners and crossings hold it on all four sides.
};

} // namespace

//! Nullopt if the crossings do not determine a grid.
static std::optional<FittedGrid> fitGrid(const int size, const std::vector<cv::Point2f>& crossings) {
	static constexpr double TOLERANCE = 0.1; //!< Spacings a crossing may lie off its intersection. The stone classifier copes with 0.2.
	const double last                 = size - 1.0;
	const double spacing              = (internal::WARP_OUT_SIZE - 1.0 - 2.0 * double{internal::WARP_MARGIN}) / last;
	const cv::Matx33d warped          = latticeToImage(internal::WARP_MARGIN, spacing); // As the corners say.

	std::vector<cv::Point2f> lattice;
	std::vector<cv::Point2f> image;
	for (int i = 0; i < size; ++i) {
		for (int j = 0; j < size; ++j) {
			// Beyond half a spacing the neighbouring intersection is closer.
			if (const auto nearest = internal::nearestCrossing(crossings, internal::latticePoint(warped, i, j), 0.5 * spacing)) {
				lattice.emplace_back(static_cast<float>(i), static_cast<float>(j));
				image.push_back(crossings[*nearest]);
			}
		}
	}
	if (lattice.size() < 4u) {
		return std::nullopt;
	}
	cv::Mat inliers;
	const cv::Mat fitted = cv::findHomography(lattice, image, cv::USAC_MAGSAC, TOLERANCE * spacing, inliers);
	if (fitted.empty()) {
		return std::nullopt;
	}

	// The corners are trusted: a grid that moves one by a whole line is another grid.
	const cv::Matx33d H      = fitted;
	const auto staysAt       = [&](const double i, const double j) { return cv::norm(internal::latticePoint(H, i, j) - internal::latticePoint(warped, i, j)) < spacing; };
	const bool endsAtCorners = staysAt(0.0, 0.0) && staysAt(last, 0.0) && staysAt(last, last) && staysAt(0.0, last);

	// Where crossings are missing up to one side, e.g. under an arm, the grid is only a guess.
	std::vector<cv::Point> seen;
	for (std::size_t k = 0; k < lattice.size(); ++k) {
		if (inliers.at<uchar>(static_cast<int>(k)) != 0) {
			seen.emplace_back(lattice[k]);
		}
	}
	const cv::Rect area   = cv::boundingRect(seen);
	const double margin   = 0.25 * last;
	const bool heldAround = area.x <= margin && area.y <= margin && area.br().x - 1 >= last - margin && area.br().y - 1 >= last - margin;

	const double agreement = 2.0 * static_cast<double>(seen.size()) / (size * size + static_cast<double>(crossings.size()));
	return FittedGrid{.size = size, .H = H, .agreement = agreement, .reliable = endsAtCorners && heldAround};
}

BoardGeometry analyseGeometry(const WarpResult& input, DebugVisualizer* debugger) {
	static constexpr double WORKING_SCALE = 0.5;  //!< Keeps 19 lines 25 px apart and the thick lines of a 9x9 thin enough for the line detector.
	static constexpr int MIN_LINES        = 7;    //!< A 9x9 without its outer lines.
	static constexpr int MAX_LINES        = 21;   //!< A 19x19 with a line more on each side.
	static constexpr double MIN_AGREEMENT = 0.15; //!< Clutter stays below, almost every board full of stones above.

	cv::Mat gray;
	if (input.imageB0.empty() || input.H0.empty() || !internal::convertToGray(input.imageB0, gray)) {
		std::cerr << "Invalid warp result for geometry analysis.\n";
		return {};
	}
	if (debugger) {
		debugger->beginStage("Analyse Geometry");
		debugger->add("Input", input.imageB0);
	}

	// 1. Where lines cross, in B_0 pixels.
	cv::resize(gray, gray, {}, WORKING_SCALE, WORKING_SCALE, cv::INTER_AREA);
	std::vector<cv::Point2f> crossings = internal::findCrossings(gray, debugger).points;
	for (cv::Point2f& crossing: crossings) {
		const cv::Point2f half(0.5f, 0.5f); // From pixel centre to pixel centre, the way resize maps them.
		crossing = (crossing + half) / WORKING_SCALE - half;
	}

	// 2. The line count whose grid agrees best with them. Counts no board has compete too: if one wins, the corners are not
	//    on the outer lines. One line inside a 13x13 there are 11 lines.
	std::optional<FittedGrid> grid;
	for (int size = MIN_LINES; size <= MAX_LINES; ++size) {
		const auto candidate = fitGrid(size, crossings);
		if (candidate && candidate->agreement >= MIN_AGREEMENT && (!grid || candidate->agreement > grid->agreement)) {
			grid = candidate;
		}
	}
	if (grid && !grid->reliable) {
		grid.reset(); // Only now: an unreliable winner must not make way for a worse grid.
	}

	// 3. The final image: the grid with half a spacing around it for the stones on the edge.
	BoardGeometry geometry;
	if (grid && isBoardSize(grid->size)) {
		geometry.boardSize           = static_cast<unsigned>(grid->size);
		geometry.spacing             = (OUTPUT_SIZE - 1.0) / grid->size;
		const cv::Matx33d latticeToB = latticeToImage(0.5 * geometry.spacing, geometry.spacing);
		geometry.H                   = cv::Mat(latticeToB * grid->H.inv() * cv::Matx33d(input.H0));
		for (int i = 0; i < grid->size; ++i) {
			for (int j = 0; j < grid->size; ++j) {
				geometry.intersections.push_back(internal::latticePoint(latticeToB, i, j)); // Column by column.
			}
		}
	}
	if (debugger) {
		if (grid) {
			cv::Mat fitted = input.imageB0.clone();
			for (int i = 0; i < grid->size; ++i) {
				for (int j = 0; j < grid->size; ++j) {
					cv::circle(fitted, internal::latticePoint(grid->H, i, j), 4, cv::Scalar(0, 0, 255), -1);
				}
			}
			debugger->add("Fitted Grid", fitted);
		}
		debugger->endStage();
	}
	return geometry;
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

	// Beyond the photo its edge pixels repeat: black there would look like stones on a board that reaches the edge.
	cv::warpPerspective(originalImg, result.imageB, geometry.H, cv::Size(OUTPUT_SIZE, OUTPUT_SIZE), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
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
	const bool validBoardSize = isBoardSize(static_cast<int>(g.boardSize));
	const bool validIntersect = g.intersections.size() == std::size_t{g.boardSize} * g.boardSize; // TODO: Check approx x,y alignment etc.
	const bool validSpacing   = true;                                                             // TODO:

	return validH && validBoardSize && validIntersect && validSpacing;
}

bool isValidRectifiedBoard(const RectifiedBoard& board) {
	return !board.imageB.empty() && isValidGeometry(board.geometry);
}


} // namespace tengen::vision::core
