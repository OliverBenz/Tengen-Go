#include "vision/core/boardFinder.hpp"

#include "boardFinderInternal.hpp"
#include "boardLattice.hpp"

#include <algorithm>
#include <array>
#include <format>

namespace tengen::vision::core {

std::optional<Corners> findBoardCorners(const cv::Mat& image, DebugVisualizer* debugger) {
	// Long image sides searched at, from the usual one outwards: the smaller copes with heavy blur, the larger with a board
	// small in the frame, whose lines need to lie about 14 px apart.
	static constexpr std::array<double, 3> WORKING_SIZES = {1000.0, 600.0, 1600.0};
	static constexpr double MIN_BOARD_SIDE               = 100.0; //!< Working pixels the smallest readable board spans.
	// A board has its lines at least half drawn, its margin cells at least half clear and at least half its intersections
	// on crossings, so a smaller one inside does not pass for it ((9/13)^2 and (13/19)^2 are below 0.5). On a crowded
	// board it can: stones hide the lines that would give it away.
	static constexpr double MIN_CONFIDENCE = 0.5;

	cv::Mat gray;
	if (image.empty() || !internal::convertToGray(image, gray)) {
		return std::nullopt;
	}
	if (gray.depth() != CV_8U) {
		cv::normalize(gray, gray, 0.0, 255.0, cv::NORM_MINMAX, CV_8U); // The line detector reads 8-bit grey levels.
	}
	if (debugger) {
		debugger->beginStage("Find Board");
		debugger->add("Input", image);
	}

	// The grid at a fixed working size, so line widths and spacings in pixels mean the same for every camera.
	std::optional<internal::BoardGrid> board;
	double scale = 1.0;
	for (const double size: WORKING_SIZES) {
		const double workingScale = size / std::max(gray.cols, gray.rows);
		if (std::min(gray.cols, gray.rows) * workingScale < MIN_BOARD_SIDE) {
			continue; // No readable board fits.
		}
		cv::Mat working;
		cv::resize(gray, working, {}, workingScale, workingScale, workingScale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);

		const internal::Crossings crossings = internal::findCrossings(working, debugger);
		const auto lattice                  = internal::growLattice(crossings);
		if (!lattice) {
			continue;
		}
		const internal::BoardGrid found = internal::fitBoardGrid(*lattice, crossings, working);
		if (!board || found.confidence > board->confidence) {
			board = found;
			scale = workingScale;
		}
		if (board->confidence >= MIN_CONFIDENCE) {
			break;
		}
	}

	const bool foundBoard = board && board->confidence >= MIN_CONFIDENCE;
	// From working to image pixel centres, the way resize maps them.
	const auto toImage = [&](const double i, const double j) {
		const cv::Point2f half(0.5f, 0.5f);
		return (internal::latticePoint(board->lattice.H, i, j) + half) / static_cast<float>(scale) - half;
	};
	if (debugger) {
		if (board) {
			cv::Mat drawn                 = image.clone();
			const internal::Lattice& grid = board->lattice;
			for (int i = grid.i.start; i < grid.i.end; ++i) {
				cv::line(drawn, toImage(i, grid.j.start), toImage(i, grid.j.end - 1), cv::Scalar(0, 255, 0), 2);
			}
			for (int j = grid.j.start; j < grid.j.end; ++j) {
				cv::line(drawn, toImage(grid.i.start, j), toImage(grid.i.end - 1, j), cv::Scalar(0, 255, 0), 2);
			}
			debugger->add(std::format("Board Grid (confidence {:.2f}{})", board->confidence, foundBoard ? "" : ", rejected"), drawn);
		}
		debugger->endStage();
	}
	if (!foundBoard) {
		return std::nullopt;
	}

	const internal::Lattice& grid = board->lattice;
	const double firstI           = grid.i.start;
	const double lastI            = grid.i.end - 1;
	const double firstJ           = grid.j.start;
	const double lastJ            = grid.j.end - 1;
	Corners corners{toImage(firstI, firstJ), toImage(lastI, firstJ), toImage(lastI, lastJ), toImage(firstI, lastJ)};
	std::ranges::rotate(corners, std::ranges::min_element(corners, {}, [](const cv::Point2f corner) { return corner.x + corner.y; }));
	return corners;
}

WarpResult warpToBoard(const cv::Mat& image, DebugVisualizer* debugger) {
	const auto corners = findBoardCorners(image, debugger);
	return corners ? warpToCorners(image, *corners) : WarpResult{};
}

WarpResult warpToCorners(const cv::Mat& image, const Corners& corners) {
	std::vector<cv::Point2f> ordered = internal::orderCorners({corners.begin(), corners.end()}); // Clockwise.
	std::ranges::rotate(ordered, std::ranges::find(ordered, corners.front()));                   // The first one goes to the top left.

	constexpr float first              = internal::WARP_MARGIN;
	constexpr float last               = static_cast<float>(internal::WARP_OUT_SIZE) - 1.f - internal::WARP_MARGIN;
	const std::vector<cv::Point2f> dst = {{first, first}, {last, first}, {last, last}, {first, last}};

	const cv::Mat H = cv::getPerspectiveTransform(ordered, dst);
	cv::Mat warped;
	cv::warpPerspective(image, warped, H, cv::Size(internal::WARP_OUT_SIZE, internal::WARP_OUT_SIZE));

	WarpResult result{warped, H, {}};
	std::ranges::copy(ordered, result.contourCorners.begin());
	return result;
}

bool isValidBoard(const WarpResult& board) {
	const auto validWarped     = !board.imageB0.empty(); // TODO: Additional checks.
	const auto validHomography = !board.H0.empty();      // TODO: Additional checks.

	return validWarped && validHomography;
}


} // namespace tengen::vision::core
