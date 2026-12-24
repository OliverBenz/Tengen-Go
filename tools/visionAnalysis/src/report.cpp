#include "report.hpp"

#include <algorithm>
#include <format>
#include <iostream>

namespace tengen::vision::analysis {
namespace {

// A frame is flagged against its own set's typical drift, since not every set was shot from a tripod.
constexpr double DRIFT_FLOOR    = 5.0; //!< Below this a frame is never flagged (px).
constexpr double OUTLIER_FACTOR = 5.0; //!< Multiple of the set's median drift that counts as an outlier.

double medianOf(std::vector<double> values) {
	if (values.empty()) {
		return 0.0;
	}
	const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2u);
	std::nth_element(values.begin(), middle, values.end());
	return *middle;
}

std::string boardSizeText(const Measurement& measurement) {
	return measurement.boardSize == 0u ? "-" : std::to_string(measurement.boardSize);
}

std::string quadText(const Corners& quad) {
	std::string text;
	for (const auto& corner: quad) {
		text += std::format(" ({:.0f},{:.0f})", corner.x, corner.y);
	}
	return text;
}

void printHeader(const ImageSet& set, const std::string_view kind) {
	std::cout << std::format("\n== {} ({} images, {}) ==\n", set.name, set.images.size(), kind);
}

std::size_t countSized(const std::vector<Measurement>& measurements) {
	return static_cast<std::size_t>(std::count_if(measurements.begin(), measurements.end(), [](const Measurement& m) { return m.boardSize != 0u; }));
}

} // namespace

void printLabelledReport(const ImageSet& set, const std::vector<Measurement>& measurements) {
	printHeader(set, "labelled");
	std::cout << std::format("  {:<16} {:>3} {:>10} {:>9} {:>11} {:>8}\n", "image", "N", "cornerOff", "gridFill", "spacingErr", "gridOff");

	std::size_t cornersOnGrid = 0u;
	std::size_t onGrid        = 0u;
	double worstSpacingError  = 0.0;

	for (const auto& measurement: measurements) {
		const std::string name = measurement.image.filename().string();
		if (!measurement.boardFound) {
			std::cout << std::format("  {:<16} {:>3}  {}\n", name, "-", "BOARDFINDER FAILED");
			continue;
		}

		const bool areCornersOnGrid = measurement.cornerOffset < ON_GRID_LINE;
		cornersOnGrid += areCornersOnGrid ? 1u : 0u;
		worstSpacingError = std::max(worstSpacingError, std::abs(measurement.spacingError));

		const bool sized       = measurement.boardSize != 0u;
		const bool isOnGrid    = sized && measurement.gridOffset < ON_GRID_LINE;
		const std::string grid = sized ? std::format("{:.2f}", measurement.gridOffset) : "-";
		onGrid += isOnGrid ? 1u : 0u;

		std::cout << std::format("  {:<16} {:>3} {:>10.2f} {:>9.3f} {:>10.2f}% {:>8}{}{}\n", name, boardSizeText(measurement), measurement.cornerOffset,
		                         measurement.gridFill, 100.0 * measurement.spacingError, grid, areCornersOnGrid ? "" : "  <-- corners off",
		                         (sized && !isOnGrid) ? "  <-- shifted" : "");
	}

	std::cout << std::format("  -> BoardFinder on grid {}/{} | sized {}/{} | GridFinder on grid {}/{} | worst spacingErr {:.2f}%\n", cornersOnGrid, measurements.size(),
	                         countSized(measurements), measurements.size(), onGrid, measurements.size(), 100.0 * worstSpacingError);
}

void printSeriesReport(const ImageSet& set, const std::vector<Measurement>& measurements) {
	printHeader(set, "fixed-camera series");

	std::vector<Corners> quads;
	for (const auto& measurement: measurements) {
		if (measurement.boardFound) {
			quads.push_back(measurement.contour);
		}
	}
	if (quads.empty()) {
		std::cout << "  no image produced a board\n";
		return;
	}

	const Corners reference = medianQuad(quads);

	std::vector<double> drifts;
	drifts.reserve(quads.size());
	for (const auto& quad: quads) {
		drifts.push_back(cornerDistance(reference, quad));
	}
	const double threshold = std::max(DRIFT_FLOOR, OUTLIER_FACTOR * medianOf(drifts));

	std::cout << std::format("  reference quad:{}\n", quadText(reference));
	std::cout << std::format("  {:<16} {:>3} {:>9}\n", "image", "N", "drift");

	double worstDrift    = 0.0;
	std::size_t outliers = 0u;

	for (const auto& measurement: measurements) {
		const std::string name = measurement.image.filename().string();
		if (!measurement.boardFound) {
			std::cout << std::format("  {:<16} {:>3}  {}\n", name, "-", "BOARDFINDER FAILED");
			continue;
		}

		const double drift   = cornerDistance(reference, measurement.contour);
		const bool isOutlier = drift > threshold;
		worstDrift           = std::max(worstDrift, drift);
		outliers += isOutlier ? 1u : 0u;

		std::cout << std::format("  {:<16} {:>3} {:>9.2f}{}\n", name, boardSizeText(measurement), drift, isOutlier ? "  <-- moved" : "");
	}

	std::cout << std::format("  -> sized {}/{} | max drift {:.2f}px | {} outlier(s) above {:.2f}px\n", countSized(measurements), measurements.size(),
	                         worstDrift, outliers, threshold);
}

void printBoardAccuracy(const std::vector<BoardAccuracy>& accuracies) {
	std::cout << "\n== BoardFinder accuracy (labelled images) ==\n";
	std::cout << std::format("  {:<16} {:>9} {:>6} {:>5} {:>10} {:>9}\n", "disturbance", "correct", "wrong", "none", "median ms", "worst ms");
	for (const auto& accuracy: accuracies) {
		const std::size_t total = accuracy.correct + accuracy.wrong + accuracy.none;
		const double worst      = accuracy.milliseconds.empty() ? 0.0 : std::ranges::max(accuracy.milliseconds);
		std::cout << std::format("  {:<16} {:>9} {:>6} {:>5} {:>10.0f} {:>9.0f}\n", accuracy.disturbance, std::format("{}/{}", accuracy.correct, total),
		                         accuracy.wrong, accuracy.none, medianOf(accuracy.milliseconds), worst);
	}
}

void printGridAccuracy(const std::vector<GridAccuracy>& accuracies) {
	std::cout << "\n== GridFinder accuracy (labelled images, all 4 turns of B_0) ==\n";
	std::cout << std::format("  {:<16} {:>9} {:>8} {:>8} {:>8}\n", "input quad", "correct", "shifted", "wrongN", "refused");
	for (const auto& accuracy: accuracies) {
		const std::size_t total = accuracy.correct + accuracy.shifted + accuracy.wrongSize + accuracy.refused;
		std::cout << std::format("  {:<16} {:>9} {:>8} {:>8} {:>8}\n", accuracy.input, std::format("{}/{}", accuracy.correct, total), accuracy.shifted,
		                         accuracy.wrongSize, accuracy.refused);
	}
}

} // namespace tengen::vision::analysis
