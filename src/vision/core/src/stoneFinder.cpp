#include "vision/core/stoneFinder.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstddef>

namespace tengen::vision::core {

static constexpr int PATCH      = StoneClassifier::PATCH_SIZE;
static constexpr int OVERSAMPLE = 4; //!< Keeps thin grid lines from aliasing.

//! imageB warped so the intersections lie PATCH apart, each at the centre of its cell. Intersection i is the cell in column i / n, row i % n.
static cv::Mat toPatchGrid(const RectifiedBoard& board) {
	const auto& intersections = board.geometry.intersections;
	const auto n              = std::size_t{board.geometry.boardSize};
	const auto boardCorners   = std::array{intersections[0], intersections[(n - 1) * n], intersections[n * n - 1], intersections[n - 1]}; // TL, TR, BR, BL.

	// Where they go in the oversampled grid: the centres of its corner cells.
	const auto cell        = static_cast<float>(OVERSAMPLE * PATCH);
	const auto firstCentre = cell / 2.f;
	const auto lastCentre  = firstCentre + cell * static_cast<float>(n - 1);
	const auto gridCorners = std::array<cv::Point2f, 4>{{{firstCentre, firstCentre}, {lastCentre, firstCentre}, {lastCentre, lastCentre}, {firstCentre, lastCentre}}};

	const auto side        = static_cast<int>(n) * PATCH;
	const auto boardToGrid = cv::getPerspectiveTransform(boardCorners.data(), gridCorners.data());
	cv::Mat fineGrid;
	cv::warpPerspective(board.imageB, fineGrid, boardToGrid, {OVERSAMPLE * side, OVERSAMPLE * side}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
	cv::Mat grid;
	cv::resize(fineGrid, grid, {side, side}, 0.0, 0.0, cv::INTER_AREA);
	return grid;
}

//! Every stone found circled: red for black, blue for white.
static cv::Mat drawStones(const RectifiedBoard& board, const std::vector<StoneState>& stones) {
	cv::Mat marked     = board.imageB.clone();
	const int radius   = static_cast<int>(board.geometry.spacing * 0.45);
	const auto& points = board.geometry.intersections;
	for (std::size_t i = 0; i < stones.size(); ++i) {
		if (stones[i] != StoneState::Empty) {
			const cv::Scalar colour = stones[i] == StoneState::Black ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 0, 0);
			cv::circle(marked, points[i], radius, colour, 2, cv::LINE_AA);
		}
	}
	return marked;
}

StoneResult analyseBoard(const RectifiedBoard& board, StoneClassifier& classifier, DebugVisualizer* debugger) {
	if (!isValidRectifiedBoard(board) || board.imageB.type() != CV_8UC3) {
		return {false, {}, {}};
	}

	const cv::Mat grid = toPatchGrid(board);
	const int n        = static_cast<int>(board.geometry.boardSize);
	std::vector<cv::Mat> patches;
	patches.reserve(board.geometry.intersections.size());
	for (int column = 0; column < n; ++column) {
		for (int row = 0; row < n; ++row) {
			patches.push_back(grid(cv::Rect(column * PATCH, row * PATCH, PATCH, PATCH)));
		}
	}

	StoneResult result{true, {}, {}};
	for (const Classification& classification: classifier.classify(patches)) {
		result.stones.push_back(classification.state);
		result.confidence.push_back(classification.confidence);
	}

	if (debugger) {
		debugger->beginStage("Stone Detection");
		debugger->add("Patch Grid", grid);
		debugger->add("Stones", drawStones(board, result.stones));
		debugger->endStage();
	}
	return result;
}

} // namespace tengen::vision::core
