#pragma once

#include "vision/core/debugVisualizer.hpp"

#include <array>
#include <opencv2/core/mat.hpp>
#include <optional>

namespace tengen::vision::core {

using Corners = std::array<cv::Point2f, 4>; //!< 4 corners of a quad in image space.

struct WarpResult {
	cv::Mat imageB0;        //!< Image in B_0 space (warped to fit the corners roughly, with a small margin around them).
	cv::Mat H0;             //!< Homography H_0 used to apply the rough warping.
	Corners contourCorners; //!< The 4 corners warped to (in image space).
};

//! Detect the grid of a Go board in an image, from its two families of equally spaced lines.
//! \param [in] image Original unwarped image of a Go board.
//! \return     The 4 outermost grid intersections in image space: the top left one (smallest x + y) first, the others
//!             around the board. Empty if no 9x9, 13x13 or 19x19 grid is clearly visible in full.
std::optional<Corners> findBoardCorners(const cv::Mat& image, DebugVisualizer* debugger = nullptr);

//! Detect the board (findBoardCorners) and warp to it (warpToCorners). Invalid result if no board was found.
WarpResult warpToBoard(const cv::Mat& image, DebugVisualizer* debugger = nullptr);

//! Warp to a board whose corners are already known, e.g. picked by hand or found by findBoardCorners.
//! \param [in] corners The outermost grid intersections in image space, not the edge of the board. The first one ends up at the top left, the others in any order.
WarpResult warpToCorners(const cv::Mat& image, const Corners& corners);

bool isValidBoard(const WarpResult& board);

} // namespace tengen::vision::core
