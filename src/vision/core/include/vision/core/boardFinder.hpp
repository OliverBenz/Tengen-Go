#pragma once

#include "vision/core/debugVisualizer.hpp"

#include <array>
#include <opencv2/core/mat.hpp>
#include <optional>

namespace tengen::vision::core {

using Corners = std::array<cv::Point2f, 4>; //!< 4 corners of a quad in image space.

struct WarpResult {
	cv::Mat imageB0;        //!< Image in B_0 space (warped to fit the rough board contour, with a small margin around it).
	cv::Mat H0;             //!< Homography H_0 used to apply the rough warping.
	Corners contourCorners; //!< The 4 corners of the contour that we matched (in image space).
};

//! Detect the rough Go board outline in an image.
//! \param [in] image Original unwarped image of a Go board.
//! \return     The 4 outline corners in image space, the top left one first. Empty if no board was found.
//! \note       It is not defined whether the outline is the board or the grid border. This is done in the second step (analyseGeometry + transformImage).
std::optional<Corners> findBoardCorners(const cv::Mat& image, DebugVisualizer* debugger = nullptr);

//! Detect the board (findBoardCorners) and warp to it (warpToCorners). Invalid result if no board was found.
WarpResult warpToBoard(const cv::Mat& image, DebugVisualizer* debugger = nullptr);

//! Warp to a board whose corners are already known, e.g. picked by hand or found by findBoardCorners.
//! \param [in] corners Board corners in image space. The first one ends up at the top left, the others in any order.
WarpResult warpToCorners(const cv::Mat& image, const Corners& corners);

bool isValidBoard(const WarpResult& board);

} // namespace tengen::vision::core
