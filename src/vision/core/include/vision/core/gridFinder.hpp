#pragma once

#include "vision/core/boardFinder.hpp"
#include "vision/core/debugVisualizer.hpp"

#include <opencv2/geometry.hpp>
#include <opencv2/opencv.hpp>

// Rectifying is the first step in the board detection.
// Motivation: The image of a board is usually messy (contains background and the board in some angle). This makes it hard to analyse the board. This should be
// fixed before further processing. Goal:       Given a messy image of a board, produce an image where the board is visible from a top-down view without
// background and perfectly square edges. Process:
//   1) The outermost grid intersections are detected (function warpToBoard) or picked by hand (function warpToCorners), and warped to a top-down view.
//   2) We analyse the board geometry (function analyseGeometry). The corners are trusted: we only decide between 9, 13 and 19 lines and snap the grid to the
//      line crossings seen in the warped image. The final image is cropped to the grid + padding of a half stone.
namespace tengen::vision::core {

struct BoardGeometry {
	cv::Mat H;                              //!< Homography H between the original image and the fine-tuned warped image.
	std::vector<cv::Point2f> intersections; //!< List of grid intersections on the board (in refined warped coordinates).
	double spacing{0.0};                    //!< Spacing between grid lines (in refined warped coordinated).
	unsigned boardSize{0u};                 //!< Size of the go board (9, 13, 19).
};

//! Final output of the rectification stage.
struct RectifiedBoard {
	cv::Mat imageB;         //!< Image in B space (mapped to board with padding).
	BoardGeometry geometry; //!< Geometry aligned with imageB.
};

//! Find the grid in the projected board image and compute the refined board geometry.
//! \param [in] input Image warped to the outermost grid intersections. They may be off by up to 0.4 grid spacings.
//! \returns    Board geometry in refined board coordinates. Invalid if no 9x9, 13x13 or 19x19 grid ends at the corners
//!             or a side of it is covered. Corners all moved by one whole line the same way are not noticed.
BoardGeometry analyseGeometry(const WarpResult& input, DebugVisualizer* debugger = nullptr);

//! Transform the original image into the refined board image space described by geometry.H.
//! \returns    Rectified board image together with the geometry it matches.
RectifiedBoard transformImage(const cv::Mat& originalImg, const BoardGeometry& geometry, DebugVisualizer* debugger = nullptr);

bool isValidGeometry(const BoardGeometry& geometry);
bool isValidRectifiedBoard(const RectifiedBoard& board);

} // namespace tengen::vision::core
