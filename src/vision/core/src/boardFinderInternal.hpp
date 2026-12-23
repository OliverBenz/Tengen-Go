#pragma once

#include "vision/core/debugVisualizer.hpp"

#include <optional>
#include <vector>

#include <opencv2/geometry.hpp>
#include <opencv2/opencv.hpp>

#if defined(VISION_DEBUG_LOGGING) && defined(VISION_LOG_BOARDFINDER)
#include <iostream>
#define DEBUG_LOG(x) std::cout << x;
#else
#define DEBUG_LOG(x) ((void)0);
#endif

namespace tengen::vision::core {
namespace internal {

inline constexpr int WARP_OUT_SIZE = 1000; //!< Normalized output size used by rough board warp.
inline constexpr float WARP_MARGIN = 40.f; //!< Pixels of B_0 around the quad, so lines on its edge stay inside the image.

//! Convert image to grayscale independent of channel format.
bool convertToGray(const cv::Mat& image, cv::Mat& outGray);

//! Mildly enhance local contrast in warped output to stabilize downstream grid detection on faint lines.
cv::Mat enhanceWarpContrast(const cv::Mat& image);

//! Order the 4 corners of a convex quad clockwise.
std::vector<cv::Point2f> orderCorners(const std::vector<cv::Point2f>& quad);

//! Weighted 1D line center used for line-center clustering.
struct Line1D {
	double pos{0.0};
	double weight{0.0};
};

//! Cluster close weighted line centers into single representative centers.
std::vector<double> clusterWeighted1D(std::vector<Line1D> values, double eps);

} // namespace internal
} // namespace tengen::vision::core
