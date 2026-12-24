#include "boardFinderInternal.hpp"

#include <algorithm>
#include <cmath>

namespace tengen::vision::core {
namespace internal {

//! Convert image to grayscale independent of channel format.
bool convertToGray(const cv::Mat& image, cv::Mat& outGray) {
	if (image.channels() == 1) {
		outGray = image.clone();
		return true;
	}
	if (image.channels() == 3) {
		cv::cvtColor(image, outGray, cv::COLOR_BGR2GRAY);
		return true;
	}
	if (image.channels() == 4) {
		cv::cvtColor(image, outGray, cv::COLOR_BGRA2GRAY);
		return true;
	}
	return false;
}

//! Order the 4 corners of a convex quad clockwise.
std::vector<cv::Point2f> orderCorners(const std::vector<cv::Point2f>& quad) {
	CV_Assert(quad.size() == 4u);

	const cv::Point2f centre         = (quad[0] + quad[1] + quad[2] + quad[3]) / 4.f;
	std::vector<cv::Point2f> ordered = quad;
	std::ranges::sort(ordered, {}, [&](const cv::Point2f corner) { return std::atan2(corner.y - centre.y, corner.x - centre.x); }); // y points down: clockwise.
	return ordered;
}

} // namespace internal
} // namespace tengen::vision::core
