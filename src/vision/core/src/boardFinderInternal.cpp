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

//! Mildly enhance local contrast in warped output to stabilize downstream grid detection on faint lines.
cv::Mat enhanceWarpContrast(const cv::Mat& image) {
	if (image.empty()) {
		return image;
	}

	cv::Mat bgr;
	if (image.channels() == 3) {
		bgr = image.clone();
	} else if (image.channels() == 4) {
		cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
	} else if (image.channels() == 1) {
		cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
	} else {
		return image;
	}

	cv::Mat lab;
	cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
	std::vector<cv::Mat> channels;
	cv::split(lab, channels);
	if (channels.size() != 3u) {
		return bgr;
	}

	const cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
	clahe->apply(channels[0], channels[0]);
	cv::merge(channels, lab);

	cv::Mat enhanced;
	cv::cvtColor(lab, enhanced, cv::COLOR_Lab2BGR);
	return enhanced;
}

//! Order the 4 corners of a convex quad clockwise.
std::vector<cv::Point2f> orderCorners(const std::vector<cv::Point2f>& quad) {
	CV_Assert(quad.size() == 4u);

	const cv::Point2f centre         = (quad[0] + quad[1] + quad[2] + quad[3]) / 4.f;
	std::vector<cv::Point2f> ordered = quad;
	std::ranges::sort(ordered, {}, [&](const cv::Point2f corner) { return std::atan2(corner.y - centre.y, corner.x - centre.x); }); // y points down: clockwise.
	return ordered;
}

//! Cluster close weighted line centers into single representative centers.
std::vector<double> clusterWeighted1D(std::vector<Line1D> values, double eps) {
	if (values.empty()) {
		return {};
	}

	std::ranges::sort(values, [](const Line1D& left, const Line1D& right) { return left.pos < right.pos; });

	std::vector<double> centers;
	double weightSum   = values.front().weight;
	double weightedPos = values.front().pos * values.front().weight;
	for (std::size_t i = 1u; i < values.size(); ++i) {
		if (std::abs(values[i].pos - values[i - 1].pos) <= eps) {
			weightSum += values[i].weight;
			weightedPos += values[i].pos * values[i].weight;
		} else {
			centers.push_back(weightedPos / weightSum);
			weightSum   = values[i].weight;
			weightedPos = values[i].pos * values[i].weight;
		}
	}
	centers.push_back(weightedPos / weightSum);
	return centers;
}

} // namespace internal
} // namespace tengen::vision::core
