#include "boardFinderInternal.hpp"

#include <algorithm>
#include <array>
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

//! Order 4 corner points TL,TR,BR,BL.
std::vector<cv::Point2f> orderCorners(const std::vector<cv::Point2f>& quad) {
	CV_Assert(quad.size() == 4u);

	const auto idxMinSum =
	        static_cast<int>(std::ranges::min_element(quad,
			                                          [](const cv::Point2f& left, const cv::Point2f& right) { return (left.x + left.y) < (right.x + right.y); }) -
			                 quad.begin());
	const auto idxMinDiff =
	        static_cast<int>(std::ranges::min_element(quad,
			                                          [](const cv::Point2f& left, const cv::Point2f& right) { return (left.x - left.y) < (right.x - right.y); }) -
			                 quad.begin());
	const auto idxMaxSum =
	        static_cast<int>(std::ranges::max_element(quad,
			                                          [](const cv::Point2f& left, const cv::Point2f& right) { return (left.x + left.y) < (right.x + right.y); }) -
			                 quad.begin());
	const auto idxMaxDiff =
	        static_cast<int>(std::ranges::max_element(quad,
			                                          [](const cv::Point2f& left, const cv::Point2f& right) { return (left.x - left.y) < (right.x - right.y); }) -
			                 quad.begin());

	const bool unique = idxMinSum != idxMinDiff && idxMinSum != idxMaxSum && idxMinSum != idxMaxDiff && idxMinDiff != idxMaxSum && idxMinDiff != idxMaxDiff &&
	                    idxMaxSum != idxMaxDiff;
	if (unique) {
		return {
		        quad[static_cast<std::size_t>(idxMinSum)],
		        quad[static_cast<std::size_t>(idxMaxDiff)],
		        quad[static_cast<std::size_t>(idxMaxSum)],
		        quad[static_cast<std::size_t>(idxMinDiff)],
		};
	}

	// Fallback: sort by Y, then split top/bottom and sort by X.
	std::array<cv::Point2f, 4> sortedByY{};
	for (std::size_t i = 0u; i < 4u; ++i) {
		sortedByY[i] = quad[i];
	}
	std::ranges::sort(sortedByY, [](const cv::Point2f& left, const cv::Point2f& right) {
		if (left.y == right.y) {
			return left.x < right.x;
		}
		return left.y < right.y;
	});

	std::array<cv::Point2f, 2> topRow{sortedByY[0], sortedByY[1]};
	std::array<cv::Point2f, 2> bottomRow{sortedByY[2], sortedByY[3]};
	std::ranges::sort(topRow, [](const cv::Point2f& left, const cv::Point2f& right) { return left.x < right.x; });
	std::ranges::sort(bottomRow, [](const cv::Point2f& left, const cv::Point2f& right) { return left.x < right.x; });

	return {topRow[0], topRow[1], bottomRow[1], bottomRow[0]};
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
