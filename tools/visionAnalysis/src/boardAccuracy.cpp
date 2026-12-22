#include "boardAccuracy.hpp"

#include "measure.hpp"
#include "vision/core/boardFinder.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <opencv2/opencv.hpp>

namespace tengen::vision::analysis {
namespace {

//! A photo and its labels, after a disturbance.
struct Sample {
	cv::Mat image;
	GroundTruth truth;
};

//! \p truth with every labelled corner moved by \p move.
GroundTruth moved(GroundTruth truth, const std::function<cv::Point2f(cv::Point2f)>& move) {
	std::ranges::transform(truth.board, truth.board.begin(), move);
	std::ranges::transform(truth.grid, truth.grid.begin(), move);
	return truth;
}

Sample turnedClockwise(const Sample& sample) {
	const auto last = static_cast<float>(sample.image.rows - 1);
	Sample result{.image = {}, .truth = moved(sample.truth, [last](const cv::Point2f point) { return cv::Point2f{last - point.y, point.x}; })};
	cv::rotate(sample.image, result.image, cv::ROTATE_90_CLOCKWISE);
	return result;
}

Sample mirrored(const Sample& sample) {
	const auto last = static_cast<float>(sample.image.cols - 1);
	Sample result{.image = {}, .truth = moved(sample.truth, [last](const cv::Point2f point) { return cv::Point2f{last - point.x, point.y}; })};
	cv::flip(sample.image, result.image, 1);
	return result;
}

Sample resized(const Sample& sample, const double factor) {
	Sample result{.image = {}, .truth = moved(sample.truth, [factor](const cv::Point2f point) { return static_cast<float>(factor) * point; })};
	cv::resize(sample.image, result.image, {}, factor, factor, cv::INTER_AREA);
	return result;
}

//! Gamma above 1 darkens, below 1 brightens.
Sample withGamma(const Sample& sample, const double gamma) {
	cv::Mat table(1, 256, CV_8U);
	for (int value = 0; value < 256; ++value) {
		table.at<uchar>(value) = cv::saturate_cast<uchar>(255.0 * std::pow(value / 255.0, gamma));
	}

	Sample result{.image = {}, .truth = sample.truth};
	cv::LUT(sample.image, table, result.image);
	return result;
}

//! Contrast scaled by \p factor about mid grey.
Sample withContrast(const Sample& sample, const double factor) {
	Sample result{.image = {}, .truth = sample.truth};
	sample.image.convertTo(result.image, -1, factor, 128.0 * (1.0 - factor));
	return result;
}

Sample blurred(const Sample& sample, const double sigma) {
	Sample result{.image = {}, .truth = sample.truth};
	cv::GaussianBlur(sample.image, result.image, {}, sigma);
	return result;
}

Sample withNoise(const Sample& sample, const double sigma, cv::RNG& random) {
	cv::Mat noise(sample.image.size(), CV_16SC(sample.image.channels()));
	random.fill(noise, cv::RNG::NORMAL, cv::Scalar::all(0.0), cv::Scalar::all(sigma)); // One per channel, plain numbers leave the others undefined.

	Sample result{.image = {}, .truth = sample.truth};
	cv::add(sample.image, noise, result.image, cv::noArray(), sample.image.depth());
	return result;
}

Sample compressed(const Sample& sample, const int jpegQuality) {
	std::vector<uchar> jpeg;
	cv::imencode(".jpg", sample.image, jpeg, {cv::IMWRITE_JPEG_QUALITY, jpegQuality});
	return {.image = cv::imdecode(jpeg, cv::IMREAD_COLOR), .truth = sample.truth};
}

//! Cropped to the labelled board with \p margin of its size around it, so the board fills the frame.
Sample cropped(const Sample& sample, const double margin) {
	const cv::Rect board  = cv::boundingRect(sample.truth.board);
	const cv::Point extra = {cvRound(margin * board.width), cvRound(margin * board.height)};
	const cv::Rect area   = cv::Rect(board.tl() - extra, board.br() + extra) & cv::Rect({}, sample.image.size());

	const cv::Point2f offset = area.tl();
	return {.image = sample.image(area).clone(), .truth = moved(sample.truth, [offset](const cv::Point2f point) { return point - offset; })};
}

void countOutcome(BoardAccuracy& accuracy, const Sample& sample) {
	const auto start                  = std::chrono::steady_clock::now();
	const std::optional<Corners> quad = core::findBoardCorners(sample.image);
	accuracy.milliseconds.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());

	if (!quad) {
		++accuracy.none;
	} else if (cornerOffset(*quad, sample.truth) < ON_GRID_LINE) {
		++accuracy.correct;
	} else {
		++accuracy.wrong;
	}
}

} // namespace

std::vector<BoardAccuracy> measureBoardAccuracy(const std::vector<std::filesystem::path>& labelledImages) {
	cv::RNG random(1u); // Fixed seed, so every run gets the same noise.

	using Disturbance = std::function<Sample(const Sample&)>;
	const std::vector<std::pair<std::string_view, Disturbance>> disturbances{
	        {"original", [](const Sample& sample) { return sample; }},
	        {"turned 90°", [](const Sample& sample) { return turnedClockwise(sample); }},
	        {"turned 180°", [](const Sample& sample) { return turnedClockwise(turnedClockwise(sample)); }},
	        {"mirrored", [](const Sample& sample) { return mirrored(sample); }},
	        {"half size", [](const Sample& sample) { return resized(sample, 0.5); }},
	        {"quarter size", [](const Sample& sample) { return resized(sample, 0.25); }},
	        {"darker", [](const Sample& sample) { return withGamma(sample, 1.6); }},
	        {"brighter", [](const Sample& sample) { return withGamma(sample, 0.6); }},
	        {"half contrast", [](const Sample& sample) { return withContrast(sample, 0.5); }},
	        {"blur σ3", [](const Sample& sample) { return blurred(sample, 3.0); }},
	        {"noise σ15", [&random](const Sample& sample) { return withNoise(sample, 15.0, random); }},
	        {"JPEG q10", [](const Sample& sample) { return compressed(sample, 10); }},
	        {"crop board +10%", [](const Sample& sample) { return cropped(sample, 0.10); }},
	        {"crop board +2%", [](const Sample& sample) { return cropped(sample, 0.02); }},
	};

	std::vector<BoardAccuracy> accuracies;
	accuracies.reserve(disturbances.size());
	for (const auto& disturbance: disturbances) {
		accuracies.push_back({.disturbance = disturbance.first});
	}

	for (const auto& imagePath: labelledImages) {
		const cv::Mat image                    = cv::imread(imagePath.string());
		const std::optional<GroundTruth> truth = loadGroundTruth(imagePath);
		if (image.empty() || !truth) {
			continue;
		}

		const Sample photo{.image = image, .truth = *truth};
		for (std::size_t d = 0u; d < disturbances.size(); ++d) {
			countOutcome(accuracies[d], disturbances[d].second(photo));
		}
	}
	return accuracies;
}

} // namespace tengen::vision::analysis
