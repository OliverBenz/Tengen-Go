#include "vision/boardReader.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace tengen::vision {
namespace gtest {

static BoardCorners startingAt(BoardCorners corners, const std::size_t first) {
	std::ranges::rotate(corners, corners.begin() + static_cast<std::ptrdiff_t>(first));
	return corners;
}

static Image loadImage(const std::filesystem::path& path) {
	cv::Mat rgb;
	cv::cvtColor(cv::imread(path.string()), rgb, cv::COLOR_BGR2RGB);
	return {.width = rgb.cols, .height = rgb.rows, .rgb = std::vector<std::uint8_t>(rgb.datastart, rgb.dataend)};
}

//! A photo's .json label, see tests/vision/resource/README.md.
struct Label {
	unsigned size{0};       //!< Lines per side.
	BoardCorners corners{}; //!< Of the board, clockwise on screen.
};

static Label loadLabel(const std::filesystem::path& photo) {
	const nlohmann::json json = nlohmann::json::parse(std::ifstream(std::filesystem::path(photo).replace_extension(".json")));
	Label label{.size = json.at("boardSize").get<unsigned>(), .corners = {}};
	std::ranges::transform(json.at("boardCorners"), label.corners.begin(), [](const nlohmann::json& corner) { return Point{.x = corner.at(0).get<float>(), .y = corner.at(1).get<float>()}; });

	// Labelled in no particular order. Around their centre, the angle grows clockwise: y points down.
	Point centre{};
	for (const Point corner: label.corners) {
		centre.x += corner.x / 4.f;
		centre.y += corner.y / 4.f;
	}
	std::ranges::sort(label.corners, {}, [centre](const Point corner) { return std::atan2(corner.y - centre.y, corner.x - centre.x); });
	return label;
}

static std::vector<std::filesystem::path> photosIn(const std::filesystem::path& set) {
	std::vector<std::filesystem::path> photos;
	for (const std::filesystem::directory_entry& entry: std::filesystem::directory_iterator(std::filesystem::path(PATH_TEST_IMG) / set)) {
		if (entry.path().extension() == ".jpeg" || entry.path().extension() == ".png") {
			photos.push_back(entry.path());
		}
	}
	std::ranges::sort(photos); // Directory order is unspecified.
	return photos;
}

// The sets whose grid is found from every side.
TEST(BoardReader, Photos_GridAsLabelled) {
	for (const char* set: {"angled_easy", "empty_angle_none", "empty_angle_small"}) {
		for (const std::filesystem::path& photo: photosIn(set)) {
			const Image frame = loadImage(photo);
			const Label label = loadLabel(photo);

			BoardReader reader;
			for (std::size_t first = 0; first < label.corners.size(); ++first) {
				SCOPED_TRACE(photo.string() + ", first corner " + std::to_string(first));
				const Reading reading = reader.read(frame, startingAt(label.corners, first));
				ASSERT_TRUE(reading.grid.has_value());
				const Grid& grid = *reading.grid;
				EXPECT_EQ(grid.size, label.size);
				EXPECT_LT(grid.intersections[0].x, grid.intersections[1].x);         // Along the first row.
				EXPECT_LT(grid.intersections[0].y, grid.intersections[grid.size].y); // Down to the second.
			}
		}
	}
}

} // namespace gtest
} // namespace tengen::vision
