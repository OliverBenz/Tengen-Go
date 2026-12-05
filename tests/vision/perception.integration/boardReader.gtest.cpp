#include "vision/boardReader.hpp"

#include "core/serializer.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace tengen::vision {
namespace gtest {

static constexpr int SIDE = 100;
static constexpr BoardCorners CORNERS{{{10.f, 10.f}, {90.f, 10.f}, {90.f, 90.f}, {10.f, 90.f}}}; //!< TL, TR, BR, BL.

//! Red value of the quadrant corner i of CORNERS lies in.
static constexpr std::uint8_t shade(const std::size_t i) {
	return static_cast<std::uint8_t>(50u * (i + 1u));
}

//! A frame without a grid, each quarter in its own shade.
static Image quadrants() {
	Image image{.width = SIDE, .height = SIDE, .rgb = {}};
	for (int y = 0; y < SIDE; ++y) {
		for (int x = 0; x < SIDE; ++x) {
			const bool right = x >= SIDE / 2;
			const bool lower = y >= SIDE / 2;
			image.rgb.insert(image.rgb.end(), {shade(lower ? (right ? 2u : 3u) : (right ? 1u : 0u)), 0u, 0u});
		}
	}
	return image;
}

static BoardCorners startingAt(BoardCorners corners, const std::size_t first) {
	std::ranges::rotate(corners, corners.begin() + static_cast<std::ptrdiff_t>(first));
	return corners;
}

static Image loadImage(const std::filesystem::path& path) {
	cv::Mat rgb;
	cv::cvtColor(cv::imread(path.string()), rgb, cv::COLOR_BGR2RGB);
	return {.width = rgb.cols, .height = rgb.rows, .rgb = std::vector<std::uint8_t>(rgb.datastart, rgb.dataend)};
}

//! The stones a photo is labelled with: "<photo>.txt", or "board.txt" if all photos of its set show the same board.
static Board loadStones(const std::filesystem::path& photo) {
	std::filesystem::path path = std::filesystem::path(photo).replace_extension(".txt");
	if (!std::filesystem::exists(path)) {
		path = photo.parent_path() / "board.txt";
	}
	Board stones(0);
	EXPECT_TRUE(readBoard(path, stones)) << path;
	return stones;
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

//! One row per line, as the labels: '.' empty, 'B' black, 'W' white. Shows the difference when a test fails.
static std::string toText(const Board& board) {
	std::string text;
	for (unsigned y = 0; y < board.size(); ++y) {
		for (unsigned x = 0; x < board.size(); ++x) {
			switch (board.get({.x = x, .y = y})) {
			case Board::Stone::Empty:
				text += '.';
				break;
			case Board::Stone::Black:
				text += 'B';
				break;
			case Board::Stone::White:
				text += 'W';
				break;
			}
		}
		text += '\n';
	}
	return text;
}

//! A quarter turn counterclockwise: what was at the top right moves to the top left.
static Board turned(const Board& board) {
	const unsigned last = board.size() - 1;
	Board result(board.size());
	for (unsigned x = 0; x <= last; ++x) {
		for (unsigned y = 0; y <= last; ++y) {
			if (const Board::Stone stone = board.get({.x = last - y, .y = x}); stone != Board::Stone::Empty) {
				result.place({.x = x, .y = y}, stone);
			}
		}
	}
	return result;
}

//! The board as text, turned 0 to 3 times. A label doesn't tell from which side the board was photographed.
static std::array<std::string, 4> turns(Board board) {
	std::array<std::string, 4> texts;
	for (std::string& text: texts) {
		text  = toText(board);
		board = turned(board);
	}
	return texts;
}

TEST(BoardReader, FirstCorner_EndsUpTopLeft) {
	BoardReader reader;
	for (std::size_t first = 0; first < CORNERS.size(); ++first) {
		const Reading reading = reader.read(quadrants(), startingAt(CORNERS, first));
		ASSERT_FALSE(reading.board.rgb.empty());
		EXPECT_EQ(reading.board.rgb.front(), shade(first)) << "first corner " << first;
	}
}

TEST(BoardReader, NoBoard_Empty) {
	BoardReader reader;
	EXPECT_TRUE(reader.read(quadrants(), {CORNERS[0], CORNERS[0], CORNERS[1], CORNERS[2]}).board.rgb.empty());           // Same corner twice.
	EXPECT_TRUE(reader.read(quadrants(), {{{10.f, 10.f}, {50.f, 10.f}, {90.f, 10.f}, {50.f, 90.f}}}).board.rgb.empty()); // Three on a line.
	EXPECT_TRUE(reader.read(quadrants(), {{{10.f, 10.f}, {12.f, 10.f}, {12.f, 12.f}, {10.f, 12.f}}}).board.rgb.empty()); // Almost one spot.
	EXPECT_TRUE(reader.read(quadrants(), {{{10.f, 10.f}, {90.f, 10.f}, {50.f, 30.f}, {50.f, 90.f}}}).board.rgb.empty()); // One inside the others.
}

// The sets whose grid is found from every side. Picking the next corner clockwise first turns the board a quarter counterclockwise.
TEST(BoardReader, Photos_GridAndStonesAsLabelled) {
	for (const char* set: {"angled_easy", "empty_angle_none", "empty_angle_small"}) {
		for (const std::filesystem::path& photo: photosIn(set)) {
			const Image frame                               = loadImage(photo);
			const Label label                               = loadLabel(photo);
			const std::array<std::string, 4> labelledStones = turns(loadStones(photo));

			BoardReader reader;
			std::size_t turn = 0; // Of the labelled stones, as read with label.corners[0] first.
			for (std::size_t first = 0; first < label.corners.size(); ++first) {
				SCOPED_TRACE(photo.string() + ", first corner " + std::to_string(first));
				Reading reading;
				for (unsigned frames = 0; frames < BoardReader::STABLE_FRAMES; ++frames) {
					reading = reader.read(frame, startingAt(label.corners, first));
				}
				ASSERT_TRUE(reading.grid.has_value());
				const Grid& grid = *reading.grid;
				EXPECT_EQ(grid.size, label.size);
				EXPECT_LT(grid.intersections[0].x, grid.intersections[1].x);         // Along the first row.
				EXPECT_LT(grid.intersections[0].y, grid.intersections[grid.size].y); // Down to the second.

				const std::string stones = toText(grid.stones);
				if (first == 0) {
					turn = static_cast<std::size_t>(std::ranges::find(labelledStones, stones) - labelledStones.begin());
					ASSERT_LT(turn, labelledStones.size()) << stones; // Reads in no turn as labelled.
				}
				EXPECT_EQ(stones, labelledStones[(turn + first) % labelledStones.size()]);
			}
		}
	}
}

static constexpr BoardCorners GAME_CORNERS{{{723.f, 399.f}, {1300.f, 408.f}, {1386.f, 1032.f}, {667.f, 1029.f}}}; //!< In game_simple/size_9: the camera stood still.

TEST(BoardReader, Game_StoneShowsOnceStable) {
	const std::filesystem::path game              = std::filesystem::path(PATH_TEST_IMG) / "game_simple" / "size_9";
	const Image before                            = loadImage(game / "move_1.png");
	const Image after                             = loadImage(game / "move_2.png");
	const std::array<std::string, 4> stonesBefore = turns(loadStones(game / "move_1.png"));
	const std::array<std::string, 4> stonesAfter  = turns(loadStones(game / "move_2.png"));
	const std::string none                        = toText(Board(9));

	BoardReader reader;
	const auto read = [&reader](const Image& frame, const BoardCorners& corners = GAME_CORNERS) {
		const Reading reading = reader.read(frame, corners);
		return reading.grid ? toText(reading.grid->stones) : std::string("no grid");
	};

	// At first no stones, until seen STABLE_FRAMES frames in a row.
	for (unsigned frames = 1; frames < BoardReader::STABLE_FRAMES; ++frames) {
		EXPECT_EQ(read(before), none);
	}
	const std::string shown = read(before);
	const auto turn         = static_cast<std::size_t>(std::ranges::find(stonesBefore, shown) - stonesBefore.begin());
	ASSERT_LT(turn, stonesBefore.size()) << shown;

	// A single frame changes nothing.
	EXPECT_EQ(read(after), stonesBefore[turn]);
	EXPECT_EQ(read(before), stonesBefore[turn]);

	for (unsigned frames = 1; frames < BoardReader::STABLE_FRAMES; ++frames) {
		EXPECT_EQ(read(after), stonesBefore[turn]);
	}
	EXPECT_EQ(read(after), stonesAfter[turn]);

	// Picked again, never on the same pixels: starts over.
	BoardCorners again = GAME_CORNERS;
	again[0].x += 1.f;
	EXPECT_EQ(read(after, again), none);
}

} // namespace gtest
} // namespace tengen::vision
