#include "vision/boardReader.hpp"
#include "core/serializer.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <format>

namespace tengen::vision::gtest {

static constexpr BoardCorners CORNERS{{{435.f, 346.f}, {1040.f, 337.f}, {1137.f, 870.f}, {381.f, 932.f}}};
static constexpr const char* PHOTOS = PATH_TEST_IMG "game_simple/size_13";

static cv::Mat loadPhoto(const unsigned move) {
	return cv::imread((std::filesystem::path(PHOTOS) / std::format("move_{}.png", move)).string());
}

static Board loadBoard(const unsigned move) {
	return readBoard(std::filesystem::path(PHOTOS) / std::format("move_{}.txt", move)).value_or(Board{13u});
}

static Image toImage(const cv::Mat& image) {
	return {.width = image.cols, .height = image.rows, .data = {image.datastart, image.dataend}};
}

//! The photo with a hand over the lower left of the board, its right edge at x.
static Image withHand(const cv::Mat& photo, const int x) {
	cv::Mat image = photo.clone();
	cv::rectangle(image, cv::Rect(x - 150, 650, 150, 200), cv::Scalar(80, 110, 160), cv::FILLED);
	return toImage(image);
}

namespace {

//! Frames come at 10 a second, as the reader expects.
class BoardReaderTest : public ::testing::Test {
protected:
	BoardReading read(const Image& frame) {
		return m_reader.read(frame, CORNERS);
	}

	BoardReader m_reader;
};

} // namespace

//! A hand slides in from the left, holds still while the stone is placed, then leaves.
TEST_F(BoardReaderTest, ReadsNoStonesWhileAHandIsOverTheBoard) {
	const cv::Mat before = loadPhoto(0);
	const cv::Mat after  = loadPhoto(1); // One black stone, top right.
	ASSERT_FALSE(before.empty() || after.empty());

	for (int frame = 0; frame < 10; ++frame) {
		ASSERT_EQ(read(toImage(before)).board, Board{13u});
	}
	int handX = 380; // Just left of the board.
	for (int frame = 0; frame < 10; ++frame, handX += 15) {
		read(withHand(before, handX)); // Covered once far enough in.
	}
	for (int frame = 0; frame < 10; ++frame) { // Well below the frames a still view takes to become the clear board.
		const BoardReading reading = read(withHand(after, handX));
		ASSERT_TRUE(reading.covered) << "holding still, frame " << frame;
		ASSERT_EQ(reading.board.size(), 0u);
	}

	Board board{0u};
	for (int frame = 0; frame < 10; ++frame) {
		board = read(toImage(after)).board;
	}
	EXPECT_EQ(board, loadBoard(1));
}

//! Many stones at once, as after captures, look like something over the board until they stay.
TEST_F(BoardReaderTest, TakesAChangedBoardOnceItStays) {
	const cv::Mat before = loadPhoto(0);
	const cv::Mat after  = loadPhoto(10);
	ASSERT_FALSE(before.empty() || after.empty());

	for (int frame = 0; frame < 10; ++frame) {
		ASSERT_EQ(read(toImage(before)).board, Board{13u});
	}
	for (int frame = 0; frame < 15; ++frame) {
		ASSERT_TRUE(read(toImage(after)).covered) << "frame " << frame;
	}

	Board board{0u};
	for (int frame = 0; frame < 20; ++frame) {
		board = read(toImage(after)).board;
	}
	EXPECT_EQ(board, loadBoard(10));
}

//! Stones placed one after the other are no hand, however many there are by now.
TEST_F(BoardReaderTest, SingleStonesDoNotAddUpToAHand) {
	for (unsigned move = 0; move <= 8; ++move) {
		const cv::Mat photo = loadPhoto(move);
		ASSERT_FALSE(photo.empty());
		for (int frame = 0; frame < 25; ++frame) { // Long enough to become the clear board.
			ASSERT_FALSE(read(toImage(photo)).covered) << "move " << move << ", frame " << frame;
		}
	}
}

//! Frames before and after a hand do not add up to a trusted stone.
TEST_F(BoardReaderTest, CountsStonesAnewAfterAHand) {
	const cv::Mat before = loadPhoto(0);
	const cv::Mat after  = loadPhoto(1);
	ASSERT_FALSE(before.empty() || after.empty());

	for (int frame = 0; frame < 10; ++frame) {
		read(toImage(before));
	}
	for (int frame = 0; frame < 4; ++frame) { // One short of trusting the new stone.
		read(toImage(after));
	}
	ASSERT_TRUE(read(withHand(after, 700)).covered);
	EXPECT_EQ(read(toImage(after)).board, Board{13u});
}

TEST_F(BoardReaderTest, ForgetsTheStones) {
	const cv::Mat photo = loadPhoto(1);
	ASSERT_FALSE(photo.empty());
	for (int frame = 0; frame < 10; ++frame) {
		read(toImage(photo));
	}
	ASSERT_EQ(read(toImage(photo)).board, loadBoard(1));

	m_reader.forget();
	EXPECT_EQ(read(toImage(photo)).board, Board{13u}); // One frame cannot show a stone yet.
}

//! A missing frame, e.g. while the camera restarts, reads nothing and keeps the stones.
TEST_F(BoardReaderTest, EmptyFrame_ReadsNothing) {
	const cv::Mat photo = loadPhoto(1);
	ASSERT_FALSE(photo.empty());
	for (int frame = 0; frame < 10; ++frame) {
		read(toImage(photo));
	}

	const BoardReading reading = read({});
	EXPECT_TRUE(reading.image.data.empty());
	EXPECT_EQ(reading.board.size(), 0u);
	EXPECT_EQ(read(toImage(photo)).board, loadBoard(1));
}

} // namespace tengen::vision::gtest
