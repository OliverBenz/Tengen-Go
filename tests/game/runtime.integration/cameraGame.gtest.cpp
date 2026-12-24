#include "core/serializer.hpp"
#include "tengen/sessionManager.hpp"
#include "vision/boardReader.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <format>

namespace tengen::gtest {

static vision::Image loadImage(const std::filesystem::path& path) {
	const cv::Mat image = cv::imread(path.string());
	return {.width = image.cols, .height = image.rows, .data = {image.datastart, image.dataend}};
}

//! Plays a photographed game, one photo per move, through the board reader into a real session.
TEST(CameraGame, PlaysAllMoves_Size13) {
	static constexpr unsigned MOVES      = 27;
	static constexpr unsigned MAX_FRAMES = 60; //!< Per photo. More than the reader and the game need to trust a new stone, even after a changed board (photo 19).
	static constexpr vision::BoardCorners CORNERS{{{478.f, 380.f}, {1003.f, 370.f}, {1080.f, 823.f}, {439.f, 874.f}}};
	const auto photos = std::filesystem::path(PATH_TEST_IMG) / "game_simple/size_13";

	vision::BoardReader reader;
	app::SessionManager sessions;
	sessions.startOpen(GameConfig{.boardSize = 13u, .rules = fromRuleSet(RuleSet::Japanese)});

	for (unsigned move = 0; move <= MOVES; ++move) { // Photo 0 shows the empty board.
		SCOPED_TRACE(std::format("move {}", move));

		const vision::Image photo = loadImage(photos / std::format("move_{}.png", move));
		ASSERT_FALSE(photo.data.empty());
		auto expected = readBoard(photos / std::format("move_{}.txt", move));
		ASSERT_TRUE(expected) << expected.error();
		if (move == MOVES) {
			expected->remove({10u, 5u}); // Captured by this move, but still on the board in the photo.
		}

		bool played = false;
		for (unsigned frame = 0; frame < MAX_FRAMES && !played; ++frame) {
			sessions.physicalBoard()->tryPlaceFrom(reader.read(photo, CORNERS).board);
			played = sessions.game()->board() == *expected;
		}
		ASSERT_TRUE(played);
	}
	EXPECT_EQ(sessions.game()->currentPlayer(), Player::White); // Black played first and last.
}

} // namespace tengen::gtest
