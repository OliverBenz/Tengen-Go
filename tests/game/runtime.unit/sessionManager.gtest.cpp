#include "tengen/sessionManager.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <thread>

namespace tengen::gtest {

//! Reads the real board again and again like the camera, until the game shows the same. False if it never does.
static bool readUntilSynced(app::SessionManager& sessions, const Board& real) {
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
	while (sessions.game()->board() != real) {
		if (std::chrono::steady_clock::now() > deadline) {
			return false;
		}
		sessions.physicalBoard()->tryPlaceFrom(real);
		std::this_thread::sleep_for(std::chrono::milliseconds{1}); // The game runs in its own thread.
	}
	sessions.physicalBoard()->tryPlaceFrom(real);
	return true;
}

TEST(SessionManagerTest, CameraPlaysInTheActiveSession) {
	const GameConfig config{.boardSize = 9u, .rules = fromRuleSet(RuleSet::Japanese)};
	app::SessionManager sessions;
	Board real{9u};
	EXPECT_FALSE(sessions.physicalBoard()); // No session yet.

	sessions.startOpen(config);
	ASSERT_TRUE(readUntilSynced(sessions, real));
	real.place({3u, 5u}, Board::Stone::Black);
	EXPECT_TRUE(readUntilSynced(sessions, real));
	real.place({4u, 4u}, Board::Stone::White);
	EXPECT_TRUE(readUntilSynced(sessions, real));

	// The next game starts from an empty board, whatever still lies on the real one.
	sessions.startOpen(config);
	sessions.physicalBoard()->tryPlaceFrom(real);
	real = Board{9u};
	ASSERT_TRUE(readUntilSynced(sessions, real));
	real.place({2u, 2u}, Board::Stone::Black);
	EXPECT_TRUE(readUntilSynced(sessions, real));
}

} // namespace tengen::gtest
