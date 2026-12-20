#include "tengen/sessionManager.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <thread>
#include <variant>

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

//! Waits until the game holds this many moves. False if it never does.
static bool waitForMoves(app::SessionManager& sessions, const std::size_t count) {
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
	while (sessions.game()->movesSince(0u).size() != count) {
		if (std::chrono::steady_clock::now() > deadline) {
			return false;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds{1}); // The game runs in its own thread.
	}
	return true;
}

TEST(SessionManagerTest, GameKeepsItsMoves) {
	const GameConfig config{.boardSize = 9u, .rules = fromRuleSet(RuleSet::Japanese)};
	app::SessionManager sessions;
	sessions.startOpen(config);
	EXPECT_TRUE(sessions.game()->movesSince(0u).empty());
	EXPECT_FALSE(sessions.game()->lastMove());

	sessions.game()->tryPlace(3u, 5u);
	ASSERT_TRUE(waitForMoves(sessions, 1u));
	sessions.game()->tryPlace(3u, 5u); // Occupied: refused, so it is no move.
	sessions.game()->tryPass();
	ASSERT_TRUE(waitForMoves(sessions, 2u));

	const auto moves = sessions.game()->movesSince(0u);
	EXPECT_EQ(moves[0].moveId, 1u);
	EXPECT_EQ(moves[0].player, Player::Black);
	const auto* place = std::get_if<Place>(&moves[0].action);
	ASSERT_NE(place, nullptr);
	EXPECT_EQ(place->coord, (Coord{3u, 5u}));
	EXPECT_EQ(moves[1].moveId, 2u);
	EXPECT_EQ(moves[1].player, Player::White);
	EXPECT_TRUE(std::holds_alternative<Pass>(moves[1].action));

	// Only the moves after the given one.
	const auto sincePass = sessions.game()->movesSince(1u);
	ASSERT_EQ(sincePass.size(), 1u);
	EXPECT_EQ(sincePass[0].moveId, 2u);
	EXPECT_TRUE(sessions.game()->movesSince(2u).empty());
	EXPECT_TRUE(sessions.game()->movesSince(5u).empty());

	const auto lastMove = sessions.game()->lastMove();
	ASSERT_TRUE(lastMove);
	EXPECT_EQ(lastMove->moveId, 2u);
	EXPECT_TRUE(std::holds_alternative<Pass>(lastMove->action));

	// A new game starts without moves.
	sessions.startOpen(config);
	EXPECT_TRUE(sessions.game()->movesSince(0u).empty());
	EXPECT_FALSE(sessions.game()->lastMove());
}

} // namespace tengen::gtest
