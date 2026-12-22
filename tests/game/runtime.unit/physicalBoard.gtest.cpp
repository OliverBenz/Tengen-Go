#include "tengen/physicalBoard.hpp"

#include <gtest/gtest.h>

#include <optional>
#include <utility>
#include <vector>

namespace tengen::gtest {

namespace {

//! Plays nothing itself: the tests set its state and read the moves it was offered.
class FakeSession final : public app::IGameSession {
public:
	using Move = std::pair<unsigned, unsigned>;

	GameStatus gameStatus{GameStatus::Active};
	Board gameBoard{9u};
	Player toMove{Player::Black};
	std::optional<Player> local{Player::Black};
	std::vector<Move> offered;

	GameStatus status() const override {
		return gameStatus;
	}
	Board board() const override {
		return gameBoard;
	}
	Player currentPlayer() const override {
		return toMove;
	}
	std::vector<GameMove> movesSince(unsigned) const override {
		return {};
	}
	std::optional<GameMove> lastMove() const override {
		return std::nullopt;
	}
	std::optional<Player> localPlayer() const override {
		return local;
	}

	void tryPlace(const unsigned x, const unsigned y) override {
		offered.emplace_back(x, y);
	}
	void tryPass() override {
	}
	void tryResign() override {
	}
	void shutdown() override {
	}

	void subscribe(app::IAppSignalListener*, app::AppSignalMask) override {
	}
	void unsubscribe(app::IAppSignalListener*) override {
	}
};

class PhysicalBoardTest : public ::testing::Test {
protected:
	using Moves = std::vector<FakeSession::Move>;

	//! The camera shows the board long enough for a new stone to settle.
	void see(const Board& board) {
		for (unsigned i = 0; i < app::PhysicalBoard::SETTLE_BOARDS; ++i) {
			physical.tryPlaceFrom(board);
		}
	}

	FakeSession game;
	app::PhysicalBoard physical{game};
	Board real{9u}; //!< What lies on the table.
};

} // namespace

TEST_F(PhysicalBoardTest, OffersNewStone) {
	see(real);
	real.place({3u, 5u}, Board::Stone::Black);
	see(real);
	EXPECT_EQ(game.offered, (Moves{{3u, 5u}}));
}

TEST_F(PhysicalBoardTest, WaitsForTheStoneToSettle) {
	see(real);
	real.place({3u, 5u}, Board::Stone::Black);
	for (unsigned i = 1; i < app::PhysicalBoard::SETTLE_BOARDS; ++i) {
		physical.tryPlaceFrom(real);
	}
	EXPECT_TRUE(game.offered.empty());

	physical.tryPlaceFrom(real);
	EXPECT_EQ(game.offered, (Moves{{3u, 5u}}));
}

TEST_F(PhysicalBoardTest, StartsOverWhenTheBoardIsCovered) {
	see(real);
	real.place({3u, 5u}, Board::Stone::Black);
	for (unsigned i = 1; i < app::PhysicalBoard::SETTLE_BOARDS; ++i) {
		physical.tryPlaceFrom(real);
	}
	physical.tryPlaceFrom(Board{0u}); // A hand over it.
	for (unsigned i = 1; i < app::PhysicalBoard::SETTLE_BOARDS; ++i) {
		physical.tryPlaceFrom(real);
	}
	EXPECT_TRUE(game.offered.empty());
}

TEST_F(PhysicalBoardTest, HasToMatchFirst) {
	real.place({3u, 5u}, Board::Stone::Black); // Left from the last game.
	see(real);
	EXPECT_TRUE(game.offered.empty());
}

TEST_F(PhysicalBoardTest, OffersRefusedMoveAgainOnlyOnceTakenBack) {
	see(real);
	real.place({3u, 5u}, Board::Stone::Black);
	see(real);
	see(real);
	EXPECT_EQ(game.offered.size(), 1u); // The game's board did not change: refused.

	real.remove({3u, 5u});
	see(real);
	real.place({3u, 5u}, Board::Stone::Black);
	see(real);
	EXPECT_EQ(game.offered.size(), 2u);
}

TEST_F(PhysicalBoardTest, WaitsForOpponentStone) {
	see(real);
	game.gameBoard.place({2u, 2u}, Board::Stone::White); // The opponent played, the real board lacks the stone.

	real.place({3u, 5u}, Board::Stone::Black);
	see(real);
	real.place({2u, 2u}, Board::Stone::White);
	see(real); // Only our stone is new, but the boards never matched.
	EXPECT_TRUE(game.offered.empty());

	real.remove({3u, 5u});
	see(real);
	real.place({3u, 5u}, Board::Stone::Black);
	see(real);
	EXPECT_EQ(game.offered, (Moves{{3u, 5u}}));
}

TEST_F(PhysicalBoardTest, IgnoresLeftoverCapturedStone) {
	game.local = std::nullopt; // Open play.
	game.gameBoard.place({0u, 0u}, Board::Stone::White);
	game.gameBoard.place({1u, 0u}, Board::Stone::Black);
	real = game.gameBoard;
	see(real);

	real.place({0u, 1u}, Board::Stone::Black); // Captures the corner stone, which is not taken off yet.
	see(real);
	EXPECT_EQ(game.offered, (Moves{{0u, 1u}}));

	game.gameBoard.place({0u, 1u}, Board::Stone::Black); // Accepted.
	game.gameBoard.remove({0u, 0u});
	game.toMove = Player::White;
	see(real);
	EXPECT_EQ(game.offered.size(), 1u); // The leftover stone is no move.

	real.remove({0u, 0u});
	see(real);
	real.place({4u, 4u}, Board::Stone::White);
	see(real);
	EXPECT_EQ(game.offered, (Moves{{0u, 1u}, {4u, 4u}}));
}

TEST_F(PhysicalBoardTest, OffersOnlyOnOurTurn) {
	see(real);
	game.toMove = Player::White;
	real.place({2u, 2u}, Board::Stone::White);
	see(real); // The opponent's to play.
	EXPECT_TRUE(game.offered.empty());
}

TEST_F(PhysicalBoardTest, WaitsForGameStart) {
	game.gameStatus = GameStatus::Ready; // E.g. the engine is still loading.
	see(real);
	real.place({3u, 5u}, Board::Stone::Black);
	see(real);
	EXPECT_TRUE(game.offered.empty());

	game.gameStatus = GameStatus::Active;
	see(real);
	EXPECT_EQ(game.offered, (Moves{{3u, 5u}}));
}

} // namespace tengen::gtest
