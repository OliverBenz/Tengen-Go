#include "tengen/physicalBoard.hpp"

#include "core/moveChecker.hpp"

namespace tengen::app {

PhysicalBoard::PhysicalBoard(IGameSession& game)
    : m_game(game) {
}

void PhysicalBoard::tryPlaceFrom(const Board& cameraBoard) {
	// Check if game and camera are synced
	const Board gameBoard = m_game.board();
	if (cameraBoard == gameBoard) {
		m_lastSynced = gameBoard;
		m_newStone.reset();
		return;
	}

	// Camera shows a different board. Is it our new stone?
	const Player player  = m_game.currentPlayer();
	const bool caughtUp  = m_lastSynced == gameBoard;
	const bool isOurTurn = m_game.status() == GameStatus::Active && m_game.localPlayer().value_or(player) == player;
	const auto move      = findMove(gameBoard, cameraBoard, player);
	if (!caughtUp || !isOurTurn || !move) {
		m_newStone.reset();
		return;
	}

	// Play the move once it was seen for a while, e.g. not just a stone held over the board.
	m_newStoneSeen = m_newStone == move ? m_newStoneSeen + 1 : 1;
	m_newStone     = move;
	if (m_newStoneSeen == SETTLE_BOARDS) {
		m_lastSynced.reset(); // Offer it only once.
		m_game.tryPlace(move->x, move->y);
	}
}

} // namespace tengen::app
