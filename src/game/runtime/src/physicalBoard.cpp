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
		return;
	}

	// Camera shows different board. Check if we are synced
	const Player player  = m_game.currentPlayer();
	const bool caughtUp  = m_lastSynced == gameBoard;
	const bool isOurTurn = m_game.status() == GameStatus::Active && m_game.localPlayer().value_or(player) == player;
	if (!caughtUp || !isOurTurn) {
		return;
	}

	// Find the move played on the camera board
	if (const auto move = findMove(gameBoard, cameraBoard, player)) {
		m_lastSynced.reset(); // Offer it only once.
		m_game.tryPlace(move->x, move->y);
	}
}

} // namespace tengen::app
