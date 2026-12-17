#pragma once

#include "model/board.hpp"
#include "tengen/IGameSession.hpp"

#include <optional>

namespace tengen::app {

//! Plays the moves made on the real board. The game still decides whether they count.
class PhysicalBoard {
public:
	explicit PhysicalBoard(IGameSession& game);

	//! Takes the board the camera sees and plays the new stone on it, if there is one.
	//! The real board has to match the game before each move.
	void tryPlaceFrom(const Board& cameraBoard);

private:
	IGameSession& m_game;              //!< The running game. Has to outlive this.
	std::optional<Board> m_lastSynced; //!< The game's board when the real one last matched it. Nullopt: has to match first.
};

} // namespace tengen::app
