#pragma once

#include "model/board.hpp"
#include "model/coordinate.hpp"
#include "tengen/IGameSession.hpp"

#include <optional>

namespace tengen::app {

//! Plays the moves made on the real board. The game decides whether they count.
class PhysicalBoard {
public:
	static constexpr unsigned SETTLE_BOARDS = 10; //!< Boards in a row that must show the same new stone. One second at 10 boards a second.

	explicit PhysicalBoard(IGameSession& game);

	//! Play the new stone on the camera board once it showed SETTLE_BOARDS times in a row.
	//! The real board must have matched the game since the last move. A board of size 0, e.g. while covered, starts the count over.
	void tryPlaceFrom(const Board& cameraBoard);

private:
	IGameSession& m_game;              //!< The running game. Has to outlive this.
	std::optional<Board> m_lastSynced; //!< The game's board when the real one last matched it. Nullopt: has to match first.
	std::optional<Coord> m_newStone;   //!< The new stone on the last boards, not played yet.
	unsigned m_newStoneSeen{0};        //!< Boards in a row that showed it.
};

} // namespace tengen::app
