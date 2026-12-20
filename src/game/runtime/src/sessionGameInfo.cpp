#include "sessionGameInfo.hpp"
#include "logging.hpp"

#include <algorithm>
#include <ranges>
#include <variant>

namespace tengen::app {

void SessionGameInfo::reset(const GameConfig& config, const GameStatus status) {
	m_config = config;
	m_result = std::nullopt;
	m_status = status;
	m_moves.clear();
	m_player = Player::Black;
	m_board  = Board{config.boardSize};
}

bool SessionGameInfo::update(const GameConfig& config) {
	if (m_status == GameStatus::Active) {
		Logger().Log(Logging::LogLevel::Error, "Received game start while a game is active.");
		return false;
	}

	// TODO: Timer not yet implemented.
	reset(config, GameStatus::Active);
	return true;
}

bool SessionGameInfo::update(const GameDelta& delta) {
	if (!isDeltaApplicable(delta)) {
		return false;
	}

	m_moves.push_back(delta);
	m_player = opponent(delta.move.player); // Players alternate.

	if (const auto* place = std::get_if<Place>(&delta.move.action)) {
		m_board.place(place->coord, toStone(delta.move.player));
		for (const auto c: delta.captures) {
			m_board.remove(c);
		}
	}
	return true;
}

bool SessionGameInfo::update(const GameResult& result) {
	if (m_status != GameStatus::Active) {
		Logger().Log(Logging::LogLevel::Error, "Received game end while no game is active.");
		return false;
	}

	m_result = result;
	m_status = GameStatus::Done;
	return true;
}

const GameConfig& SessionGameInfo::getConfig() const {
	return m_config;
}
const Board& SessionGameInfo::getBoard() const {
	return m_board;
}
GameStatus SessionGameInfo::getStatus() const {
	return m_status;
}
Player SessionGameInfo::getPlayer() const {
	return m_player;
}
std::optional<GameResult> SessionGameInfo::getResult() const {
	return m_result;
}
std::vector<GameMove> SessionGameInfo::getMovesSince(const unsigned moveId) const {
	// Move ids count from 1: the first moveId moves are known.
	auto newer = m_moves | std::views::drop(moveId) | std::views::transform(&GameDelta::move);

	return std::ranges::to<std::vector>(newer);
}
std::optional<GameMove> SessionGameInfo::getLastMove() const {
	return m_moves.empty() ? std::nullopt : std::optional{m_moves.back().move};
}

bool SessionGameInfo::isDeltaApplicable(const GameDelta& delta) const {
	// Check the game status
	if (m_status != GameStatus::Active) {
		Logger().Log(Logging::LogLevel::Error, "Received game update before game is active.");
		return false;
	}

	// Check the move order
	const auto lastMoveId = static_cast<unsigned>(m_moves.size());
	if (delta.move.moveId <= lastMoveId) {
		Logger().Log(Logging::LogLevel::Error, "Game delta sent to client twice.");
		return false;
	} else if (delta.move.moveId > lastMoveId + 1) {
		Logger().Log(Logging::LogLevel::Error, "Game delta missing updates; applying latest update only.");

		// TODO: Query missing move and apply update first.
		return false;
	}

	// Check place action is valid
	if (const auto* place = std::get_if<Place>(&delta.move.action)) {
		// Board does not check coordinates: every one from the wire has to be on it.
		const auto size    = m_board.size();
		const auto onBoard = [size](const Coord c) { return c.x < size && c.y < size; };
		if (!onBoard(place->coord) || !std::ranges::all_of(delta.captures, onBoard)) {
			Logger().Log(Logging::LogLevel::Error, "Game delta coordinate outside the board.");
			return false;
		}
	}

	return true;
}

} // namespace tengen::app
