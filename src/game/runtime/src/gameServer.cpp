#include "tengen/gameServer.hpp"

#include "core/game.hpp"
#include "logging.hpp"

#include <cassert>
#include <format>
#include <utility>

namespace tengen::app {

static constexpr char LOG_REC_PUT[]    = "[GameServer] Received Event 'Put'    from player {} at ({}, {}).";
static constexpr char LOG_REC_PASS[]   = "[GameServer] Received Event 'Pass'   from Player {}.";
static constexpr char LOG_REC_RESIGN[] = "[GameServer] Received Event 'Resign' from Player {}.";

GameServer::GameServer(const GameConfig& config, const Player firstPlayer)
    : m_game(config) {
	m_server.setFirstSeat(firstPlayer == Player::Black ? network::Seat::Black : network::Seat::White);
}

GameServer::~GameServer() {
	stop();
}

bool GameServer::start() {
	if (!m_server.registerHandler(this)) {
		Logger().Log(Logging::LogLevel::Warning, "[GameServer] Server handler already registered. Start ignored.");
		return false;
	}
	m_game.subscribeState(this);

	m_gameThread = std::thread([this] { m_game.run(); }); // Start message loop but don't send the game start event yet.
	if (!m_server.start()) {
		Logger().Log(Logging::LogLevel::Error, "[GameServer] Network listener failed to start.");
		stop();
		return false;
	}
	return true;
}

void GameServer::stop() {
	if (m_gameThread.joinable()) {
		m_game.pushEvent(ShutdownEvent{});
	}

	m_server.stop();
	m_game.unsubscribeState(this);

	if (m_gameThread.joinable()) {
		m_gameThread.join();
	}
	m_seated.clear();
}

void GameServer::onPlayerJoined(const Player player) {
	Logger().Log(Logging::LogLevel::Info, std::format("[GameServer] Player {} joined.", toString(player)));

	// TODO: Handle reconnect. A returning player takes the seat back, and the Game ignores the second start.
	m_seated.insert(player);
	if (m_seated.size() == 2) {
		m_game.pushEvent(StartEvent{});
	}
}

void GameServer::onPlayerLeft(const Player player) {
	// TODO: Not handled for now. No timing in game.
	Logger().Log(Logging::LogLevel::Info, std::format("[GameServer] Player {} left.", toString(player)));

	m_seated.erase(player);
}

void GameServer::onPlace(const Player player, const Coord c) {
	Logger().Log(Logging::LogLevel::Info, std::format(LOG_REC_PUT, std::to_underlying(player), c.x, c.y));

	m_game.pushEvent(PutStoneEvent{player, c});
}

void GameServer::onPass(const Player player) {
	Logger().Log(Logging::LogLevel::Info, std::format(LOG_REC_PASS, std::to_underlying(player)));

	m_game.pushEvent(PassEvent{player});
}

void GameServer::onResign(const Player player) {
	Logger().Log(Logging::LogLevel::Info, std::format(LOG_REC_RESIGN, std::to_underlying(player)));

	m_game.pushEvent(ResignEvent{player});
}

void GameServer::onChat(const Player player, const std::string& message) {
	ChatMessage chat{.messageId = static_cast<unsigned>(m_chatHistory.size()) + 1u, .player = player, .text = message};
	if (!m_server.broadcast(network::ServerChat{chat})) {
		Logger().Log(Logging::LogLevel::Warning, std::format("[GameServer] Chat from player {} dropped (too long or server stopping).", toString(player)));
		return;
	}
	m_chatHistory.push_back(std::move(chat));
}

void GameServer::onGameStart(const GameConfig& config) {
	m_server.broadcast(network::ServerGameStart{config});
}

void GameServer::onGameDelta(const GameDelta& delta) {
	m_server.broadcast(network::ServerGameDelta{delta});
}

void GameServer::onGameEnd(const GameResult& result) {
	m_server.broadcast(network::ServerGameEnd{result});
}

} // namespace tengen::app
