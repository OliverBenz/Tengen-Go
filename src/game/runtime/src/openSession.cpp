#include "openSession.hpp"

#include "core/gameEvent.hpp"

namespace tengen::app {

OpenSession::OpenSession(const GameConfig& config)
    : m_game(config) {
	// The board takes no moves until the Game signals the start.
	m_gameInfo.reset(config, GameStatus::Ready);

	m_game.subscribeState(this);
	m_gameThread = std::thread([this] { m_game.run(); });

	// Open play has nobody to wait for, so the game starts right away.
	m_game.pushEvent(StartEvent{});
}

OpenSession::~OpenSession() {
	shutdown();
}

GameStatus OpenSession::status() const {
	std::lock_guard<std::mutex> lock(m_stateMutex);
	return m_gameInfo.getStatus();
}
Board OpenSession::board() const {
	std::lock_guard<std::mutex> lock(m_stateMutex);
	return m_gameInfo.getBoard();
}
Player OpenSession::currentPlayer() const {
	std::lock_guard<std::mutex> lock(m_stateMutex);
	return m_gameInfo.getPlayer();
}
std::vector<GameMove> OpenSession::movesSince(const unsigned moveId) const {
	std::lock_guard<std::mutex> lock(m_stateMutex);
	return m_gameInfo.getMovesSince(moveId);
}
std::optional<GameMove> OpenSession::lastMove() const {
	std::lock_guard<std::mutex> lock(m_stateMutex);
	return m_gameInfo.getLastMove();
}
std::optional<Player> OpenSession::localPlayer() const {
	return std::nullopt; // We play both sides.
}

void OpenSession::tryPlace(const unsigned x, const unsigned y) {
	m_game.pushEvent(PutStoneEvent{currentPlayer(), Coord{x, y}});
}
void OpenSession::tryPass() {
	m_game.pushEvent(PassEvent{currentPlayer()});
}
void OpenSession::tryResign() {
	m_game.pushEvent(ResignEvent{currentPlayer()});
}
void OpenSession::shutdown() {
	m_game.pushEvent(ShutdownEvent{});
	if (m_gameThread.joinable()) {
		m_gameThread.join();
	}
	m_game.unsubscribeState(this);
}

void OpenSession::subscribe(IAppSignalListener* listener, AppSignalMask signalMask) {
	m_eventHub.subscribe(listener, signalMask);
}

void OpenSession::unsubscribe(IAppSignalListener* listener) {
	m_eventHub.unsubscribe(listener);
}

void OpenSession::onGameStart(const GameConfig& config) {
	bool started = false;
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		started = m_gameInfo.update(config);
	}

	if (!started) {
		return;
	}

	m_eventHub.signal(AS_BoardChange | AS_PlayerChange | AS_StateChange);
}

void OpenSession::onGameDelta(const GameDelta& delta) {
	bool applied = false;
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		applied = m_gameInfo.update(delta);
	}

	if (!applied) {
		return;
	}

	if (std::holds_alternative<Place>(delta.move.action)) {
		m_eventHub.signal(AS_BoardChange | AS_PlayerChange | AS_StonePlaced | AS_NewMove);
	} else {
		m_eventHub.signal(AS_PlayerChange | AS_NewMove);
	}
}

void OpenSession::onGameEnd(const GameResult& result) {
	bool ended = false;
	{
		std::lock_guard<std::mutex> lock(m_stateMutex);
		ended = m_gameInfo.update(result);
	}

	if (!ended) {
		return;
	}

	m_eventHub.signal(AS_StateChange);
}

} // namespace tengen::app
