#include "core/eventHub.hpp"

#include <algorithm>

namespace tengen {

void EventHub::subscribe(IGameSignalListener* listener, uint64_t signalMask) {
	std::lock_guard<std::mutex> lock(m_listenerMutex);

	m_signalListeners.push_back({listener, signalMask});
}

void EventHub::unsubscribe(IGameSignalListener* listener) {
	std::lock_guard<std::mutex> lock(m_listenerMutex);

	std::erase_if(m_signalListeners, [&](const SignalListenerEntry& e) { return e.listener == listener; });
}

void EventHub::subscribe(IGameStateListener* listener) {
	std::lock_guard<std::mutex> lock(m_listenerMutex);

	m_stateListeners.push_back({listener});
}

void EventHub::unsubscribe(IGameStateListener* listener) {
	std::lock_guard<std::mutex> lock(m_listenerMutex);

	std::erase_if(m_stateListeners, [&](const StateListenerEntry& e) { return e.listener == listener; });
}

void EventHub::signal(GameSignal signal) {
	std::lock_guard<std::mutex> lock(m_listenerMutex);

	for (const auto& [listener, signalMask]: m_signalListeners) {
		if (signalMask & signal) {
			// Listener callbacks run on the caller thread; keep them light.
			listener->onGameEvent(signal);
		}
	}
}

void EventHub::signalStart(const GameConfig& config) {
	std::lock_guard<std::mutex> lock(m_listenerMutex);

	for (const auto& entry: m_stateListeners) {
		entry.listener->onGameStart(config);
	}
}

void EventHub::signalDelta(const GameDelta& delta) {
	std::lock_guard<std::mutex> lock(m_listenerMutex);

	for (const auto& entry: m_stateListeners) {
		entry.listener->onGameDelta(delta);
	}
}

void EventHub::signalEnd(const GameResult& result) {
	std::lock_guard<std::mutex> lock(m_listenerMutex);

	for (const auto& entry: m_stateListeners) {
		entry.listener->onGameEnd(result);
	}
}

} // namespace tengen
