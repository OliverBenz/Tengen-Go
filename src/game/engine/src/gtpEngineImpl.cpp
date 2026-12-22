#include "gtpEngineImpl.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <filesystem>
#include <format>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace tengen::engine {

bool GtpEngine::Implementation::registerListener(IEngineListener* listener) {
	if (m_listener) {
		return false;
	}
	m_listener = listener;
	return true;
}

void GtpEngine::Implementation::start(Launch command, const GameConfig& gameConfig, const tengen::Player botColour) {
	assert(!m_running); // Starting twice would strand the engine that is already up.
	m_gameConfig = gameConfig;
	m_botColour  = botColour;

	// Bringing an engine up can cost seconds, so it is a request like any other.
	m_running      = true;
	m_engineThread = std::thread([this] { engineLoop(); });
	post([this, command = std::move(command)] {
		const auto ready = launch(command).and_then([&] { return setupGame(command.setupCommands); });
		if (!canNotify()) {
			return;
		}
		if (ready) {
			m_listener->onEngineReady();
		} else {
			m_listener->onEngineFailed(ready.error());
		}
	});
}

void GtpEngine::Implementation::stop() {
	// Under the lock: it ends the engine loop and silences answers dying on the pipes killed below.
	{
		std::lock_guard<std::mutex> lock(m_requestMutex);
		m_running = false;
	}
	m_requestReady.notify_one();

	// Do not wait for the answer: a request may still be blocking on the pipe.
	m_process.sendLine(gtp::quit());
	m_process.stop();

	if (m_engineThread.joinable()) {
		m_engineThread.join();
	}
}

bool GtpEngine::Implementation::isRunning() const {
	return m_running;
}

bool GtpEngine::Implementation::place(const tengen::Coord pos) {
	return sendCommand(gtp::play(opponent(m_botColour), pos, m_gameConfig.boardSize)).has_value();
}

bool GtpEngine::Implementation::pass() {
	return sendCommand(gtp::pass(opponent(m_botColour))).has_value();
}

void GtpEngine::Implementation::genmove() {
	post([this] {
		// The engine plays the move on its own board, so it must not be relayed back with place().
		const auto move = sendCommand(gtp::genmove(m_botColour)).and_then([this](const std::string& value) {
			return gtp::parseMove(value, m_gameConfig.boardSize);
		});

		if (!canNotify()) {
			return;
		}

		if (move) {
			m_listener->onMoveGenerated(*move);
		} else {
			m_listener->onEngineFailed(move.error());
		}
	});
}

void GtpEngine::Implementation::post(std::function<void()> request) {
	{
		std::lock_guard<std::mutex> lock(m_requestMutex);
		if (!m_running) {
			return; // Stopped. No thread left to run it, and nothing to answer with.
		}

		assert(!m_pendingRequest); // One request in flight at a time.
		m_pendingRequest = std::move(request);
	}
	m_requestReady.notify_one();
}

void GtpEngine::Implementation::engineLoop() {
	while (true) {
		std::function<void()> request;
		{
			std::unique_lock<std::mutex> lock(m_requestMutex);
			m_requestReady.wait(lock, [this] { return m_pendingRequest || !m_running; });
			if (!m_running) {
				return;
			}
			request          = std::move(m_pendingRequest);
			m_pendingRequest = nullptr;
		}

		// Outside the lock: the request blocks on the engine, and its answer may post the next one.
		request();
	}
}

bool GtpEngine::Implementation::canNotify() const {
	return m_running && m_listener;
}

gtp::GtpResult<void> GtpEngine::Implementation::launch(const Launch& command) {
	std::error_code ec;
	const auto exists  = [&ec](const std::string& file) { return std::filesystem::exists(file, ec); };
	const auto missing = std::ranges::find_if_not(command.requiredFiles, exists);
	if (missing != command.requiredFiles.end()) {
		return std::unexpected(std::format("Missing engine file: {}", *missing));
	}

	if (!m_process.start(command.argv, command.logFile)) {
		return std::unexpected("Cannot start the engine process");
	}

	// Starting the process succeeds even when it is not an engine. Only an answer proves GTP.
	if (const auto response = sendCommand(gtp::protocolVersion()); !response) {
		m_process.stop();
		return std::unexpected(response.error());
	}
	return {};
}

gtp::GtpResult<void> GtpEngine::Implementation::setupGame(const std::vector<std::string>& engineCommands) {
	std::vector<std::string> commands{gtp::boardSize(m_gameConfig.boardSize), gtp::clearBoard()};
	commands.append_range(engineCommands);
	commands.push_back(gtp::komi(m_gameConfig.rules.komi)); // The only rule GTP itself knows. Last, as an engine may reset it along with its own rules.

	// Send commands in order
	for (const auto& command: commands) {
		if (const auto response = sendCommand(command); !response) {
			return std::unexpected(response.error());
		}
	}
	return {};
}

gtp::GtpResult<std::string> GtpEngine::Implementation::sendCommand(const std::string& command) {
	const auto raw = m_process.sendLine(command) ? m_process.readUntil(gtp::responseEnd) : std::nullopt;
	if (!raw) {
		return std::unexpected(std::format("No response to: {}", command));
	}
	return gtp::parseResponse(*raw);
}

} // namespace tengen::engine
