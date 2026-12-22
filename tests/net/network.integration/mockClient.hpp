#pragma once

#include "network/client.hpp"

namespace tengen::gtest {

class MockClient : public network::IClientHandler {
public:
	MockClient();
	~MockClient() override;

	void disconnect();
	void chat(const std::string& message);
	void tryPlace(unsigned x, unsigned y);

public:
	void onConnecting() override;
	void onWelcome(std::optional<Player> player) override;
	void onGameStart(const GameConfig& config) override;
	void onGameDelta(const GameDelta& delta) override;
	void onGameEnd(const GameResult& result) override;
	void onChatMessage(const ChatMessage& chat) override;
	void onDisconnected(network::DisconnectReason reason) override;

private:
	network::Client m_network;
};

} // namespace tengen::gtest
