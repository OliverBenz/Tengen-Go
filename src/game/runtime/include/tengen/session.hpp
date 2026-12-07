#pragma once

#include "tengen/IChatSession.hpp"
#include <array>
#include <variant>

namespace tengen {

// I'm thinking the session should become more general. The 3 sessions we currently manage are just variations of one generic.
// What we have is 2 players playing a game of go. The game can run locally in front of us or remotely over the network.
//  - Network game would be Players<Local, Network> with Authority<Network>
//  - Local game would be   Players<Local, Local>   with Authority<Local>
//  - Bot game would be     Players<Local, Bot>     with Authority<Local>
// and we could extend to other things like
//  - Observer are           Players<Network, Network> with Authority<Network>
//  - Bot vs Bot simulations Players<Bot, Bot>         with Authority<Local>
//  - Bot hosted remotely    Players<Bot, Local>       with Authority<Network>
//
// Further, we will be able to mirror the moves using a robot arm and use the camera as an input given our vision module.
// This may be stored in this session or somewhere else. We may want to say "Player has Vision" or "Bot has Robot arm" but probably best to just keep these components in this class for now?
//
class Session {
public:
	using Player    = std::variant<LocalPlayer, BotPlayer, NetworkPlayer>;
	using Authority = std::variant<LocalAuthority, NetworkAuthority>;

	Session(Authority authority, std::array<Player, 2> players);

	app::IChatSession* chat(); //!< Not null if chatting is enabled.

private:
	Authority m_game;
	std::array<Player, 2> m_players;

	app::SessionGameInfo m_gameInfo{};
	EventHub m_eventHub{};

	std::optional<PhysicalBoard> m_physicalBoard; //!< Physical controls (Vision + Robot Arm).
}


} // namespace tengen
