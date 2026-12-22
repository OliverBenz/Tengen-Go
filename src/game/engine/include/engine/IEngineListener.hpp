#pragma once

#include "engine/botMove.hpp"

#include <string>

namespace tengen::engine {

//! Callback interface invoked on the engine's request thread.
//! \note Keep handlers lightweight.
class IEngineListener {
public:
	virtual ~IEngineListener() = default;

	virtual void onEngineReady()                           = 0;
	virtual void onMoveGenerated(const BotMove& move)      = 0; //!< The engine already played the move on its own board.
	virtual void onEngineFailed(const std::string& reason) = 0; //!< Failed to start or to produce a move.
};

} // namespace tengen::engine
