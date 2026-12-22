#pragma once

#include "engine/botMove.hpp"
#include "model/player.hpp"

#include <expected>
#include <string>
#include <string_view>

//! Commands and responses of the Go Text Protocol.
namespace tengen::engine::gtp {

using GtpError = std::string; //!< Why a command or response failed.

template <typename T>
using GtpResult = std::expected<T, GtpError>; //!< Value of a command or response, or why it failed.

inline constexpr std::string_view responseEnd = "\n\n"; //!< Every response is terminated by an empty line.

std::string play(const tengen::Player player, const tengen::Coord position, const unsigned boardSize);
std::string pass(const tengen::Player player);
std::string genmove(const tengen::Player player);
std::string boardSize(const unsigned boardSize);
std::string clearBoard();
std::string komi(const float komi);
std::string protocolVersion();
std::string quit();


//! Value of a raw response. Responses read "= value" when the command succeeded and "? reason" when it failed, the reason becomes the error.
GtpResult<std::string> parseResponse(const std::string& raw);

//! Parse the answer of a genmove command. The engine replies with a vertex, "pass" or "resign".
GtpResult<BotMove> parseMove(const std::string& value, const unsigned boardSize);

} // namespace tengen::engine::gtp
