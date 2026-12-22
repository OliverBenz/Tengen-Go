#include "gtp.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <charconv>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

namespace tengen::engine::gtp {

static constexpr std::string_view columns = "ABCDEFGHJKLMNOPQRST"; //!< Column letters. GTP skips 'I' so it cannot be confused with 'J'.

//! Convert a player to the GTP colour argument.
static std::string colour(const tengen::Player player) {
	return player == tengen::Player::Black ? "b" : "w";
}

//! Convert a board coordinate to a GTP vertex.
//! \note GTP skips the letter 'I' in the columns and numbers the rows from the bottom up.
static std::string vertex(const tengen::Coord pos, const unsigned boardSize) {
	assert(boardSize <= columns.size() && pos.x < boardSize && pos.y < boardSize);
	return std::string(1, columns[pos.x]) + std::to_string(boardSize - pos.y);
}

//! Convert a GTP vertex, the column letter followed by the row number, to a board coordinate. Nullopt if it is not on the board.
static std::optional<tengen::Coord> coord(const std::string_view text, const unsigned boardSize) {
	assert(boardSize <= columns.size());
	if (text.empty()) {
		return std::nullopt;
	}

	const auto column = columns.find(static_cast<char>(std::toupper(static_cast<unsigned char>(text.front()))));
	if (column == std::string_view::npos || column >= boardSize) {
		return std::nullopt;
	}

	const std::string_view number = text.substr(1u);
	unsigned row                  = 0u;
	const auto [parseEnd, error]  = std::from_chars(number.data(), number.data() + number.size(), row);
	const bool wholeNumber        = error == std::errc{} && parseEnd == number.data() + number.size();
	if (!wholeNumber || row < 1u || row > boardSize) {
		return std::nullopt;
	}
	return tengen::Coord{static_cast<unsigned>(column), boardSize - row};
}

std::string play(const tengen::Player player, const tengen::Coord position, const unsigned boardSize) {
	return std::format("play {} {}", colour(player), vertex(position, boardSize));
}

std::string pass(const tengen::Player player) {
	return std::format("play {} pass", colour(player));
}

std::string genmove(const tengen::Player player) {
	return std::format("genmove {}", colour(player));
}

std::string boardSize(const unsigned boardSize) {
	return std::format("boardsize {}", boardSize);
}

std::string clearBoard() {
	return "clear_board";
}

std::string komi(const float komi) {
	return std::format("komi {}", komi);
}

std::string protocolVersion() {
	return "protocol_version";
}

std::string quit() {
	return "quit";
}

//! Drop the leading and trailing whitespace.
static std::string_view trim(const std::string_view text) {
	constexpr std::string_view whitespace = " \t\r\n";

	const auto first = text.find_first_not_of(whitespace);
	if (first == std::string_view::npos) {
		return {};
	}
	return text.substr(first, text.find_last_not_of(whitespace) - first + 1);
}

//! Compare two keywords ignoring their case. The engine is free to answer in any case.
static bool equalsIgnoreCase(const std::string_view lhs, const std::string_view rhs) {
	const auto sameLetter = [](const char a, const char b) {
		return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
	};
	return std::ranges::equal(lhs, rhs, sameLetter);
}

GtpResult<std::string> parseResponse(const std::string& raw) {
	const std::string_view body = trim(raw);
	if (body.empty()) {
		return std::unexpected("Empty response");
	}

	const bool success = body.front() == '=';
	if (!success && body.front() != '?') {
		return std::unexpected(std::format("Not a GTP response: {}", body));
	}

	// The status may carry the id of the command it answers. We never send one, so this is defensive.
	std::size_t valueStart = 1u;
	while (valueStart < body.size() && std::isdigit(static_cast<unsigned char>(body[valueStart]))) {
		++valueStart;
	}

	auto value = std::string(trim(body.substr(valueStart)));
	if (!success) {
		return std::unexpected(std::move(value));
	}
	return value;
}

GtpResult<BotMove> parseMove(const std::string& value, const unsigned boardSize) {
	if (equalsIgnoreCase(value, "pass")) {
		return tengen::Pass{};
	}
	if (equalsIgnoreCase(value, "resign")) {
		return Resign{};
	}

	if (const auto position = coord(value, boardSize)) {
		return tengen::Place{*position};
	}
	return std::unexpected(std::format("Not a move: {}", value));
}

} // namespace tengen::engine::gtp
