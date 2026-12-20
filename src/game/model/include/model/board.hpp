#pragma once

#include "model/coordinate.hpp"
#include "model/player.hpp"

#include <cassert>
#include <cstdint>
#include <vector>

namespace tengen {

//! A physical go board of arbitrary size.
class Board {
public:
	enum class Stone : std::uint8_t {
		Empty,
		Black,
		White,
	};

	explicit Board(unsigned size);

	bool place(Coord c, Stone value); //!< Try to place a stone at the given coordinate. False if not free.
	bool remove(Coord c);             //!< Remove the stone at the given coordinate. False if already free.

	bool contains(Coord c) const; //!< True if the coordinate lies on this board.
	Stone get(Coord c) const;     //!< Get the stone at the given position.
	bool isEmpty(Coord c) const;  //!< True if the given coordinate is empty.
	unsigned size() const;        //!< Size of the board.

	bool operator==(const Board&) const = default;

private:
	unsigned m_size{0u};          //!< Board size (typically 9, 13, 19)
	std::vector<Stone> m_board{}; //!< Board data.
};

//! Maps a player color to a stone color.
inline constexpr Board::Stone toStone(const Player player) {
	assert(player == Player::Black || player == Player::White);
	return player == Player::White ? Board::Stone::White : Board::Stone::Black;
}

} // namespace tengen
