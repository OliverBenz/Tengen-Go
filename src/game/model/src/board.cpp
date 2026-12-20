#include "model/board.hpp"

#include <cassert>

namespace tengen {

Board::Board(unsigned size)
    : m_size(size), m_board(static_cast<std::size_t>(size) * size, Stone::Empty) {
}

unsigned Board::size() const {
	return m_size;
}

bool Board::place(Coord c, Stone value) {
	assert(contains(c));           // Game should verify valid coordinate.
	assert(value != Stone::Empty); // Use remove

	if (isEmpty(c)) {
		m_board[c.y * m_size + c.x] = value;
		return true;
	}
	return false;
}

bool Board::remove(Coord c) {
	assert(contains(c)); // Game should verify valid coordinate.

	if (!isEmpty(c)) {
		m_board[c.y * m_size + c.x] = Stone::Empty;
		return true;
	}
	return false;
}

bool Board::contains(const Coord c) const {
	return c.x < m_size && c.y < m_size;
}

Board::Stone Board::get(Coord c) const {
	assert(contains(c)); // Game should verify valid coordinate.
	return m_board[c.y * m_size + c.x];
}

bool Board::isEmpty(Coord c) const {
	assert(contains(c)); // Game should verify valid coordinate.
	return get(c) == Stone::Empty;
}

} // namespace tengen
