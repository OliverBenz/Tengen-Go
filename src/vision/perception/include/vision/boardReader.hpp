#pragma once

#include "vision/boardWarp.hpp"
#include "vision/image.hpp"

#include <memory>
#include <vector>

namespace tengen::vision {

namespace core {
class StoneClassifier;
struct BoardGeometry;
} // namespace core

enum class Stone {
	Empty,
	Black,
	White
};

//! What a frame shows of the board within the picked corners.
struct BoardReading {
	Image board{};                      //!< The first corner at the top left, as warpPickedBoard. Only warped if no grid was found.
	unsigned size{0};                   //!< Lines per side. 0 if no grid was found.
	std::vector<Point> intersections{}; //!< In board image coordinates.
	std::vector<Stone> stones{};        //!< One per intersection. Steady over a few frames, at first all empty.
};

//! Reads the grid and the stones of the board on frames. One read at a time.
//! Keeps the grid once found, so a hand over the board does not move it.
class BoardReader {
public:
	BoardReader(); //!< \throws std::runtime_error if the stone classifier does not load.
	~BoardReader();

	//! Empty board image if the corners span no board, see warpPickedBoard.
	BoardReading read(const Image& frame, const BoardCorners& corners);

private:
	struct DebouncedStone;

	std::unique_ptr<core::StoneClassifier> m_classifier;

	BoardCorners m_corners{};                    //!< The grid belongs to these.
	std::unique_ptr<core::BoardGeometry> m_grid; //!< Kept until the corners change. Null until found.
	std::vector<DebouncedStone> m_stones;        //!< One per intersection of the grid.
};

} // namespace tengen::vision
