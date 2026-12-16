#pragma once

#include "model/board.hpp"
#include "vision/boardWarp.hpp"
#include "vision/image.hpp"

#include <memory>
#include <vector>

namespace tengen::vision {

namespace core {
class StoneClassifier;
struct BoardGeometry;
} // namespace core

//! What a frame shows of the board within the picked corners.
struct BoardReading {
	Image image{};                      //!< The board, seen from above.
	std::vector<Point> intersections{}; //!< Where the lines cross in the image, column by column.
	Board board{0u};                    //!< The stones, debounced. Size 0 without a grid.
};

//! Reads the grid and the stones of the board on frames. One read at a time.
//! Keeps the grid once found, so a hand over the board does not move it.
class BoardReader {
public:
	BoardReader(); //!< \throws std::runtime_error if the stone classifier does not load.
	~BoardReader();

	//! The image is empty if the corners span no board.
	BoardReading read(const Image& frame, const BoardCorners& corners);

private:
	struct DebouncedStone;

	std::unique_ptr<core::StoneClassifier> m_classifier;

	BoardCorners m_corners{};                    //!< The grid belongs to these.
	std::unique_ptr<core::BoardGeometry> m_grid; //!< Kept until the corners change. Null until found.
	std::vector<DebouncedStone> m_stones;        //!< One per intersection of the grid.
};

} // namespace tengen::vision
