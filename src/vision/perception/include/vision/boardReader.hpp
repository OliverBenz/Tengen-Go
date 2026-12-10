#pragma once

#include "vision/boardWarp.hpp"
#include "vision/image.hpp"

#include <memory>
#include <vector>

namespace tengen::vision {

namespace core {
class StoneClassifier;
}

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
	std::vector<Stone> stones{};        //!< One per intersection.
};

//! Reads the grid and the stones of the board on frames. One read at a time.
class BoardReader {
public:
	BoardReader(); //!< \throws std::runtime_error if the stone classifier does not load.
	~BoardReader();

	//! Empty board image if the corners span no board, see warpPickedBoard.
	BoardReading read(const Image& frame, const BoardCorners& corners);

private:
	std::unique_ptr<core::StoneClassifier> m_classifier;
};

} // namespace tengen::vision
