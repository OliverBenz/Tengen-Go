#pragma once

#include "model/board.hpp"
#include "vision/boardWarp.hpp"
#include "vision/image.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace tengen::vision {

namespace core {
class StoneClassifier;
struct BoardGeometry;
struct RectifiedBoard;
} // namespace core

//! The result of reading one frame.
struct BoardReading {
	Image image{};                      //!< The board, straightened.
	std::vector<Point> intersections{}; //!< The grid intersections in image, column by column. Empty while covered.
	Board board{0u};                    //!< The debounced stones. Size 0 without a grid or while covered.
	bool covered{false};                //!< Something is over the board, e.g. a hand. No stones are read then.
};

//! Turns camera frames into the stones on the board.
//!
//! Each frame: find the grid within the corners (once), check that nothing is over the board,
//! then classify the stones and debounce them. Expects about 10 frames a second, as its waits count frames.
class BoardReader {
public:
	BoardReader(); //!< \throws std::runtime_error if the stone classifier does not load.
	~BoardReader();

	//! Read the board within the corners on the frame. Other corners than last time start over.
	//! \returns an empty image if the corners span no board.
	BoardReading read(const Image& frame, const BoardCorners& corners);

	//! Forget the grid, the stones and the stored frames, e.g. when the camera turns off (see docs/Privacy.md).
	void forget();

private:
	//! Find the grid within the corners on the frame and keep it.
	//! \returns false if the frame shows none.
	bool findGrid(const Image& frame);

	//! Compare the board with how it looked when nothing was over it.
	//! A change that stays a while becomes the new clear board, e.g. after captures.
	bool somethingOverBoard(const core::RectifiedBoard& board);

	//! Classify the stones on the board and add them to the debounce.
	void seeStones(const core::RectifiedBoard& board);

	//! The debounced stones as a board.
	Board shownStones() const;

private:
	struct DebouncedStone;

	std::unique_ptr<core::StoneClassifier> m_classifier;

	BoardCorners m_corners{};                    //!< Where the grid was found.
	std::unique_ptr<core::BoardGeometry> m_grid; //!< Found once per corners. Null until then.
	std::vector<DebouncedStone> m_stones;        //!< One per intersection, in the order of the grid.

	// Small grey copies of the board, to see whether something is over it.
	std::vector<std::uint8_t> m_clearBoard; //!< The board with nothing over it.
	std::vector<std::uint8_t> m_view;       //!< The latest view, kept until the board looks different.
	unsigned m_viewFrames{0};               //!< Frames the view stayed the same.
};

} // namespace tengen::vision
