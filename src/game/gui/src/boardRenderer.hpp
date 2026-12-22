#pragma once

#include "gui/resources.hpp"
#include "model/board.hpp"

#include <QImage>
#include <QPainter>

#include <optional>

namespace tengen::gui {

class BoardRenderer {
public:
	explicit BoardRenderer(unsigned nodes);

	//! Ghost stone -> Opacity stone where mouse is positioned.
	struct Ghost {
		std::optional<Coord> coord;               //!< Coord of ghost stone. Nullopt draws none.
		Board::Stone colour{Board::Stone::Empty}; //!< Colour of ghost stone.
	};

	unsigned nodes() const;       //!< Board size in lines.
	unsigned boardSizePx() const; //!< Drawn board size [px]. Snapped to a multiple of the nodes.
	bool isReady() const;         //!< Textures loaded and size set.

	void setNodes(unsigned nodes);                   //!< Set the board size in lines.
	void setBoardSizePx(unsigned boardSizePx);       //!< Set the available board size [px].
	void setDevicePixelRatio(qreal ratio);           //!< Set the display scaling. Keeps textures sharp.
	void setBackgroundTexture(BoardTexture texture); //!< Set the board image.
	void setShowCoordinates(bool show);              //!< Add a border with standard coordinates.
	void setStoneTexture(StoneTexture texture);      //!< Set the stone images for both players.

	//! Draw board, ghost stone and stones. Rings the stone at lastMove, if it is a stone on this board.
	void draw(QPainter& painter, const Board& board, const Ghost& ghost, std::optional<Coord> lastMove) const;
	QRect stoneRect(Coord coord) const;                      //!< Area of a stone [px].
	std::optional<Coord> pixelToCoord(int pX, int pY) const; //!< Board coordinate at a pixel. Nullopt if not close to a point.

private:
	void updateLayout();                      //!< Apply nodes and requested size. Rescales only textures whose size changed.
	void updateMetrics(unsigned boardSizePx); //!< Compute stone size and line positions.
	void updateStoneTextures();               //!< Rescale the stones to the stone size.
	void updateBackgroundTexture();           //!< Rescale the background to the board size.

	void drawBackground(QPainter& painter) const;                                         //!< Draw background, lines and star points.
	void drawCoordinates(QPainter& painter) const;                                        //!< Draw column letters and row numbers into the board border.
	void drawStarPoints(QPainter& painter) const;                                         //!< Draw star points for standard board sizes.
	void drawStones(QPainter& painter, const Board& board) const;                         //!< Draw all stones of a board.
	void drawStone(QPainter& painter, unsigned x, unsigned y, Board::Stone player) const; //!< Draw a single stone.
	void drawLastMoveMarker(QPainter& painter, Coord coord, Board::Stone stone) const;    //!< Ring the stone at coord.

	std::optional<unsigned> pixelToCoord(int px) const; //!< Coordinate on one axis at a pixel. Nullopt if not close to a line.

private:
	unsigned m_nodes{0};                //!< Board size in lines.
	unsigned m_boardSizePxRequested{0}; //!< Available board size [px].
	unsigned m_boardSize{0};            //!< Drawn board size [px].
	unsigned m_stoneSize{0};            //!< Stone diameter [px].
	unsigned m_drawStepPx{0};           //!< Half a stone [px].
	unsigned m_border{0};               //!< Border between board edge and the stones for the coordinate labels [px]. Zero if hidden.
	unsigned m_coordStart{0};           //!< First line position [px].
	unsigned m_coordEnd{0};             //!< Last line position [px].
	qreal m_devicePixelRatio{1.0};      //!< Display scaling.

	QImage m_textureBlack;      //!< Black stone source.
	QImage m_textureWhite;      //!< White stone source.
	QImage m_scaledBlack;       //!< Black stone at stone size.
	QImage m_scaledWhite;       //!< White stone at stone size.
	QImage m_textureBackground; //!< Square board image source. Null draws the plain colour.
	QImage m_scaledBackground;  //!< Board image at board size.

	bool m_showCoordinates{true}; //!< Draw the coordinate border.
	bool m_ready{false};          //!< Textures loaded.
};

} // namespace tengen::gui
