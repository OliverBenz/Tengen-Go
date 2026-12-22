#include "boardRenderer.hpp"

#include "gui/resources.hpp"

#include <QPainter>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <format>
#include <ranges>
#include <string_view>

namespace tengen::gui {

static constexpr int LINE_WIDTH   = 2;   //!< Grid line width [px].
static constexpr qreal LABEL_SIZE = 0.4; //!< Label height relative to the stone size.

BoardRenderer::BoardRenderer(const unsigned nodes)
    : m_nodes(nodes) {
}

unsigned BoardRenderer::nodes() const {
	return m_nodes;
}

void BoardRenderer::setNodes(unsigned nodes) {
	if (nodes == m_nodes) {
		return;
	}
	m_nodes = nodes;
	m_ready = m_nodes > 0 && !m_textureBlack.isNull() && !m_textureWhite.isNull();
	updateLayout();
}

void BoardRenderer::setBoardSizePx(const unsigned boardSizePx) {
	if (boardSizePx == m_boardSizePxRequested) {
		return;
	}
	m_boardSizePxRequested = boardSizePx;
	updateLayout();
}

unsigned BoardRenderer::boardSizePx() const {
	return m_boardSize;
}

void BoardRenderer::setDevicePixelRatio(const qreal ratio) {
	if (ratio == m_devicePixelRatio) {
		return;
	}
	m_devicePixelRatio = ratio;
	updateStoneTextures();
	updateBackgroundTexture();
}

void BoardRenderer::setBackgroundTexture(const BoardTexture texture) {
	m_textureBackground = loadBoardTexture(texture);
	updateBackgroundTexture();
}

void BoardRenderer::setStoneTexture(const StoneTexture texture) {
	m_textureBlack = loadStoneTexture(texture, Player::Black);
	m_textureWhite = loadStoneTexture(texture, Player::White);
	m_ready        = m_nodes > 0 && !m_textureBlack.isNull() && !m_textureWhite.isNull();
	updateStoneTextures();
}

void BoardRenderer::setShowCoordinates(const bool show) {
	if (show == m_showCoordinates) {
		return;
	}
	m_showCoordinates = show;
	updateLayout();
}

void BoardRenderer::updateLayout() {
	if (m_boardSizePxRequested == 0 || m_nodes == 0) {
		return;
	}

	// Rescaling is expensive: only redo the textures whose size changed.
	// The board snaps to a multiple of the nodes, so most resize steps change neither.
	const unsigned oldBoardSize = m_boardSize;
	const unsigned oldStoneSize = m_stoneSize;
	updateMetrics(m_boardSizePxRequested);
	if (m_stoneSize != oldStoneSize) {
		updateStoneTextures();
	}
	if (m_boardSize != oldBoardSize) {
		updateBackgroundTexture();
	}
}

void BoardRenderer::updateMetrics(const unsigned boardSizePx) {
	const unsigned cells = m_nodes + (m_showCoordinates ? 2u : 0u); // The border is one stone wide on each side.
	m_boardSize          = (boardSizePx / cells) * cells;           // Ensure divisible by the cells.
	m_stoneSize          = m_boardSize / cells;
	m_drawStepPx         = m_stoneSize / 2;
	m_border             = m_showCoordinates ? m_stoneSize : 0u;
	m_coordStart         = m_border + m_drawStepPx;
	m_coordEnd           = m_coordStart + (m_nodes - 1) * m_stoneSize; // Last line, exact even for odd stone sizes.
}

void BoardRenderer::updateStoneTextures() {
	if (!m_ready || m_stoneSize == 0) {
		return;
	}

	const int side = qRound(m_stoneSize * m_devicePixelRatio);
	const QSize targetSize{side, side};
	m_scaledBlack = m_textureBlack.scaled(targetSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
	m_scaledWhite = m_textureWhite.scaled(targetSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
	m_scaledBlack.setDevicePixelRatio(m_devicePixelRatio);
	m_scaledWhite.setDevicePixelRatio(m_devicePixelRatio);
}

void BoardRenderer::updateBackgroundTexture() {
	if (m_textureBackground.isNull() || m_boardSize == 0) {
		m_scaledBackground = {};
		return;
	}

	const int side     = qRound(m_boardSize * m_devicePixelRatio);
	m_scaledBackground = m_textureBackground.scaled(side, side, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
	m_scaledBackground.setDevicePixelRatio(m_devicePixelRatio);
}

void BoardRenderer::draw(QPainter& painter, const Board& board, const Ghost& ghost, const std::optional<Coord> lastMove) const {
	if (!isReady()) {
		return;
	}

	drawBackground(painter);
	if (ghost.coord) {
		painter.save();
		painter.setOpacity(0.45);
		drawStone(painter, ghost.coord->x, ghost.coord->y, ghost.colour);
		painter.restore();
	}

	drawStones(painter, board);

	// The last move may not fit this board, e.g. when the game was reset after it was read.
	if (lastMove && board.contains(*lastMove) && !board.isEmpty(*lastMove)) {
		drawLastMoveMarker(painter, *lastMove, board.get(*lastMove));
	}
}

QRect BoardRenderer::stoneRect(const Coord coord) const {
	const int drawX = static_cast<int>((m_coordStart - m_drawStepPx) + coord.x * m_stoneSize);
	const int drawY = static_cast<int>((m_coordStart - m_drawStepPx) + coord.y * m_stoneSize);
	return {drawX, drawY, static_cast<int>(m_stoneSize), static_cast<int>(m_stoneSize)};
}

bool BoardRenderer::isReady() const {
	return m_ready && m_boardSize > 0 && m_stoneSize > 0 && !m_scaledBlack.isNull() && !m_scaledWhite.isNull();
}

void BoardRenderer::drawBackground(QPainter& painter) const {
	painter.save();
	painter.setRenderHint(QPainter::Antialiasing, true);
	if (m_scaledBackground.isNull()) {
		painter.fillRect(QRect{0, 0, static_cast<int>(m_boardSize), static_cast<int>(m_boardSize)}, PLAIN_BOARD_COLOUR);
	} else {
		painter.drawImage(QPoint{0, 0}, m_scaledBackground);
	}

	painter.setPen(QPen(Qt::black, LINE_WIDTH));
	const int effBoardWidth = static_cast<int>(m_coordEnd - m_coordStart);
	const int coordStart    = static_cast<int>(m_coordStart);
	const int coordEnd      = coordStart + effBoardWidth;
	for (unsigned i = 0; i != m_nodes; ++i) {
		const int offset = static_cast<int>(m_coordStart + i * m_stoneSize);
		painter.drawLine(coordStart, offset, coordEnd, offset);
		painter.drawLine(offset, coordStart, offset, coordEnd);
	}
	drawStarPoints(painter);
	if (m_showCoordinates) {
		drawCoordinates(painter);
	}
	painter.restore();
}

void BoardRenderer::drawCoordinates(QPainter& painter) const {
	if (m_nodes > COLUMN_LETTERS.size()) {
		return; // No standard letters beyond 19 columns.
	}

	// Setup font
	QFont font = painter.font();
	font.setBold(true);
	font.setPixelSize(std::max(1, qRound(m_stoneSize * LABEL_SIZE)));
	painter.setFont(font);
	painter.setPen(Qt::black);

	// Draw coordinates
	const int size     = static_cast<int>(m_stoneSize);
	const int border   = static_cast<int>(m_border);
	const int farStart = static_cast<int>(m_boardSize) - border; // Start of the border on the bottom and right.
	for (unsigned i = 0; i != m_nodes; ++i) {
		const int centre = static_cast<int>(m_coordStart + i * m_stoneSize) - size / 2; // Start of the cell around line i.
		const QString column{QChar::fromLatin1(COLUMN_LETTERS[i])};
		const QString row = QString::number(m_nodes - i); // Rows count from the bottom, y = 0 is the top.

		painter.drawText(QRect{centre, 0, size, border}, Qt::AlignCenter, column);
		painter.drawText(QRect{centre, farStart, size, border}, Qt::AlignCenter, column);
		painter.drawText(QRect{0, centre, border, size}, Qt::AlignCenter, row);
		painter.drawText(QRect{farStart, centre, border, size}, Qt::AlignCenter, row);
	}
}

void BoardRenderer::drawStarPoints(QPainter& painter) const {
	if (m_nodes != 9u && m_nodes != 13u && m_nodes != 19u) {
		return;
	}

	const unsigned inset  = m_nodes >= 13u ? 3u : 2u;
	const unsigned center = m_nodes / 2u;
	const std::array<unsigned, 3> points{inset, center, m_nodes - 1u - inset};
	const qreal stoneRatio = m_nodes >= 13u ? 8.0 : 10.0;                          // Large cells on small boards need relatively smaller points.
	const qreal radius     = std::max(1.5 * LINE_WIDTH, m_stoneSize / stoneRatio); // Must stay wider than the lines to be visible.

	painter.setBrush(Qt::black);
	painter.setPen(Qt::NoPen);

	const auto drawPoint = [this, &painter, radius](const unsigned x, const unsigned y) {
		const auto centerX = static_cast<qreal>(m_coordStart + x * m_stoneSize);
		const auto centerY = static_cast<qreal>(m_coordStart + y * m_stoneSize);
		painter.drawEllipse(QPointF{centerX, centerY}, radius, radius);
	};

	drawPoint(points[0], points[0]);
	drawPoint(points[0], points[2]);
	drawPoint(points[2], points[0]);
	drawPoint(points[2], points[2]);
	drawPoint(points[1], points[1]);

	if (m_nodes == 19u) {
		drawPoint(points[0], points[1]);
		drawPoint(points[1], points[0]);
		drawPoint(points[1], points[2]);
		drawPoint(points[2], points[1]);
	}
}

void BoardRenderer::drawStone(QPainter& painter, unsigned x, unsigned y, const Board::Stone player) const {
	if (!isReady()) {
		return;
	}

	const int drawX = static_cast<int>((m_coordStart - m_drawStepPx) + x * m_stoneSize);
	const int drawY = static_cast<int>((m_coordStart - m_drawStepPx) + y * m_stoneSize);
	const QRect dest{drawX, drawY, static_cast<int>(m_stoneSize), static_cast<int>(m_stoneSize)};

	const auto& texture = (player == Board::Stone::Black) ? m_scaledBlack : m_scaledWhite;
	painter.drawImage(dest, texture);
}

void BoardRenderer::drawStones(QPainter& painter, const Board& board) const {
	const auto lines = std::views::iota(0u, board.size());
	for (const auto [y, x]: std::views::cartesian_product(lines, lines)) {
		const auto stone = board.get({x, y});
		if (stone != Board::Stone::Empty) {
			drawStone(painter, x, y, stone);
		}
	}
}

void BoardRenderer::drawLastMoveMarker(QPainter& painter, const Coord coord, const Board::Stone stone) const {
	static constexpr qreal RING_RADIUS = 0.24; //!< Relative to the stone size.
	static constexpr qreal RING_WIDTH  = 1.0 / 14.0;

	// Ring in the other stone's colour, so it shows on both.
	const QRectF stoneArea{stoneRect(coord)};
	const QColor ringColour = stone == Board::Stone::Black ? QColor{240, 240, 240} : QColor{20, 20, 20};
	painter.save();
	painter.setRenderHint(QPainter::Antialiasing, true);
	painter.setPen(QPen{ringColour, stoneArea.width() * RING_WIDTH});
	painter.setBrush(Qt::NoBrush);
	painter.drawEllipse(stoneArea.center(), stoneArea.width() * RING_RADIUS, stoneArea.width() * RING_RADIUS);
	painter.restore();
}

std::optional<Coord> BoardRenderer::pixelToCoord(const int pX, const int pY) const {
	const auto x = pixelToCoord(pX);
	const auto y = pixelToCoord(pY);

	return x && y ? std::optional{Coord{*x, *y}} : std::nullopt;
}

std::optional<unsigned> BoardRenderer::pixelToCoord(const int px) const {
	static constexpr float TOLERANCE = 0.4f; // To avoid accidental placement of stones.

	if (m_stoneSize == 0) {
		return std::nullopt;
	}

	const auto coordRel =
	        static_cast<float>(px - static_cast<int>(m_coordStart)) / static_cast<float>(m_stoneSize); // Calculate board coordinate from pixel values.
	const auto coordRound = std::round(coordRel);                                                      // Round to nearest coordinate.

	// Click has to be close enough to a point and on the board.
	if (std::abs(coordRound - coordRel) > TOLERANCE || coordRound < 0 || coordRound > static_cast<float>(m_nodes) - 1) {
		return std::nullopt;
	}

	return static_cast<unsigned>(coordRound);
}

} // namespace tengen::gui
