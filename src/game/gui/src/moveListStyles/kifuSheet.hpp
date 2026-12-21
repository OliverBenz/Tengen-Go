#pragma once

#include "gui/resources.hpp"

#include <QImage>
#include <QStyledItemDelegate>

#include <optional>

namespace tengen::gui {

//! Move list style that draws the moves as a kifu sheet: numbered stones under a header per ten moves.
//! A header row holds its text, a move row a GameMove in MOVE_ROLE.
class KifuSheet : public QStyledItemDelegate {
	Q_OBJECT

public:
	static constexpr int MOVE_ROLE      = Qt::UserRole; //!< Role of the GameMove. Header rows have none.
	static constexpr unsigned PER_GROUP = 10;           //!< Moves under one header.

	explicit KifuSheet(QObject* parent);

	void setBoardSize(unsigned size);           //!< Board size of the game, to name the rows.
	void setStoneTexture(StoneTexture texture); //!< Set the stone images for both players.
	QSize moveSize(const QFont& font) const;    //!< Smallest cell that holds one move.

	void paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const override;
	QSize sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const override;

private:
	const QImage& scaledStone(Player player, int pixels, qreal ratio) const; //!< Stone image at the drawn size. Rescales on a new size.

private:
	unsigned m_boardSize{0u};              //!< Board size of the game.
	std::optional<StoneTexture> m_texture; //!< Texture of the loaded stones.
	QImage m_textureBlack;                 //!< Black stone source.
	QImage m_textureWhite;                 //!< White stone source.
	mutable QImage m_scaledBlack;          //!< Black stone at the drawn size.
	mutable QImage m_scaledWhite;          //!< White stone at the drawn size.
};

} // namespace tengen::gui
