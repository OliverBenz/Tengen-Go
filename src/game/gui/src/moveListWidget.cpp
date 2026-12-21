#include "gui/moveListWidget.hpp"

#include "moveListStyles/kifuSheet.hpp"

#include <QStyle>

namespace tengen::gui {

MoveListWidget::MoveListWidget(const Style& initialStyle, QWidget* parent)
    : QListWidget(parent), m_sheet{new KifuSheet(this)} {
	setFrameShape(QFrame::NoFrame); // The surrounding tab draws the frame.
	setFocusPolicy(Qt::NoFocus);    // The board keeps the keyboard for its shortcuts.
	setSelectionMode(QAbstractItemView::NoSelection);
	setFlow(QListView::LeftToRight);
	setWrapping(true);
	setResizeMode(QListView::Adjust); // Reflow when the width changes.
	setVerticalScrollMode(QAbstractItemView::ScrollPerPixel);
	setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
	setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOn); // The list lays out as if it were there anyway.
	setItemDelegate(m_sheet);
	applyStyle(initialStyle);
}

void MoveListWidget::setBoardSize(const unsigned size) {
	m_sheet->setBoardSize(size);
	viewport()->update();
}

void MoveListWidget::appendMove(const GameMove& move) {
	if (move.moveId % KifuSheet::PER_GROUP == 1) {
		addItem(QString("%1 – %2").arg(move.moveId).arg(move.moveId + KifuSheet::PER_GROUP - 1));
	}
	addItem(QString{});
	item(count() - 1)->setData(KifuSheet::MOVE_ROLE, QVariant::fromValue(move));
	scrollToBottom();
}

QSize MoveListWidget::minimumSizeHint() const {
	const QSize cell    = m_sheet->moveSize(font());
	const int fiveMoves = static_cast<int>(KifuSheet::PER_GROUP / 2) * cell.width() + 1; // The list keeps its last pixel free.
	return {fiveMoves + style()->pixelMetric(QStyle::PM_ScrollBarExtent), cell.height()};
}

void MoveListWidget::applyStyle(const Style& style) {
	m_sheet->setStoneTexture(style.stoneTexture);
	viewport()->update();
}

} // namespace tengen::gui
