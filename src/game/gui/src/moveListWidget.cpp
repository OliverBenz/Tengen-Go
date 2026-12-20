#include "gui/moveListWidget.hpp"

#include <QAbstractItemView>
#include <QListWidget>
#include <QVBoxLayout>

namespace tengen::gui {

MoveListWidget::MoveListWidget(QWidget* parent)
    : QWidget(parent) {
	auto* layout = new QVBoxLayout(this);
	layout->setContentsMargins(0, 0, 0, 0);

	m_moveList = new QListWidget(this);
	m_moveList->setSelectionMode(QAbstractItemView::NoSelection);
	m_moveList->setFocusPolicy(Qt::NoFocus);
	layout->addWidget(m_moveList);
}

MoveListWidget::~MoveListWidget() = default;

void MoveListWidget::appendMove(const std::string& move) {
	m_moveList->addItem(QString::fromStdString(move));
	m_moveList->scrollToBottom();
}

void MoveListWidget::clear() {
	m_moveList->clear();
}

} // namespace tengen::gui
