#pragma once

#include <QListWidget>
#include <QWidget>

#include <string>

namespace tengen::gui {

//! Widget displaying the moves made in a game.
class MoveListWidget : public QWidget {
	Q_OBJECT

public:
	explicit MoveListWidget(QWidget* parent = nullptr);
	~MoveListWidget() override;

	void appendMove(const std::string& move); //!< Add one move.
	void clear();                             //!< Remove all moves.

private:
	QListWidget* m_moveList = nullptr;
};

} // namespace tengen::gui
