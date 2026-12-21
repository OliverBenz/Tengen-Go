#pragma once

#include "gui/resources.hpp"
#include "model/gameMove.hpp"

#include <QListWidget>

namespace tengen::gui {

class KifuSheet;

//! Widget displaying the moves made in a game as a kifu sheet: numbered stones under a header per ten moves.
//! The KifuSheet style is separated as a renderer so we can extend this class easily and support different formats.
class MoveListWidget : public QListWidget {
	Q_OBJECT

public:
	explicit MoveListWidget(const Style& initialStyle, QWidget* parent = nullptr);

	void setBoardSize(unsigned size);       //!< Board size of the game, to name the rows.
	void appendMove(const GameMove& move);  //!< Add one move and scroll to it.
	QSize minimumSizeHint() const override; //!< Room for five moves beside the scroll bar.

public slots:
	void applyStyle(const Style& style); //!< Draw the stones of this style.

private:
	KifuSheet* m_sheet = nullptr; //!< Draws the headers and moves. Owned by this widget.
};

} // namespace tengen::gui
