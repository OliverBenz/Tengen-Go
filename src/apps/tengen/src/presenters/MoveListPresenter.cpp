#include "MoveListPresenter.hpp"

#include "gui/moveListWidget.hpp"
#include "model/coordinate.hpp"

#include <QMetaObject>
#include <QObject>

#include <format>
#include <string>
#include <variant>

namespace tengen {

MoveListPresenter::MoveListPresenter(app::IGameSession& game, gui::MoveListWidget& moveListWidget)
    : m_game(game), m_moveListWidget(moveListWidget) {
	m_game.subscribe(this, app::AS_NewMove | app::AS_StateChange); // Subscribe before the first read
	showNewMoves();
}

MoveListPresenter::~MoveListPresenter() {
	m_game.unsubscribe(this);
	m_moveListWidget.clear(); // The next session starts with an empty list.
}

void MoveListPresenter::onAppEvent(const app::AppSignalMask mask) {
	QMetaObject::invokeMethod(
	        this,
	        [this, mask]() {
		        // A new game may have started: list the moves afresh.
		        if (mask & app::AS_StateChange) {
			        m_moveListWidget.clear();
			        m_lastMoveId = 0u;
		        }

		        showNewMoves();
	        },
	        Qt::QueuedConnection);
}

void MoveListPresenter::showNewMoves() {
	// Named like the board's coordinate labels: column letter, rows counted from the bottom.
	const auto boardSize = m_game.board().size();
	for (const auto& move: m_game.movesSince(m_lastMoveId)) {
		const auto* place = std::get_if<Place>(&move.action);
		const auto vertex = place ? std::format("{}{}", COLUMN_LETTERS[place->coord.x], boardSize - place->coord.y) : std::string{"Pass"};
		m_moveListWidget.appendMove(std::format("{}. {} {}", move.moveId, toString(move.player), vertex));
		m_lastMoveId = move.moveId;
	}
}

} // namespace tengen
