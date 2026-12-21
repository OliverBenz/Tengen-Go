#include "MoveListPresenter.hpp"

#include "gui/moveListWidget.hpp"

#include <QMetaObject>
#include <QObject>

namespace tengen {

MoveListPresenter::MoveListPresenter(app::IGameSession& game, gui::MoveListWidget& moveListWidget)
    : m_game(game), m_moveListWidget(moveListWidget) {
	m_game.subscribe(this, app::AS_NewMove | app::AS_StateChange); // Subscribe before the first read
	m_moveListWidget.setBoardSize(m_game.board().size());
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
			        m_moveListWidget.setBoardSize(m_game.board().size());
			        m_lastMoveId = 0u;
		        }

		        showNewMoves();
	        },
	        Qt::QueuedConnection);
}

void MoveListPresenter::showNewMoves() {
	for (const auto& move: m_game.movesSince(m_lastMoveId)) {
		m_moveListWidget.appendMove(move);
		m_lastMoveId = move.moveId;
	}
}

} // namespace tengen
