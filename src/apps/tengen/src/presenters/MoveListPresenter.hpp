#pragma once

#include "tengen/IGameSession.hpp"

#include <QObject>

namespace tengen {

namespace gui {
class MoveListWidget;
}

class MoveListPresenter final : public QObject, public app::IAppSignalListener {
	Q_OBJECT

public:
	MoveListPresenter(app::IGameSession& game, gui::MoveListWidget& moveListWidget);
	~MoveListPresenter() override;

	void onAppEvent(app::AppSignalMask mask) override; //!< Signalled by session thread. Offload work to GUI thread.

private:
	void showNewMoves(); //!< Append the moves since the last one shown. GUI thread only.

private:
	app::IGameSession& m_game;
	gui::MoveListWidget& m_moveListWidget;

	unsigned m_lastMoveId = 0u;
};

} // namespace tengen
