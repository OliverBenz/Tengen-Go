#pragma once

#include <QObject>

namespace tengen {

namespace gui {
class GameWidget;
}
namespace vision::gui {
class Camera;
}

//! Lets the user turn the camera on and off. Nothing else does, see docs/Privacy.md.
class CameraPresenter : public QObject {
	Q_OBJECT

public:
	CameraPresenter(gui::GameWidget& gameWidget, vision::gui::Camera& camera);

private:
	void toggleCamera();
	void onTurnedOn();
	void onTurnedOff();

private:
	gui::GameWidget& m_gameWidget;
	vision::gui::Camera& m_camera;
};

} // namespace tengen
