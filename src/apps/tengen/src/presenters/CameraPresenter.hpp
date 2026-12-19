#pragma once

#include <QObject>

namespace tengen {

namespace gui {
class MainWindow;
}
namespace vision::gui {
class Camera;
}

//! Lets the user turn the camera on and off. Nothing else does, see docs/Privacy.md.
class CameraPresenter : public QObject {
	Q_OBJECT

public:
	CameraPresenter(gui::MainWindow& mainWindow, vision::gui::Camera& camera);

private:
	void toggleCamera();
	void onTurnedOn();
	void onTurnedOff();

private:
	gui::MainWindow& m_mainWindow;
	vision::gui::Camera& m_camera;
};

} // namespace tengen
