#include "CameraPresenter.hpp"

#include "MainWindow.hpp"
#include "vision/gui/camera.hpp"

namespace tengen {

CameraPresenter::CameraPresenter(gui::MainWindow& mainWindow, vision::gui::Camera& camera)
    : m_mainWindow(mainWindow), m_camera(camera) {
	connect(&m_mainWindow, &gui::MainWindow::cameraSwitchClicked, this, &CameraPresenter::toggleCamera);
	connect(&m_camera, &vision::gui::Camera::turnedOn, this, &CameraPresenter::onTurnedOn);
	connect(&m_camera, &vision::gui::Camera::turnedOff, this, &CameraPresenter::onTurnedOff);
	connect(&m_camera, &vision::gui::Camera::failed, &m_mainWindow, &gui::MainWindow::setCameraMessage);
}

void CameraPresenter::toggleCamera() {
	if (m_camera.isOn()) {
		m_camera.turnOff();
	} else {
		m_camera.turnOn();
	}
}

void CameraPresenter::onTurnedOn() {
	m_mainWindow.setCameraOn(true);
	m_mainWindow.setCameraMessage({});
}

void CameraPresenter::onTurnedOff() {
	m_mainWindow.setCameraOn(false);
}

} // namespace tengen
