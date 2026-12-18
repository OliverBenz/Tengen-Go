#include "CameraPresenter.hpp"

#include "gui/gameWidget.hpp"
#include "vision/gui/camera.hpp"

namespace tengen {

CameraPresenter::CameraPresenter(gui::GameWidget& gameWidget, vision::gui::Camera& camera)
    : m_gameWidget(gameWidget), m_camera(camera) {
	connect(&m_gameWidget, &gui::GameWidget::cameraSwitchClicked, this, &CameraPresenter::toggleCamera);
	connect(&m_camera, &vision::gui::Camera::turnedOn, this, &CameraPresenter::onTurnedOn);
	connect(&m_camera, &vision::gui::Camera::turnedOff, this, &CameraPresenter::onTurnedOff);
	connect(&m_camera, &vision::gui::Camera::failed, &m_gameWidget, &gui::GameWidget::setCameraMessage);
}

void CameraPresenter::toggleCamera() {
	if (m_camera.isOn()) {
		m_camera.turnOff();
	} else {
		m_camera.turnOn();
	}
}

void CameraPresenter::onTurnedOn() {
	m_gameWidget.setCameraOn(true);
	m_gameWidget.setCameraMessage({});
}

void CameraPresenter::onTurnedOff() {
	m_gameWidget.setCameraOn(false);
}

} // namespace tengen
