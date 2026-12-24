#include "vision/gui/camera.hpp"
#include "settings.hpp"

#include <QCamera>
#include <QMediaCaptureSession>
#include <QMediaDevices>
#include <QSettings>
#include <QVideoFrame>
#include <QVideoSink>

#include <utility>

namespace tengen::vision::gui {

//! What Qt needs to run a camera.
struct Camera::Capture {
	explicit Capture(const QCameraDevice& device)
	    : camera(device) {
	}

	QCamera camera;
	QMediaDevices devices;        //!< Reports cameras plugged in or out.
	QVideoSink sink;              //!< Receives the camera's frames.
	QMediaCaptureSession session; //!< Connects camera and sink. Last: released first.
};

QList<QCameraDevice> availableCameras() {
	return QMediaDevices::videoInputs();
}

Camera::Camera(QSettings& settings, AskMayUseCamera askMayUseCamera)
    : m_settings(settings), m_askMayUseCamera(std::move(askMayUseCamera)) {
}

Camera::~Camera() = default;

bool Camera::turnOn() {
	if (isOn()) {
		return true;
	}

	if (!m_settings.value(CAMERA_ALLOWED, false).toBool()) {
		if (!m_askMayUseCamera()) {
			return false; // Asked again next time.
		}
		m_settings.setValue(CAMERA_ALLOWED, true);
	}

	if (m_device.isNull()) {
		m_device = QMediaDevices::defaultVideoInput();
	}
	if (m_device.isNull()) {
		emit failed(tr("No camera connected."));
		return false;
	}
	// Never another one instead: it may film something else than the board.
	if (!availableCameras().contains(m_device)) {
		emit failed(tr("The chosen camera is not connected."));
		return false;
	}

	m_capture = std::make_unique<Capture>(m_device);

	const auto onFrame = [this](const QVideoFrame& frame) {
		// Null when the camera stops or sends a broken frame.
		if (const QImage image = frame.toImage(); !image.isNull()) {
			emit frameReady(image);
		}
	};
	const auto onError          = [this](QCamera::Error, const QString& reason) { fail(reason); };
	const auto onDevicesChanged = [this] {
		// Linux reports no error, the frames just stop.
		if (!availableCameras().contains(m_device)) {
			fail(tr("The camera was unplugged."));
		}
	};
	// All bound to the sink: whatever is still on its way is dropped with the capture, so no frame arrives after turning off.
	connect(&m_capture->sink, &QVideoSink::videoFrameChanged, &m_capture->sink, onFrame);
	// Queued: failing releases the capture, not while it is still sending the signal.
	connect(&m_capture->camera, &QCamera::errorOccurred, &m_capture->sink, onError, Qt::QueuedConnection);
	connect(&m_capture->devices, &QMediaDevices::videoInputsChanged, &m_capture->sink, onDevicesChanged, Qt::QueuedConnection);

	m_capture->session.setVideoSink(&m_capture->sink);
	m_capture->session.setCamera(&m_capture->camera);
	m_capture->camera.start();
	if (m_capture->camera.error() != QCamera::NoError) {
		fail(m_capture->camera.errorString());
		return false;
	}

	emit turnedOn();
	return isOn();
}

void Camera::turnOff() {
	if (isOn()) {
		m_capture.reset();
		emit turnedOff();
	}
}

bool Camera::isOn() const {
	return m_capture != nullptr;
}

void Camera::use(const QCameraDevice& device) {
	const bool wasOn = isOn();
	turnOff(); // Everyone drops what they hold of the other camera.
	m_device = device;
	if (wasOn) {
		turnOn();
	}
}

QCameraDevice Camera::device() const {
	return m_device;
}

void Camera::fail(const QString& reason) {
	turnOff();
	emit failed(reason);
}

} // namespace tengen::vision::gui
