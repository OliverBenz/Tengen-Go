#include "vision/gui/cameraSource.hpp"

#include <QCamera>
#include <QMediaCaptureSession>
#include <QMediaDevices>
#include <QVideoFrame>
#include <QVideoSink>

#include <algorithm>

namespace tengen::vision::gui {

//! What Qt needs to run a camera. Listening to its devices makes Qt look for cameras.
struct CameraSource::Capture {
	QMediaDevices devices;        //!< Reports cameras plugged in or out.
	QVideoSink sink;              //!< Receives the camera's frames.
	QMediaCaptureSession session; //!< Connects camera and sink. Last: released first.
};

CameraSource::CameraSource(QObject* parent)
    : QObject(parent) {
}

CameraSource::~CameraSource() = default;

QStringList CameraSource::refresh() {
	m_devices = QMediaDevices::videoInputs();

	QStringList names;
	for (const QCameraDevice& device: m_devices) {
		names.append(device.description());
	}
	return names;
}

std::optional<int> CameraSource::selected() const {
	// Not isActive(): a camera that failed to start stays selected, its error tells why.
	if (!m_camera) {
		return std::nullopt;
	}
	const qsizetype index = m_devices.indexOf(m_camera->cameraDevice());
	// Gone at the last refresh().
	if (index < 0) {
		return std::nullopt;
	}
	return static_cast<int>(index);
}

void CameraSource::start() {
	refresh();
	select(defaultIndex());
}

void CameraSource::select(const int index) {
	stop();
	m_capture = std::make_unique<Capture>(); // Also without a camera: the next one plugged in runs.
	m_capture->session.setVideoSink(&m_capture->sink);
	connect(&m_capture->sink, &QVideoSink::videoFrameChanged, this, [this](const QVideoFrame& frame) {
		// Unplugged: the frames still queued belong to no camera.
		if (!m_camera) {
			return;
		}
		// Null when the camera stops or sends a broken frame.
		if (const QImage image = frame.toImage(); !image.isNull()) {
			emit frameReady(image);
		}
	});
	connect(&m_capture->devices, &QMediaDevices::videoInputsChanged, this, &CameraSource::onDevicesChanged);
	if (index < m_devices.size()) {
		run(m_devices[index]);
	}
}

void CameraSource::stop() {
	m_camera.reset();
	m_capture.reset(); // Stop looking for cameras (see docs/Privacy.md).
}

int CameraSource::defaultIndex() const {
	return std::max(0, static_cast<int>(m_devices.indexOf(QMediaDevices::defaultVideoInput())));
}

void CameraSource::run(const QCameraDevice& device) {
	m_camera = std::make_unique<QCamera>(device);
	connect(m_camera.get(), &QCamera::errorOccurred, this, [this](QCamera::Error, const QString& reason) { emit failed(reason); });
	// Raised while constructing, before the connect above. start() reports its own.
	if (m_camera->error() != QCamera::NoError) {
		emit failed(m_camera->errorString());
	}
	m_capture->session.setCamera(m_camera.get());
	m_camera->start();
}

void CameraSource::onDevicesChanged() {
	refresh();
	if (m_camera && !m_devices.contains(m_camera->cameraDevice())) {
		m_camera.reset(); // Linux reports no error, the frames just stop.
		emit failed(tr("The camera was unplugged."));
	}
	// Only called while started.
	if (!m_camera && !m_devices.isEmpty()) {
		run(m_devices[defaultIndex()]);
		emit restarted();
	}
	emit devicesChanged();
}

} // namespace tengen::vision::gui
