#include "vision/gui/cameraSource.hpp"

#include <QVideoFrame>

#include <algorithm>

namespace tengen::vision::gui {

CameraSource::CameraSource(QObject* parent)
    : QObject(parent) {
	m_session.setVideoSink(&m_sink);

	connect(&m_sink, &QVideoSink::videoFrameChanged, this, [this](const QVideoFrame& frame) {
		// Null when the camera stops or sends a broken frame.
		if (const QImage image = frame.toImage(); !image.isNull()) {
			emit frameReady(image);
		}
	});
	connect(&m_mediaDevices, &QMediaDevices::videoInputsChanged, this, &CameraSource::onDevicesChanged);
}

QStringList CameraSource::refresh() {
	m_devices = QMediaDevices::videoInputs();

	QStringList names;
	for (const QCameraDevice& device: m_devices) {
		names.append(device.description());
	}
	return names;
}

std::optional<int> CameraSource::selected() const {
	if (!m_camera) { // Not isActive(): a camera that failed to start stays selected, its error tells why.
		return std::nullopt;
	}
	const qsizetype index = m_devices.indexOf(m_camera->cameraDevice());
	if (index < 0) { // Gone at the last refresh().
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
	m_running = true; // Also without a camera: the next one plugged in runs.
	if (index < m_devices.size()) {
		run(m_devices[index]);
	}
}

void CameraSource::stop() {
	m_running = false;
	m_camera.reset();
}

int CameraSource::defaultIndex() const {
	return std::max(0, static_cast<int>(m_devices.indexOf(QMediaDevices::defaultVideoInput())));
}

void CameraSource::run(const QCameraDevice& device) {
	m_camera = std::make_unique<QCamera>(device);
	connect(m_camera.get(), &QCamera::errorOccurred, this, [this](QCamera::Error, const QString& reason) { emit failed(reason); });
	if (m_camera->error() != QCamera::NoError) { // Raised while constructing, before the connect above. start() reports its own.
		emit failed(m_camera->errorString());
	}
	m_session.setCamera(m_camera.get());
	m_camera->start();
}

void CameraSource::onDevicesChanged() {
	refresh();
	if (m_camera && !m_devices.contains(m_camera->cameraDevice())) {
		m_camera.reset(); // Linux reports no error, the frames just stop.
		emit failed(tr("The camera was unplugged."));
	}
	if (m_running && !m_camera && !m_devices.isEmpty()) {
		run(m_devices[defaultIndex()]);
		emit restarted();
	}
	emit devicesChanged();
}

} // namespace tengen::vision::gui
