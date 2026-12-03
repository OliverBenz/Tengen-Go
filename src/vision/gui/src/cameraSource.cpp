#include "vision/gui/cameraSource.hpp"

#include <QMediaDevices>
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
	if (!m_camera || !m_camera->isActive()) {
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
	select(std::max(0, static_cast<int>(m_devices.indexOf(QMediaDevices::defaultVideoInput()))));
}

void CameraSource::select(const int index) {
	stop();
	if (index < m_devices.size()) {
		m_camera = std::make_unique<QCamera>(m_devices[index]);
		connect(m_camera.get(), &QCamera::errorOccurred, this, [this](QCamera::Error, const QString& reason) { emit failed(reason); });
		m_session.setCamera(m_camera.get());
		m_camera->start();
	}
}

void CameraSource::stop() {
	m_camera.reset();
}

} // namespace tengen::vision::gui
