#include "vision/gui/cameraPreviewPresenter.hpp"

#include "vision/gui/camera.hpp"
#include "vision/gui/cameraBoardReader.hpp"
#include "vision/gui/cameraPreviewView.hpp"

#include <QStringList>

#include <algorithm>
#include <iterator>
#include <optional>
#include <vector>

namespace tengen::vision::gui {

//! A copy that owns its pixels, so it outlives the image.
static QImage toQImage(const Image& image) {
	return QImage(image.data.data(), image.width, image.height, qsizetype{3} * image.width, QImage::Format_BGR888).copy();
}

CameraPreviewPresenter::CameraPreviewPresenter(CameraPreviewView& view, Camera& camera, CameraBoardReader& boardReader)
    : m_view(view), m_camera(camera), m_boardReader(boardReader) {
	connect(&m_view, &CameraPreviewView::deviceChosen, this, &CameraPreviewPresenter::chooseDevice);
	connect(&m_view, &CameraPreviewView::refreshRequested, this, &CameraPreviewPresenter::refreshDevices);
	connect(&m_view, &CameraPreviewView::cornerPicked, this, &CameraPreviewPresenter::pickCorner);
	connect(&m_view, &CameraPreviewView::redoRequested, this, &CameraPreviewPresenter::redo);
	connect(&m_view, &CameraPreviewView::closed, &m_camera, &Camera::turnOff);

	connect(&m_camera, &Camera::turnedOn, this, &CameraPreviewPresenter::onTurnedOn);
	connect(&m_camera, &Camera::turnedOff, this, &CameraPreviewPresenter::onTurnedOff);
	connect(&m_camera, &Camera::frameReady, this, &CameraPreviewPresenter::onFrame);
	connect(&m_camera, &Camera::failed, this, &CameraPreviewPresenter::onFailed);
	connect(&m_boardReader, &CameraBoardReader::boardRead, this, &CameraPreviewPresenter::onBoardRead);
	onTurnedOff();
}

void CameraPreviewPresenter::open() {
	if (!m_view.isVisible()) {
		m_camera.turnOn();
	}
	m_view.show();
	m_view.raise();
	m_view.activateWindow();
}

void CameraPreviewPresenter::refreshDevices() {
	if (m_camera.isOn()) {
		showDevices();
	} else {
		m_camera.turnOn();
	}
}

void CameraPreviewPresenter::showDevices() {
	m_devices = availableCameras();

	QStringList names;
	for (const QCameraDevice& device: m_devices) {
		names.append(device.description());
	}
	const qsizetype index = m_devices.indexOf(m_camera.device());
	m_view.showDevices(names, index < 0 ? std::nullopt : std::optional<int>(static_cast<int>(index)));
}

void CameraPreviewPresenter::chooseDevice(const int index) {
	const QCameraDevice device = m_devices[index]; // A copy: the list changes below.
	if (m_camera.isOn() && m_camera.device() == device) {
		return;
	}

	const bool wasOn = m_camera.isOn();
	m_camera.use(device); // Switches over if on.
	if (!wasOn) {
		m_camera.turnOn(); // It is off after an error.
	}
}

void CameraPreviewPresenter::pickCorner(const QPointF corner) {
	// No frame to pick on, e.g. the warped board right after Redo.
	if (m_picked == m_corners.size() || m_frame.isNull()) {
		return;
	}
	m_corners[m_picked++] = Point{.x = static_cast<float>(corner.x()), .y = static_cast<float>(corner.y())};

	if (m_picked < m_corners.size()) {
		m_view.addCorner(corner);
	} else {
		m_view.clearCorners(); // They mark the frame, not the warped board.
		m_frame = {};          // Only the board counts from now on.
		m_boardReader.start(m_corners);
	}
	showProgress();
}

void CameraPreviewPresenter::redo() {
	m_picked = 0;
	m_boardReader.stop();
	m_view.clearCorners();
	// Without a frame what is shown stays until the next one replaces it, no flicker. Clicks wait for it.
	if (!m_frame.isNull()) {
		m_view.showImage(m_frame);
	}
	// Off: what the status says about it stays.
	if (m_camera.isOn()) {
		showProgress();
	}
}

void CameraPreviewPresenter::showProgress() {
	if (m_picked == 0) {
		m_view.showStatus(tr("Click the %1 corners of the board, first the one the game shows at the top left.").arg(m_corners.size()));
	} else if (m_picked < m_corners.size()) {
		m_view.showStatus(tr("%1 of %2 corners picked.").arg(m_picked).arg(m_corners.size()));
	} else {
		m_view.showStatus(tr("Board selected. Redo to pick other corners."));
	}
}

void CameraPreviewPresenter::onTurnedOn() {
	showDevices();
	showProgress();
}

void CameraPreviewPresenter::onTurnedOff() {
	// Nothing of the camera stays, see docs/Privacy.md.
	m_frame   = {};
	m_picked  = 0;
	m_devices = {};
	m_view.clearCorners();
	m_view.showImage({});
	m_view.showDevices({}, std::nullopt);
	m_view.showStatus(tr("The camera is off."));
}

void CameraPreviewPresenter::onFailed(const QString& reason) {
	showDevices(); // Maybe another one works.
	m_view.showStatus(reason);
}

void CameraPreviewPresenter::onFrame(const QImage& frame) {
	// Else the board is shown once read.
	if (m_picked < m_corners.size()) {
		m_frame = frame;
		m_view.showImage(frame);
	}
}

void CameraPreviewPresenter::onBoardRead(const BoardReading& reading) {
	if (reading.image.data.empty()) {
		redo();
		m_view.showStatus(tr("These corners span no board. Pick them again."));
		return;
	}
	std::vector<QPointF> intersections;
	std::ranges::transform(reading.intersections, std::back_inserter(intersections), [](const Point p) { return QPointF(p.x, p.y); });
	m_view.showBoard(toQImage(reading.image), intersections, reading.board);
	if (reading.board.size() == 0) {
		m_view.showStatus(tr("No grid found on the board. More light may help, or Redo to pick other corners."));
	} else {
		showProgress();
	}
}

} // namespace tengen::vision::gui
