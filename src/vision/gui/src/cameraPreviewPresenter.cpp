#include "vision/gui/cameraPreviewPresenter.hpp"

#include "vision/gui/cameraPreviewView.hpp"
#include "vision/gui/cameraSource.hpp"

#include <QSettings>
#include <QtConcurrentRun>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <vector>

namespace tengen::vision::gui {

constexpr char CAMERA_ALLOWED[] = "camera/allowed";

static Image toImage(const QImage& image) {
	const QImage bgrImage = image.convertToFormat(QImage::Format_BGR888);
	Image result{.width = bgrImage.width(), .height = bgrImage.height(), .data = {}};
	result.data.reserve(std::size_t{3} * static_cast<std::size_t>(bgrImage.width()) * static_cast<std::size_t>(bgrImage.height()));
	for (int y = 0; y < bgrImage.height(); ++y) { // Its rows may be padded, an Image's are not.
		result.data.insert(result.data.end(), bgrImage.constScanLine(y), bgrImage.constScanLine(y) + qsizetype{3} * bgrImage.width());
	}
	return result;
}

//! A copy that owns its pixels, so it outlives the image.
static QImage toQImage(const Image& image) {
	return QImage(image.data.data(), image.width, image.height, qsizetype{3} * image.width, QImage::Format_BGR888).copy();
}

CameraPreviewPresenter::CameraPreviewPresenter(CameraPreviewView& view, CameraSource& camera, QSettings& settings)
    : m_view(view), m_camera(camera), m_settings(settings) {
	connect(&m_view, &CameraPreviewView::deviceChosen, this, &CameraPreviewPresenter::chooseDevice);
	connect(&m_view, &CameraPreviewView::refreshRequested, this, &CameraPreviewPresenter::refreshDevices);
	connect(&m_view, &CameraPreviewView::cornerPicked, this, &CameraPreviewPresenter::pickCorner);
	connect(&m_view, &CameraPreviewView::redoRequested, this, &CameraPreviewPresenter::redo);
	connect(&m_view, &CameraPreviewView::closed, this, &CameraPreviewPresenter::onClosed);

	connect(&m_camera, &CameraSource::frameReady, this, &CameraPreviewPresenter::onFrame);
	connect(&m_camera, &CameraSource::failed, this, &CameraPreviewPresenter::onFailed);
	connect(&m_camera, &CameraSource::devicesChanged, this, &CameraPreviewPresenter::refreshDevices);
	connect(&m_camera, &CameraSource::restarted, this, &CameraPreviewPresenter::redo); // Maybe another camera.
	connect(&m_read, &QFutureWatcher<BoardReading>::finished, this, &CameraPreviewPresenter::onRead);
}

CameraPreviewPresenter::~CameraPreviewPresenter() {
	m_read.waitForFinished();
}

void CameraPreviewPresenter::open() {
	if (!m_settings.value(CAMERA_ALLOWED, false).toBool()) {
		if (!m_view.askCameraUse()) {
			return; // Asked again next time.
		}
		m_settings.setValue(CAMERA_ALLOWED, true);
	}
	if (!m_view.isVisible()) {
		m_failed = false;
		redo();
		m_camera.start();
		refreshDevices();
	}
	m_view.show();
	m_view.raise();
	m_view.activateWindow();
}

void CameraPreviewPresenter::refreshDevices() {
	const QStringList names = m_camera.refresh(); // First: selected() counts in the new list.
	m_view.showDevices(names, m_camera.selected());
	// Keeps why the last one went.
	if (names.isEmpty() && !m_failed) {
		onFailed(tr("No camera connected."));
	}
}

void CameraPreviewPresenter::chooseDevice(const int index) {
	// Running already. After an error: try again.
	if (!m_failed && m_camera.selected() == index) {
		return;
	}
	m_failed = false; // Another camera, its own errors.
	m_frame  = {};
	redo(); // The corners were picked on the other camera's image.
	m_camera.select(index);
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
	}
	showProgress();
}

void CameraPreviewPresenter::redo() {
	m_picked = 0;
	m_view.clearCorners();
	// Without a frame what is shown stays until the next one replaces it, no flicker. Clicks wait for it.
	if (!m_frame.isNull()) {
		m_view.showImage(m_frame);
	}
	// Else the error stays: no frames to pick on.
	if (!m_failed) {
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

void CameraPreviewPresenter::onClosed() {
	m_camera.stop();
	m_frame  = {};
	m_picked = 0;             // onRead() is still called once, this makes it return.
	m_read.waitForFinished(); // It uses the reader.
	m_read.setFuture({});     // Drops the last board.
	m_reading = false;
	m_view.showImage({}); // Nothing of the camera stays, see docs/Privacy.md.
}

void CameraPreviewPresenter::onFailed(const QString& reason) {
	m_failed = true;
	m_frame  = {};
	m_view.showImage({}); // Not the last frame: it would look like a camera still running.
	m_view.showStatus(reason);
}

void CameraPreviewPresenter::onFrame(const QImage& frame) {
	// Running again, e.g. plugged back in.
	if (m_failed) {
		m_failed = false;
		showProgress();
	}
	// While reading, skip the frame, the next one is newer.
	if (m_picked < m_corners.size()) {
		m_frame = frame;
		m_view.showImage(frame);
	} else if (!m_reading) {
		m_reading = true;
		m_read.setFuture(QtConcurrent::run([this, frame, corners = m_corners] { return m_reader.read(toImage(frame), corners); }));
	}
}

void CameraPreviewPresenter::onRead() {
	m_reading = false;
	// Redone or failed in the meantime.
	if (m_picked < m_corners.size() || m_failed) {
		return;
	}
	const BoardReading reading = m_read.result();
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
		emit boardRead(reading.board);
	}
}

} // namespace tengen::vision::gui
