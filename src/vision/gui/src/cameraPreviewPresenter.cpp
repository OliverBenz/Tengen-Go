#include "vision/gui/cameraPreviewPresenter.hpp"

#include "vision/gui/cameraPreviewView.hpp"
#include "vision/gui/cameraSource.hpp"

#include <QtConcurrentRun>

#include <cstddef>

namespace tengen::vision::gui {

static Image toImage(const QImage& image) {
	const QImage rgb = image.convertToFormat(QImage::Format_RGB888);
	Image result{.width = rgb.width(), .height = rgb.height(), .rgb = {}};
	result.rgb.reserve(std::size_t{3} * static_cast<std::size_t>(rgb.width()) * static_cast<std::size_t>(rgb.height()));
	for (int y = 0; y < rgb.height(); ++y) { // Its rows may be padded, an Image's are not.
		result.rgb.insert(result.rgb.end(), rgb.constScanLine(y), rgb.constScanLine(y) + qsizetype{3} * rgb.width());
	}
	return result;
}

//! A copy that owns its pixels, so it outlives the image.
static QImage toQImage(const Image& image) {
	return QImage(image.rgb.data(), image.width, image.height, qsizetype{3} * image.width, QImage::Format_RGB888).copy();
}

CameraPreviewPresenter::CameraPreviewPresenter(CameraPreviewView& view, CameraSource& camera)
    : m_view(view), m_camera(camera) {
	connect(&m_view, &CameraPreviewView::deviceChosen, this, &CameraPreviewPresenter::chooseDevice);
	connect(&m_view, &CameraPreviewView::refreshRequested, this, &CameraPreviewPresenter::refreshDevices);
	connect(&m_view, &CameraPreviewView::cornerPicked, this, &CameraPreviewPresenter::pickCorner);
	connect(&m_view, &CameraPreviewView::redoRequested, this, &CameraPreviewPresenter::redo);
	connect(&m_view, &CameraPreviewView::closed, &m_camera, &CameraSource::stop);

	connect(&m_camera, &CameraSource::frameReady, this, &CameraPreviewPresenter::onFrame);
	connect(&m_camera, &CameraSource::failed, &m_view, &CameraPreviewView::showStatus);
	connect(&m_warped, &QFutureWatcher<QImage>::finished, this, &CameraPreviewPresenter::onWarped);
}

void CameraPreviewPresenter::open() {
	if (!m_view.isVisible()) {
		m_frame = {}; // From the last time.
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
}

void CameraPreviewPresenter::chooseDevice(const int index) {
	if (m_camera.selected() == index) { // Running already.
		return;
	}
	m_frame = {};
	redo(); // The corners were picked on the other camera's image.
	m_camera.select(index);
}

void CameraPreviewPresenter::pickCorner(const QPointF corner) {
	if (m_picked == m_corners.size()) {
		return;
	}
	m_corners[m_picked++] = Point{.x = static_cast<float>(corner.x()), .y = static_cast<float>(corner.y())};

	if (m_picked < m_corners.size()) {
		m_view.addCorner(corner);
		m_view.showStatus(tr("%1 of %2 corners picked.").arg(m_picked).arg(m_corners.size()));
	} else {
		m_view.clearCorners(); // They mark the frame, not the warped board.
		m_view.showStatus(tr("Board selected. Redo to pick other corners."));
	}
}

void CameraPreviewPresenter::redo() {
	m_picked = 0;
	m_view.clearCorners();
	m_view.showImage(m_frame); // Not the warped board: no frame to pick corners on.
	m_view.showStatus(tr("Click the %1 corners of the board, first the one the game shows at the top left.").arg(m_corners.size()));
}

void CameraPreviewPresenter::onFrame(const QImage& frame) {
	m_frame = frame;
	if (m_picked < m_corners.size()) {
		m_view.showImage(frame);
	} else if (!m_warping) { // Else skip the frame, the next one is newer.
		m_warping = true;
		m_warped.setFuture(QtConcurrent::run([frame, corners = m_corners] { return toQImage(warpPickedBoard(toImage(frame), corners)); }));
	}
}

void CameraPreviewPresenter::onWarped() {
	m_warping = false;
	if (m_picked < m_corners.size()) { // Redone in the meantime.
		return;
	}
	const QImage board = m_warped.result();
	if (board.isNull()) {
		redo();
		m_view.showStatus(tr("These corners span no board. Pick them again."));
		return;
	}
	m_view.showImage(board);
}

} // namespace tengen::vision::gui
