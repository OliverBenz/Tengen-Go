#include "vision/gui/cameraPreviewPresenter.hpp"

#include "vision/gui/cameraPreviewView.hpp"
#include "vision/gui/cameraSource.hpp"

#include <QLineF>
#include <QSettings>
#include <QtConcurrentRun>

#include <cstddef>

namespace tengen::vision::gui {

constexpr char CAMERA_ALLOWED[] = "camera/allowed";

static constexpr double STONE_RADIUS = 0.45; //!< Of the line spacing: the outline stays on the stone.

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

static QPointF toQPointF(const Point point) {
	return {point.x, point.y};
}

//! The rows of the grid, then its columns, each a line through its intersections.
static QList<QPolygonF> gridLines(const Grid& grid) {
	QList<QPolygonF> lines(2 * qsizetype{grid.size});
	for (unsigned y = 0; y < grid.size; ++y) {
		for (unsigned x = 0; x < grid.size; ++x) {
			const QPointF intersection = toQPointF(grid.intersections[std::size_t{y} * grid.size + x]);
			lines[y].append(intersection);
			lines[grid.size + x].append(intersection);
		}
	}
	return lines;
}

//! A circle around each stone of the colour.
static QList<QRectF> stoneOutlines(const Grid& grid, const Board::Stone colour) {
	const QLineF firstRow(toQPointF(grid.intersections.front()), toQPointF(grid.intersections[grid.size - 1]));
	const double radius = STONE_RADIUS * firstRow.length() / (grid.size - 1);

	QList<QRectF> outlines;
	for (unsigned y = 0; y < grid.size; ++y) {
		for (unsigned x = 0; x < grid.size; ++x) {
			if (grid.stones.get({.x = x, .y = y}) == colour) {
				const QPointF centre = toQPointF(grid.intersections[std::size_t{y} * grid.size + x]);
				outlines.append(QRectF(centre - QPointF(radius, radius), centre + QPointF(radius, radius)));
			}
		}
	}
	return outlines;
}

CameraPreviewPresenter::CameraPreviewPresenter(CameraPreviewView& view, CameraSource& camera, BoardReader& reader, QSettings& settings)
    : m_view(view), m_camera(camera), m_reader(reader), m_settings(settings) {
	connect(&m_view, &CameraPreviewView::deviceChosen, this, &CameraPreviewPresenter::chooseDevice);
	connect(&m_view, &CameraPreviewView::refreshRequested, this, &CameraPreviewPresenter::refreshDevices);
	connect(&m_view, &CameraPreviewView::cornerPicked, this, &CameraPreviewPresenter::pickCorner);
	connect(&m_view, &CameraPreviewView::redoRequested, this, &CameraPreviewPresenter::redo);
	connect(&m_view, &CameraPreviewView::closed, this, &CameraPreviewPresenter::onClosed);

	connect(&m_camera, &CameraSource::frameReady, this, &CameraPreviewPresenter::onFrame);
	connect(&m_camera, &CameraSource::failed, this, &CameraPreviewPresenter::onFailed);
	connect(&m_camera, &CameraSource::devicesChanged, this, &CameraPreviewPresenter::refreshDevices);
	connect(&m_camera, &CameraSource::restarted, this, &CameraPreviewPresenter::redo); // Maybe another camera.
	connect(&m_snapshot, &QFutureWatcher<Snapshot>::finished, this, &CameraPreviewPresenter::onRead);
}

CameraPreviewPresenter::~CameraPreviewPresenter() {
	m_snapshot.waitForFinished();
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
		m_view.showStatus(tr("Board selected, looking for its grid. Redo to pick other corners."));
	}
}

void CameraPreviewPresenter::onClosed() {
	m_camera.stop();
	m_frame  = {};
	m_picked = 0;                 // A read still running is ignored when it finishes.
	m_snapshot.waitForFinished(); // Else it may still run when the preview opens again: the reader takes one frame at a time.
	m_snapshot.setFuture({});     // Drops the last board.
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
		m_snapshot.setFuture(QtConcurrent::run([&reader = m_reader, frame, corners = m_corners] {
			const Reading reading = reader.read(toImage(frame), corners);
			Snapshot snapshot{.board = toQImage(reading.board), .grid = {}, .blackStones = {}, .whiteStones = {}, .size = 0};
			if (reading.grid) {
				snapshot.grid        = gridLines(*reading.grid);
				snapshot.blackStones = stoneOutlines(*reading.grid, Board::Stone::Black);
				snapshot.whiteStones = stoneOutlines(*reading.grid, Board::Stone::White);
				snapshot.size        = reading.grid->size;
			}
			return snapshot;
		}));
	}
}

void CameraPreviewPresenter::onRead() {
	m_reading = false;
	// Redone or failed in the meantime.
	if (m_picked < m_corners.size() || m_failed) {
		return;
	}
	const Snapshot snapshot = m_snapshot.result();
	if (snapshot.board.isNull()) {
		redo();
		m_view.showStatus(tr("These corners span no board. Pick them again."));
		return;
	}
	m_view.showImage(snapshot.board, snapshot.grid, snapshot.blackStones, snapshot.whiteStones);
	// Else the status still says it is looking.
	if (snapshot.size > 0) {
		m_view.showStatus(tr("Found a %1x%1 grid. Redo to pick other corners.").arg(snapshot.size));
	}
}

} // namespace tengen::vision::gui
