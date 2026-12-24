#include "vision/gui/cameraPreviewPresenter.hpp"

#include "imageConversion.hpp"
#include "vision/gui/camera.hpp"
#include "vision/gui/cameraBoardReader.hpp"
#include "vision/gui/cameraPreviewView.hpp"

#include <QStringList>
#include <QtConcurrentRun>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <iterator>
#include <optional>
#include <span>
#include <vector>

namespace tengen::vision::gui {

static std::vector<QPointF> toQPoints(const std::span<const Point> points) {
	std::vector<QPointF> result;
	std::ranges::transform(points, std::back_inserter(result), [](const Point p) { return QPointF(p.x, p.y); });
	return result;
}

//! A square in the middle of the frame, to be dragged onto the board.
//! Starts at the bottom right: the player's top left if the camera looks at the board from the opposite side.
static BoardCorners centredCorners(const QSize frame) {
	const float half    = 0.3f * static_cast<float>(std::min(frame.width(), frame.height()));
	const float centreX = 0.5f * static_cast<float>(frame.width());
	const float centreY = 0.5f * static_cast<float>(frame.height());
	return {{{centreX + half, centreY + half}, {centreX - half, centreY + half}, {centreX - half, centreY - half}, {centreX + half, centreY - half}}};
}

CameraPreviewPresenter::CameraPreviewPresenter(CameraPreviewView& view, Camera& camera, CameraBoardReader& boardReader)
    : m_view(view), m_camera(camera), m_boardReader(boardReader) {
	connect(&m_view, &CameraPreviewView::deviceChosen, this, &CameraPreviewPresenter::chooseDevice);
	connect(&m_view, &CameraPreviewView::refreshRequested, this, &CameraPreviewPresenter::refreshDevices);
	connect(&m_view, &CameraPreviewView::cornerMoved, this, &CameraPreviewPresenter::moveCorner);
	connect(&m_view, &CameraPreviewView::cornerDoubleClicked, this, &CameraPreviewPresenter::makeFirst);
	connect(&m_view, &CameraPreviewView::acceptRequested, this, &CameraPreviewPresenter::accept);
	connect(&m_view, &CameraPreviewView::redoRequested, this, &CameraPreviewPresenter::redo);

	connect(&m_camera, &Camera::turnedOn, this, &CameraPreviewPresenter::onTurnedOn);
	connect(&m_camera, &Camera::turnedOff, this, &CameraPreviewPresenter::onTurnedOff);
	connect(&m_camera, &Camera::frameReady, this, &CameraPreviewPresenter::onFrame);
	connect(&m_camera, &Camera::failed, this, &CameraPreviewPresenter::onFailed);
	connect(&m_boardReader, &CameraBoardReader::boardRead, this, &CameraPreviewPresenter::onBoardRead);
	connect(&m_search, &QFutureWatcher<std::optional<BoardCorners>>::finished, this, &CameraPreviewPresenter::onSearched);
	onTurnedOff();
}

void CameraPreviewPresenter::open() {
	m_view.show();
	m_view.raise();
	m_view.activateWindow();
}

void CameraPreviewPresenter::refreshDevices() {
	if (m_camera.isOn()) {
		showDevices();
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

	m_camera.use(device);
}

void CameraPreviewPresenter::moveCorner(const std::size_t index, const QPointF corner) {
	assert(m_corners);
	(*m_corners)[index] = Point{.x = static_cast<float>(corner.x()), .y = static_cast<float>(corner.y())};
	m_stage             = Stage::Placing;
	m_view.showCorners(toQPoints(*m_corners));
	showProgress();
}

void CameraPreviewPresenter::makeFirst(const std::size_t index) {
	assert(m_corners);
	std::ranges::rotate(*m_corners, m_corners->begin() + static_cast<std::ptrdiff_t>(index));
	m_stage = Stage::Placing;
	m_view.showCorners(toQPoints(*m_corners));
	showProgress();
}

void CameraPreviewPresenter::accept() {
	assert(m_corners && m_stage == Stage::Placing);
	m_stage = Stage::Reading;
	m_view.showCorners({}); // They mark the frame, not the straightened board.
	m_boardReader.start(*m_corners);
	showProgress();
}

void CameraPreviewPresenter::redo() {
	if (m_stage == Stage::Reading) {
		m_boardReader.stop();
		m_stage = Stage::Placing;
	} else {
		stopSearch(); // It may still look at a frame from before the camera moved.
		m_corners.reset();
		m_stage = Stage::Searching;
	}
	showProgress(); // The next frame shows the corners again.
}

void CameraPreviewPresenter::showProgress() {
	m_view.enableButtons(m_stage == Stage::Placing, m_stage != Stage::Searching);
	switch (m_stage) {
	case Stage::Searching:
		m_view.showStatus(tr("Looking for the board. You can also drag the circles onto the outer corners of the grid yourself."));
		break;
	case Stage::Placing:
		m_view.showStatus(tr("Check that the circles are on the outer corners of the grid, drag them if not. The filled one is the top left in the game, "
		                     "double-click another one to change that. Redo looks for the board again."));
		break;
	case Stage::Reading:
		m_view.showStatus(tr("Board selected. Redo to change the corners."));
		break;
	}
}

void CameraPreviewPresenter::onTurnedOn() {
	showDevices();
	showProgress();
	open(); // The corners are gone with every turn off, so they are needed again.
}

void CameraPreviewPresenter::onTurnedOff() {
	// Nothing of the camera stays, see docs/Privacy.md.
	stopSearch();
	m_corners.reset();
	m_stage   = Stage::Searching;
	m_devices = {};
	m_view.showCorners({});
	m_view.enableButtons(false, false);
	m_view.showImage({});
	m_view.showDevices({}, std::nullopt);
	m_view.showStatus(tr("The camera is off."));
}

void CameraPreviewPresenter::onFailed(const QString& reason) {
	showDevices(); // Maybe another one works.
	m_view.showStatus(reason);
}

void CameraPreviewPresenter::onFrame(const QImage& frame) {
	if (m_stage == Stage::Reading) {
		return; // The board is shown once read.
	}
	if (!m_corners) {
		m_corners = centredCorners(frame.size());
		showProgress();
	}
	if (m_stage == Stage::Searching) {
		search(frame);
	}
	m_view.showImage(frame);
	assert(m_corners);
	m_view.showCorners(toQPoints(*m_corners));
}

void CameraPreviewPresenter::search(const QImage& frame) {
	static constexpr std::chrono::milliseconds SEARCH_PAUSE{500}; //!< Spares the processor while there is no board to find.

	if (m_searching || (m_lastSearch.isValid() && m_lastSearch.durationElapsed() < SEARCH_PAUSE)) {
		return;
	}
	m_searching = true;
	m_search.setFuture(QtConcurrent::run([frame] { return suggestCorners(toImage(frame)); }));
}

void CameraPreviewPresenter::stopSearch() {
	m_searching = false;
	m_search.waitForFinished(); // It holds a frame.
	m_search.setFuture({});
	m_lastSearch.invalidate();
}

void CameraPreviewPresenter::onSearched() {
	if (!m_searching) {
		return; // Stopped in the meantime, there is no result.
	}
	m_searching = false;
	m_lastSearch.start();

	const std::optional<BoardCorners> found = m_search.result();
	if (!found || m_stage != Stage::Searching) {
		return; // Corners the user placed stay.
	}
	m_corners = found;
	m_stage   = Stage::Placing;
	m_view.showCorners({}); // Ends a drag, it would pull a corner back.
	m_view.showCorners(toQPoints(*found));
	showProgress();
}

void CameraPreviewPresenter::onBoardRead(const BoardReading& reading) {
	if (reading.image.data.empty()) {
		redo();
		m_view.showStatus(tr("These corners span no board. Drag them onto the corners of the grid."));
		return;
	}
	m_view.showBoard(toQImage(reading.image), toQPoints(reading.intersections), reading.board);
	if (reading.covered) {
		m_view.showStatus(tr("Something is over the board. The stones are read once it is clear."));
	} else if (reading.board.size() == 0) {
		m_view.showStatus(tr("No grid found. Redo to put the circles exactly onto the outer corners of the grid. Keep the board clear, and more light may help too."));
	} else {
		showProgress();
	}
}

} // namespace tengen::vision::gui
