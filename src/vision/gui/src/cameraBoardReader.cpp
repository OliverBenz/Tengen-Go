#include "vision/gui/cameraBoardReader.hpp"

#include "vision/gui/camera.hpp"

#include <QtConcurrentRun>

#include <cstddef>

namespace tengen::vision::gui {

static Image toImage(const QImage& image) {
	const QImage bgrImage = image.convertToFormat(QImage::Format_BGR888);
	Image result{.width = bgrImage.width(), .height = bgrImage.height(), .data = {}};
	result.data.reserve(std::size_t{3} * static_cast<std::size_t>(bgrImage.width()) * static_cast<std::size_t>(bgrImage.height()));
	for (int y = 0; y < bgrImage.height(); ++y) { // Its rows may be padded, an Image's are not.
		result.data.insert(result.data.end(), bgrImage.constScanLine(y), bgrImage.constScanLine(y) + qsizetype{3} * bgrImage.width());
	}
	return result;
}

CameraBoardReader::CameraBoardReader(Camera& camera) {
	connect(&camera, &Camera::frameReady, this, &CameraBoardReader::onFrame);
	connect(&camera, &Camera::turnedOff, this, &CameraBoardReader::stop);
	connect(&m_read, &QFutureWatcher<BoardReading>::finished, this, &CameraBoardReader::onRead);
}

CameraBoardReader::~CameraBoardReader() {
	m_read.waitForFinished();
}

void CameraBoardReader::start(const BoardCorners& corners) {
	stop(); // A read still running belongs to the old corners.
	m_corners = corners;
}

void CameraBoardReader::stop() {
	m_corners.reset();
	m_reading = false;
	m_read.waitForFinished(); // It uses the reader.
	m_read.setFuture({});     // Drops the last board, see docs/Privacy.md.
}

void CameraBoardReader::onFrame(const QImage& frame) {
	// While reading, skip the frame, the next one is newer.
	if (!m_corners || m_reading) {
		return;
	}
	m_reading = true;
	m_read.setFuture(QtConcurrent::run([this, frame, corners = *m_corners] { return m_reader.read(toImage(frame), corners); }));
}

void CameraBoardReader::onRead() {
	// Stopped in the meantime, there is no result.
	if (!m_reading) {
		return;
	}
	m_reading                  = false;
	const BoardReading reading = m_read.result(); // A copy: a listener may call stop().
	emit boardRead(reading);
}

} // namespace tengen::vision::gui
