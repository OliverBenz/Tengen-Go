#pragma once

#include "vision/boardReader.hpp"

#include <QElapsedTimer>
#include <QFutureWatcher>
#include <QImage>
#include <QObject>

#include <optional>

namespace tengen::vision::gui {

class Camera;

//! Reads the board on the camera's frames, off the GUI thread. Needs no window. Stops when the camera turns off.
class CameraBoardReader : public QObject {
	Q_OBJECT

public:
	explicit CameraBoardReader(Camera& camera);
	~CameraBoardReader() override; //!< Waits for a read still running, it uses the reader.

	void start(const BoardCorners& corners); //!< Read the board within the corners, in frame coordinates.
	void stop();                             //!< Drops a read still running. No boardRead() until started again.

signals:
	void boardRead(const BoardReading& reading);

private:
	void onFrame(const QImage& frame);
	void onRead();

private:
	std::optional<BoardCorners> m_corners; //!< Nullopt while stopped.
	BoardReader m_reader;
	QFutureWatcher<BoardReading> m_read; //!< The latest board.
	QElapsedTimer m_lastRead;            //!< Since the last read started. Invalid while stopped.
	bool m_reading{false};               //!< Until onRead(). The watcher stops running earlier, a new future would drop the result.
};

} // namespace tengen::vision::gui
