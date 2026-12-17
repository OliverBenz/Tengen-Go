#pragma once

#include "vision/boardReader.hpp"

#include <QImage>
#include <QObject>
#include <QPointF>

#include <cstddef>

class QSettings;

namespace tengen::vision::gui {

class CameraBoardReader;
class CameraPreviewView;
class CameraSource;

//! Lets the user watch a camera and pick the board corners on it. Shows the board with its grid and stones once all are picked.
class CameraPreviewPresenter : public QObject {
	Q_OBJECT

public:
	CameraPreviewPresenter(CameraPreviewView& view, CameraSource& camera, CameraBoardReader& boardReader, QSettings& settings);

public slots:
	void open(); //!< Show the view. The camera runs until it is closed. The first time asks whether the camera may be used.

private:
	void refreshDevices();
	void chooseDevice(int index);
	void pickCorner(QPointF corner);
	void redo();         //!< Drop the corners and go back to picking.
	void showProgress(); //!< What to do next.

	void onClosed();
	void onFailed(const QString& reason);
	void onFrame(const QImage& frame);
	void onBoardRead(const BoardReading& reading);

private:
	CameraPreviewView& m_view;
	CameraSource& m_camera;
	CameraBoardReader& m_boardReader; //!< Runs once all corners are picked.
	QSettings& m_settings;            //!< Remembers that the camera may be used.

	BoardCorners m_corners{}; //!< In frame coordinates.
	std::size_t m_picked{0};  //!< How many of them.
	QImage m_frame;           //!< The latest while picking corners, shown again by Redo. Dropped once the board is selected.
	bool m_failed{false};     //!< The status shows a camera error, until frames come again.
};

} // namespace tengen::vision::gui
