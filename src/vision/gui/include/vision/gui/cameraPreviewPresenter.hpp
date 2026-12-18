#pragma once

#include "vision/boardReader.hpp"

#include <QCameraDevice>
#include <QImage>
#include <QList>
#include <QObject>
#include <QPointF>

#include <cstddef>

namespace tengen::vision::gui {

class Camera;
class CameraBoardReader;
class CameraPreviewView;

//! Lets the user watch a camera and pick the board corners on it. Shows the board with its grid and stones once all are picked.
class CameraPreviewPresenter : public QObject {
	Q_OBJECT

public:
	CameraPreviewPresenter(CameraPreviewView& view, Camera& camera, CameraBoardReader& boardReader);

public slots:
	void open(); //!< Show the view. Does not turn the camera on.

private:
	void refreshDevices(); //!< Looks for cameras again. Only while the camera is on.
	void showDevices();
	void chooseDevice(int index);
	void pickCorner(QPointF corner);
	void redo();         //!< Drop the corners and go back to picking.
	void showProgress(); //!< What to do next.

	void onTurnedOn();
	void onTurnedOff();
	void onFailed(const QString& reason);
	void onFrame(const QImage& frame);
	void onBoardRead(const BoardReading& reading);

private:
	CameraPreviewView& m_view;
	Camera& m_camera;
	CameraBoardReader& m_boardReader; //!< Runs once all corners are picked.

	QList<QCameraDevice> m_devices; //!< The ones the view lists.
	BoardCorners m_corners{};       //!< In frame coordinates.
	std::size_t m_picked{0};        //!< How many of them.
	QImage m_frame;                 //!< The latest while picking corners, shown again by Redo. Dropped once the board is selected.
};

} // namespace tengen::vision::gui
