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
	void open(); //!< Show the view and turn the camera on. Closing it turns the camera off.

private:
	void refreshDevices(); //!< Looks for cameras again. Tries to turn the camera on if it is off.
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
	Camera& m_camera;                 //!< Off once the view is closed.
	CameraBoardReader& m_boardReader; //!< Runs once all corners are picked.

	QList<QCameraDevice> m_devices; //!< The ones the view lists.
	BoardCorners m_corners{};       //!< In frame coordinates.
	std::size_t m_picked{0};        //!< How many of them.
	QImage m_frame;                 //!< The latest while picking corners, shown again by Redo. Dropped once the board is selected.
};

} // namespace tengen::vision::gui
