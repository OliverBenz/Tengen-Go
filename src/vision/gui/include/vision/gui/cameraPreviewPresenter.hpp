#pragma once

#include "vision/boardReader.hpp"

#include <QCameraDevice>
#include <QImage>
#include <QList>
#include <QObject>
#include <QPointF>

#include <cstddef>
#include <optional>

namespace tengen::vision::gui {

class Camera;
class CameraBoardReader;
class CameraPreviewView;

//! Lets the user watch a camera and place the board corners on it. Shows the board with its grid and stones once they are accepted.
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
	void moveCorner(std::size_t index, QPointF corner);
	void makeFirst(std::size_t index); //!< The corner the game shows at the top left.
	void accept();                     //!< Read the board within the corners.
	void redo();                       //!< Stop reading and go back to placing the corners, from where they are.
	void showProgress();               //!< What to do next.

	void onTurnedOn();
	void onTurnedOff();
	void onFailed(const QString& reason);
	void onFrame(const QImage& frame);
	void onBoardRead(const BoardReading& reading);

private:
	CameraPreviewView& m_view;
	Camera& m_camera;
	CameraBoardReader& m_boardReader; //!< Runs once the corners are accepted.

	QList<QCameraDevice> m_devices;        //!< The ones the view lists.
	std::optional<BoardCorners> m_corners; //!< In frame coordinates. Nullopt until the first frame.
	bool m_accepted{false};
};

} // namespace tengen::vision::gui
