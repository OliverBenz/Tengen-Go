#pragma once

#include "vision/boardReader.hpp"

#include <QCameraDevice>
#include <QElapsedTimer>
#include <QFutureWatcher>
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

//! Lets the user watch a camera and place the board corners on it, on the board if it finds one. Shows the board with its grid and stones once they are accepted.
class CameraPreviewPresenter : public QObject {
	Q_OBJECT

public:
	CameraPreviewPresenter(CameraPreviewView& view, Camera& camera, CameraBoardReader& boardReader);

public slots:
	void open(); //!< Show the view. Does not turn the camera on.

private:
	enum class Stage {
		Searching, //!< Looking for the board, the corners are a guess.
		Placing,   //!< The corners were found or touched by the user, who corrects and accepts them.
		Reading,   //!< The corners are accepted, the board is read.
	};

	void refreshDevices(); //!< Looks for cameras again. Only while the camera is on.
	void showDevices();
	void chooseDevice(int index);
	void moveCorner(std::size_t index, QPointF corner);
	void makeFirst(std::size_t index); //!< The corner the game shows at the top left.
	void accept();                     //!< Read the board within the corners.
	void redo();                       //!< One step back: from reading to placing the corners, from there to looking for the board.
	void showProgress();               //!< What to do next.
	void search(const QImage& frame);  //!< Look for the board, off the GUI thread.
	void stopSearch();                 //!< Drops a search still running and its frame.

	void onTurnedOn();
	void onTurnedOff();
	void onFailed(const QString& reason);
	void onFrame(const QImage& frame);
	void onSearched();
	void onBoardRead(const BoardReading& reading);

private:
	CameraPreviewView& m_view;
	Camera& m_camera;
	CameraBoardReader& m_boardReader; //!< Runs once the corners are accepted.

	QList<QCameraDevice> m_devices;        //!< The ones the view lists.
	std::optional<BoardCorners> m_corners; //!< In frame coordinates. Nullopt until the first frame.
	Stage m_stage{Stage::Searching};

	QFutureWatcher<std::optional<BoardCorners>> m_search;
	QElapsedTimer m_lastSearch; //!< Since the last search ended. Invalid before the first.
	bool m_searching{false};    //!< Until onSearched().
};

} // namespace tengen::vision::gui
