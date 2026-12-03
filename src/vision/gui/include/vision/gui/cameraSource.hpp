#pragma once

#include <QCamera>
#include <QCameraDevice>
#include <QImage>
#include <QList>
#include <QMediaCaptureSession>
#include <QObject>
#include <QStringList>
#include <QVideoSink>

#include <memory>
#include <optional>

namespace tengen::vision::gui {

//! The connected cameras, one of them delivering frames. Off until started.
class CameraSource : public QObject {
	Q_OBJECT

public:
	explicit CameraSource(QObject* parent = nullptr);

	QStringList refresh();               //!< Look for cameras again. Returns the names to select() from.
	std::optional<int> selected() const; //!< The running one.
	void start();                        //!< Run the system's default camera.
	void select(int index);              //!< Run this one. Restarts it if it runs already.
	void stop();

signals:
	void frameReady(const QImage& frame);
	void failed(const QString& reason); //!< No frames: in use, not permitted...

private:
	QList<QCameraDevice> m_devices;    //!< As of the last refresh().
	std::unique_ptr<QCamera> m_camera; //!< The selected device. Only while selected, it keeps the device open.
	QVideoSink m_sink;                 //!< Receives its frames.
	QMediaCaptureSession m_session;    //!< Connects both. After them: released first.
};

} // namespace tengen::vision::gui
