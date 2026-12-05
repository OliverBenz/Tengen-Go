#pragma once

#include <QCamera>
#include <QCameraDevice>
#include <QImage>
#include <QList>
#include <QMediaCaptureSession>
#include <QMediaDevices>
#include <QObject>
#include <QStringList>
#include <QVideoSink>

#include <memory>
#include <optional>

namespace tengen::vision::gui {

//! The connected cameras, one of them delivering frames. Off until started.
//! While started, drops an unplugged camera and runs the default one once a camera is plugged in.
class CameraSource : public QObject {
	Q_OBJECT

public:
	explicit CameraSource(QObject* parent = nullptr);

	QStringList refresh();               //!< Look for cameras again. Returns the names to select() from.
	std::optional<int> selected() const; //!< The one running, or trying to.
	void start();                        //!< Run the system's default camera.
	void select(int index);              //!< Run this one. Restarts it if it runs already.
	void stop();

signals:
	void frameReady(const QImage& frame);
	void failed(const QString& reason); //!< No frames: in use, not permitted, unplugged...
	void devicesChanged();              //!< A camera was plugged in or out. refresh() lists them.
	void restarted();                   //!< Runs the default camera by itself after plugging.

private:
	void run(const QCameraDevice& device);
	int defaultIndex() const;
	void onDevicesChanged();

private:
	QMediaDevices m_mediaDevices;      //!< Reports cameras plugged in or out.
	bool m_running{false};             //!< Between start() or select() and stop().
	QList<QCameraDevice> m_devices;    //!< As of the last refresh().
	std::unique_ptr<QCamera> m_camera; //!< The running one. Keeps it open.
	QVideoSink m_sink;                 //!< Receives its frames.
	QMediaCaptureSession m_session;    //!< Connects both. After them: released first.
};

} // namespace tengen::vision::gui
