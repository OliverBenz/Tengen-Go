#pragma once

#include <QCameraDevice>
#include <QImage>
#include <QList>
#include <QObject>

#include <functional>
#include <memory>

class QSettings;

namespace tengen::vision::gui {

//! Looks for the connected cameras. Only after the user agreed to use one, see docs/Privacy.md.
QList<QCameraDevice> availableCameras();

//! The camera the app uses. Off until turned on, delivers frames while on.
//! Never turns on by itself and touches no camera while off, see docs/Privacy.md.
class Camera : public QObject {
	Q_OBJECT

public:
	using AskMayUseCamera = std::function<bool()>; //!< True if the user agrees.

	Camera(QSettings& settings, AskMayUseCamera askMayUseCamera);
	~Camera() override;

	bool turnOn(); //!< The first time asks whether the camera may be used. False if declined, none is connected or it does not start.
	void turnOff();
	bool isOn() const;

	void use(const QCameraDevice& device); //!< Which one to run. Switches over if on, else stays off.
	QCameraDevice device() const;          //!< Null until one was used.

signals:
	void turnedOn();
	void turnedOff(); //!< Everyone drops what they hold of the camera.
	void frameReady(const QImage& frame);
	void failed(const QString& reason); //!< It is off: in use, not permitted, unplugged...

private:
	void fail(const QString& reason);

private:
	QSettings& m_settings; //!< Remembers that the camera may be used.
	AskMayUseCamera m_askMayUseCamera;

	struct Capture;
	QCameraDevice m_device;
	std::unique_ptr<Capture> m_capture; //!< Keeps the camera open. Null while off.
};

} // namespace tengen::vision::gui
