#include "CameraPresenter.hpp"
#include "MainWindow.hpp"
#include "MainWindowPresenter.hpp"
#include "gui/styleSettings.hpp"
#include "gui/styleStore.hpp"
#include "tengen/sessionManager.hpp"
#include "vision/gui/camera.hpp"
#include "vision/gui/cameraBoardReader.hpp"
#include "vision/gui/cameraPreviewPresenter.hpp"
#include "vision/gui/cameraPreviewView.hpp"

#include <QApplication>
#include <QSettings>
#include <QStandardPaths>

namespace tengen {

namespace {

//! Creates everything the app consists of and connects it.
class Application {
public:
	Application() {
		QObject::connect(&m_styleStore, &gui::StyleStore::styleChanged, &m_styleStore, [this](const gui::Style& style) { gui::saveStyle(m_settings, style); });
		QObject::connect(&m_window, &gui::MainWindow::cameraPreviewRequested, &m_previewPresenter, &vision::gui::CameraPreviewPresenter::open);

		// Moves on the real board go straight to the running game
		QObject::connect(&m_boardReader, &vision::gui::CameraBoardReader::boardRead, &m_boardReader, [this](const vision::BoardReading& reading) {
			if (auto* physicalBoard = m_sessions.physicalBoard()) {
				physicalBoard->tryPlaceFrom(reading.board);
			}
		});
	}

	void show() {
		m_window.resize(1200, 900);
		m_window.show();
	}

private: // In this order: each one only uses those above it.
	// Same readable file on every platform, instead of e.g. the Windows registry.
	QSettings m_settings{QStandardPaths::writableLocation(QStandardPaths::AppConfigLocation) + "/settings.ini", QSettings::IniFormat};
	app::SessionManager m_sessions;

	gui::StyleStore m_styleStore{gui::loadStyle(m_settings)};
	gui::MainWindow m_window{m_styleStore.style()};
	MainWindowPresenter m_presenter{m_window, m_sessions, m_styleStore};

	// Camera, optional
	vision::gui::CameraPreviewView m_preview{&m_window};
	vision::gui::Camera m_camera{m_settings, [this] { return m_preview.askMayUseCamera(); }};
	vision::gui::CameraBoardReader m_boardReader{m_camera};
	CameraPresenter m_cameraPresenter{m_window, m_camera};
	vision::gui::CameraPreviewPresenter m_previewPresenter{m_preview, m_camera, m_boardReader};
};

} // namespace

} // namespace tengen

int main(int argc, char* argv[]) {
	QApplication qtApplication(argc, argv);
	QApplication::setApplicationName("tengen"); // Names our data folders, whatever the executable is called.
	QApplication::setApplicationVersion(TENGEN_VERSION);

	tengen::Application application;
	application.show();
	return QApplication::exec();
}
