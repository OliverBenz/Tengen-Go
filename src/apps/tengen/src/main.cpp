#include "MainWindow.hpp"
#include "MainWindowPresenter.hpp"
#include "gui/styleSettings.hpp"
#include "gui/styleStore.hpp"
#include "tengen/sessionManager.hpp"
#include "vision/gui/cameraBoardReader.hpp"
#include "vision/gui/cameraPreviewPresenter.hpp"
#include "vision/gui/cameraPreviewView.hpp"
#include "vision/gui/cameraSource.hpp"

#include <QApplication>
#include <QSettings>
#include <QStandardPaths>

int main(int argc, char* argv[]) {
	QApplication application(argc, argv);
	QApplication::setApplicationName("tengen"); // Names our data folders, whatever the executable is called.
	QApplication::setApplicationVersion(TENGEN_VERSION);

	// Same readable file on every platform, instead of e.g. the Windows registry.
	QSettings settings(QStandardPaths::writableLocation(QStandardPaths::AppConfigLocation) + "/settings.ini", QSettings::IniFormat);
	tengen::app::SessionManager sessions; // Outlives the presenter, which holds on to its session.

	tengen::gui::StyleStore styleStore(tengen::gui::loadStyle(settings));
	QObject::connect(&styleStore, &tengen::gui::StyleStore::styleChanged, &styleStore, [&settings](const tengen::gui::Style& style) {
		tengen::gui::saveStyle(settings, style);
	});

	// Setup and show UI
	tengen::gui::MainWindow window(styleStore.style());
	tengen::MainWindowPresenter presenter(window, sessions, styleStore);

	// Camera preview, opened from the menu
	tengen::vision::gui::CameraSource camera;
	tengen::vision::gui::CameraBoardReader boardReader(camera);
	tengen::vision::gui::CameraPreviewView preview(&window);
	tengen::vision::gui::CameraPreviewPresenter previewPresenter(preview, camera, boardReader, settings);
	QObject::connect(&window, &tengen::gui::MainWindow::cameraPreviewRequested, &previewPresenter, &tengen::vision::gui::CameraPreviewPresenter::open);

	// Moves on the real board go straight to the running game
	QObject::connect(&boardReader, &tengen::vision::gui::CameraBoardReader::boardRead, &boardReader, [&sessions](const tengen::vision::BoardReading& reading) {
		if (auto* physicalBoard = sessions.physicalBoard()) {
			physicalBoard->tryPlaceFrom(reading.board);
		}
	});

	window.resize(1200, 900);
	window.show();

	const auto exitCode = application.exec();
	return exitCode;
}
