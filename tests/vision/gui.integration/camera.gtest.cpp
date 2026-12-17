#include "vision/gui/camera.hpp"

#include <gtest/gtest.h>

#include <QSettings>
#include <QTemporaryDir>

namespace tengen::vision::gui {
namespace gtest {

// Never agree in a test: it would turn on the camera of whoever runs it.
TEST(CameraTest, StaysOffWhenDeclined) {
	const QTemporaryDir directory;
	QSettings settings(directory.filePath("settings.ini"), QSettings::IniFormat);
	unsigned asked = 0;
	Camera camera(settings, [&asked] {
		++asked;
		return false;
	});
	EXPECT_FALSE(camera.isOn());

	EXPECT_FALSE(camera.turnOn());
	EXPECT_FALSE(camera.turnOn());
	EXPECT_EQ(asked, 2u); // Asked again: declining is not remembered as a yes.
	EXPECT_TRUE(settings.allKeys().isEmpty());
	EXPECT_FALSE(camera.isOn());
}

TEST(CameraTest, ChoosingOneLeavesItOff) {
	const QTemporaryDir directory;
	QSettings settings(directory.filePath("settings.ini"), QSettings::IniFormat);
	unsigned asked = 0;
	Camera camera(settings, [&asked] {
		++asked;
		return false;
	});
	camera.use(QCameraDevice{});
	EXPECT_EQ(asked, 0u); // It did not even try.
	EXPECT_FALSE(camera.isOn());
}

} // namespace gtest
} // namespace tengen::vision::gui
