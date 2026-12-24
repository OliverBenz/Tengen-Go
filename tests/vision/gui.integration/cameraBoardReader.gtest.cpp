#include "vision/gui/cameraBoardReader.hpp"
#include "core/serializer.hpp"
#include "vision/gui/camera.hpp"

#include <gtest/gtest.h>

#include <QCoreApplication>
#include <QDeadlineTimer>
#include <QImage>
#include <QSettings>
#include <QTemporaryDir>

#include <cstddef>
#include <vector>

namespace tengen::vision::gui {
namespace gtest {

static constexpr BoardCorners CORNERS{{{478.f, 380.f}, {1003.f, 370.f}, {1080.f, 823.f}, {439.f, 874.f}}};

namespace {

//! Photos stand in for the camera, which is never turned on.
class CameraBoardReaderTest : public ::testing::Test {
protected:
	CameraBoardReaderTest() {
		QObject::connect(&reader, &CameraBoardReader::boardRead, &reader, [this](const BoardReading& reading) { boards.push_back(reading.board); });
	}

	//! False if no board is read.
	bool readFrame() {
		const std::size_t before = boards.size();
		for (const QDeadlineTimer deadline(5000); boards.size() == before && !deadline.hasExpired();) {
			emit camera.frameReady(photo); // Like a camera, until one is read.
			QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
		}
		return boards.size() == before + 1u;
	}

	int argc{1};
	char name[5]{"test"};
	char* argv[2]{name, nullptr};
	QCoreApplication application{argc, argv};

	QImage photo{PATH_TEST_IMG "game_simple/size_13/move_3.png"};
	QTemporaryDir directory;
	QSettings settings{directory.filePath("settings.ini"), QSettings::IniFormat};
	Camera camera{settings, [] { return false; }};
	CameraBoardReader reader{camera};
	std::vector<Board> boards; //!< All that were read.
};

} // namespace

TEST_F(CameraBoardReaderTest, ReadsBoard) {
	const auto expected = readBoard(PATH_TEST_IMG "game_simple/size_13/move_3.txt");
	ASSERT_TRUE(expected) << expected.error();

	reader.start(CORNERS);
	for (unsigned frame = 0; frame < 30u && (boards.empty() || boards.back() != *expected); ++frame) { // Stones are debounced.
		ASSERT_TRUE(readFrame());
	}
	EXPECT_EQ(boards.back(), *expected);
}

TEST_F(CameraBoardReaderTest, ReadsNothingWhileStopped) {
	emit camera.frameReady(photo); // Not started yet.
	reader.start(CORNERS);
	emit camera.frameReady(photo);
	reader.stop(); // The read is still running.
	emit camera.frameReady(photo);

	for (const QDeadlineTimer deadline(300); !deadline.hasExpired();) {
		QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
	}
	EXPECT_TRUE(boards.empty());
}

TEST_F(CameraBoardReaderTest, StopsWhenCameraTurnsOff) {
	reader.start(CORNERS);
	emit camera.frameReady(photo);
	emit camera.turnedOff(); // The read is still running.
	emit camera.frameReady(photo);

	for (const QDeadlineTimer deadline(300); !deadline.hasExpired();) {
		QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
	}
	EXPECT_TRUE(boards.empty());
}

TEST_F(CameraBoardReaderTest, ReadsAgainAfterRestart) {
	reader.start(CORNERS);
	emit camera.frameReady(photo);
	reader.start(CORNERS); // Drops the read still running.
	EXPECT_TRUE(readFrame());
	EXPECT_EQ(boards.size(), 1u);
}

} // namespace gtest
} // namespace tengen::vision::gui
