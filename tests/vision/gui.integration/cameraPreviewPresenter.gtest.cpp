#include "vision/gui/cameraPreviewPresenter.hpp"
#include "core/serializer.hpp"
#include "vision/gui/camera.hpp"
#include "vision/gui/cameraBoardReader.hpp"
#include "vision/gui/cameraPreviewView.hpp"

#include <gtest/gtest.h>

#include <QApplication>
#include <QDeadlineTimer>
#include <QImage>
#include <QPushButton>
#include <QSettings>
#include <QTemporaryDir>

#include <cstddef>
#include <vector>

namespace tengen::vision::gui {
namespace gtest {

static constexpr BoardCorners CORNERS{{{478.f, 380.f}, {1003.f, 370.f}, {1080.f, 823.f}, {439.f, 874.f}}}; //!< Of the photo, from the game's top left.

namespace {

//! Photos stand in for the camera, which is never turned on.
class CameraPreviewPresenterTest : public ::testing::Test {
protected:
	CameraPreviewPresenterTest() {
		QObject::connect(&reader, &CameraBoardReader::boardRead, &reader, [this](const BoardReading& reading) { boards.push_back(reading.board); });
	}

	//! Drags all circles, the first one onto CORNERS[first] and so on around the board.
	void dragCorners(const std::size_t first) {
		for (std::size_t i = 0; i < CORNERS.size(); ++i) {
			const Point corner = CORNERS[(first + i) % CORNERS.size()];
			emit view.cornerMoved(i, QPointF(corner.x, corner.y));
		}
	}

	//! Sends frames until the board is read as expected. False if that takes too long.
	bool reads(const Board& expected) {
		boards.clear();
		for (const QDeadlineTimer deadline(5000); (boards.empty() || boards.back() != expected) && !deadline.hasExpired();) {
			emit camera.frameReady(photo);
			QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
		}
		return !boards.empty() && boards.back() == expected;
	}

	bool isEnabled(const QString& button) const {
		for (const QPushButton* candidate: view.findChildren<QPushButton*>()) {
			if (candidate->text() == button) {
				return candidate->isEnabled();
			}
		}
		ADD_FAILURE() << "no button " << button.toStdString();
		return false;
	}

	const bool offscreen{qputenv("QT_QPA_PLATFORM", "offscreen")}; //!< Before the application: needs no display.
	int argc{1};
	char name[5]{"test"};
	char* argv[2]{name, nullptr};
	QApplication application{argc, argv};

	QImage photo{PATH_TEST_IMG "game_simple/size_13/move_3.png"};
	Board photoBoard{readBoard(PATH_TEST_IMG "game_simple/size_13/move_3.txt").value_or(Board{0u})};
	QTemporaryDir directory;
	QSettings settings{directory.filePath("settings.ini"), QSettings::IniFormat};
	Camera camera{settings, [] { return false; }};
	CameraBoardReader reader{camera};
	CameraPreviewView view;
	CameraPreviewPresenter presenter{view, camera, reader};
	std::vector<Board> boards; //!< All that were read.
};

} // namespace

TEST_F(CameraPreviewPresenterTest, AcceptsOnlyWithAFrame) {
	EXPECT_FALSE(isEnabled("Accept"));
	emit camera.frameReady(photo);
	EXPECT_TRUE(isEnabled("Accept"));
	emit camera.turnedOff();
	EXPECT_FALSE(isEnabled("Accept"));
}

TEST_F(CameraPreviewPresenterTest, DoubleClickedCornerIsTheTopLeftOfTheGame) {
	emit camera.frameReady(photo);
	dragCorners(1); // The game's top left is the last one.
	emit view.cornerDoubleClicked(3);
	emit view.acceptRequested();

	EXPECT_TRUE(reads(photoBoard));
}

TEST_F(CameraPreviewPresenterTest, RedoKeepsTheCorners) {
	emit camera.frameReady(photo);
	dragCorners(0);
	emit view.acceptRequested();
	EXPECT_TRUE(isEnabled("Redo"));
	emit view.redoRequested();
	emit camera.frameReady(photo);
	emit view.acceptRequested();
	EXPECT_TRUE(reads(photoBoard));
}

TEST_F(CameraPreviewPresenterTest, CornersWithoutABoardCanBeCorrected) {
	emit camera.frameReady(photo);
	for (std::size_t i = 0; i < CORNERS.size(); ++i) {
		emit view.cornerMoved(i, QPointF(100.0, 100.0));
	}
	emit view.acceptRequested();
	for (const QDeadlineTimer deadline(5000); !isEnabled("Accept") && !deadline.hasExpired();) {
		emit camera.frameReady(photo);
		QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
	}
	ASSERT_TRUE(isEnabled("Accept"));

	dragCorners(0);
	emit view.acceptRequested();
	EXPECT_TRUE(reads(photoBoard));
}

} // namespace gtest
} // namespace tengen::vision::gui
