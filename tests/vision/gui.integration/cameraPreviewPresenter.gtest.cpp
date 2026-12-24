#include "vision/gui/cameraPreviewPresenter.hpp"
#include "core/serializer.hpp"
#include "imageView.hpp"
#include "vision/gui/camera.hpp"
#include "vision/gui/cameraBoardReader.hpp"
#include "vision/gui/cameraPreviewView.hpp"

#include <gtest/gtest.h>

#include <QApplication>
#include <QDeadlineTimer>
#include <QImage>
#include <QMouseEvent>
#include <QPushButton>
#include <QSettings>
#include <QTemporaryDir>
#include <QThreadPool>

#include <algorithm>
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

	//! Lets a running search end and its result arrive.
	static void finishSearch() {
		ASSERT_TRUE(QThreadPool::globalInstance()->waitForDone(5000));
		QCoreApplication::processEvents();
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

TEST_F(CameraPreviewPresenterTest, AcceptsOnlyPlacedCorners) {
	emit camera.frameReady(photo);
	EXPECT_FALSE(isEnabled("Accept"));
	dragCorners(0);
	EXPECT_TRUE(isEnabled("Accept"));
	emit camera.turnedOff();
	EXPECT_FALSE(isEnabled("Accept"));
}

TEST_F(CameraPreviewPresenterTest, PlacesTheCornersOnTheBoard) {
	emit camera.frameReady(photo);
	finishSearch();
	ASSERT_TRUE(isEnabled("Accept"));

	emit view.cornerDoubleClicked(2); // Found from the bottom right on, the photo's game starts at the top left.
	emit view.acceptRequested();
	EXPECT_TRUE(reads(photoBoard));
}

TEST_F(CameraPreviewPresenterTest, SearchLeavesCornersOfTheUserAlone) {
	emit camera.frameReady(photo);
	dragCorners(0); // The search is still running. Its corners would turn the board.
	finishSearch();
	emit view.acceptRequested();
	EXPECT_TRUE(reads(photoBoard));
}

//! After a redo the camera may have moved, so the old corners are worth nothing.
TEST_F(CameraPreviewPresenterTest, RedoLooksForTheBoardAgain) {
	emit camera.frameReady(photo);
	emit view.cornerMoved(0, QPointF(100.0, 100.0));
	emit view.redoRequested();
	EXPECT_FALSE(isEnabled("Accept"));
	emit camera.frameReady(photo);
	finishSearch();
	ASSERT_TRUE(isEnabled("Accept"));

	emit view.cornerDoubleClicked(2);
	emit view.acceptRequested();
	EXPECT_TRUE(reads(photoBoard));
}

TEST_F(CameraPreviewPresenterTest, FoundCornersEndADrag) {
	auto* image = view.findChild<ImageView*>();
	ASSERT_NE(image, nullptr);
	image->resize(photo.size()); // Widget and image coordinates are the same.
	const auto send = [&](const QEvent::Type type, const QPointF position) {
		QMouseEvent event(type, position, position, type == QEvent::MouseMove ? Qt::NoButton : Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
		QCoreApplication::sendEvent(image, &event);
	};
	int moves = 0;
	QObject::connect(&view, &CameraPreviewView::cornerMoved, &view, [&moves] { ++moves; });

	emit camera.frameReady(photo);
	const double half = 0.3 * std::min(photo.width(), photo.height());
	const QPointF first(0.5 * photo.width() + half, 0.5 * photo.height() + half); // Where it waits to be dragged.
	send(QEvent::MouseButtonPress, first);
	send(QEvent::MouseMove, first);
	ASSERT_EQ(moves, 1); // It is held.
	emit view.redoRequested();
	emit camera.frameReady(photo);
	send(QEvent::MouseButtonPress, first);
	finishSearch();
	ASSERT_TRUE(isEnabled("Accept"));
	send(QEvent::MouseMove, first + QPointF(1.0, 0.0));
	EXPECT_EQ(moves, 1);
}

TEST_F(CameraPreviewPresenterTest, SearchIsDroppedWhenTheCameraTurnsOff) {
	QImage noBoard(photo.size(), QImage::Format_RGB32);
	noBoard.fill(Qt::gray);

	emit camera.frameReady(photo);
	emit camera.turnedOff(); // The search is still running.
	emit camera.frameReady(noBoard);
	finishSearch();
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
