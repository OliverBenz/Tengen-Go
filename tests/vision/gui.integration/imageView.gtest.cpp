#include "imageView.hpp"

#include <gtest/gtest.h>

#include <QApplication>
#include <QImage>
#include <QMouseEvent>

#include <cstddef>
#include <utility>
#include <vector>

namespace tengen::vision::gui {
namespace gtest {

namespace {

//! The image is 400x200 and shown at half its size in a 200x200 widget, so below 50 px of empty space.
class ImageViewTest : public ::testing::Test {
protected:
	ImageViewTest() {
		image.fill(Qt::black);
		view.resize(200, 200);
		view.setImage(image);
		view.setCorners(corners); // In the widget: (50, 70), (150, 70), (150, 130), (50, 130).

		QObject::connect(&view, &ImageView::cornerMoved, &view, [this](const std::size_t index, const QPointF position) { moved.emplace_back(index, position); });
		QObject::connect(&view, &ImageView::cornerDoubleClicked, &view, [this](const std::size_t index) { doubleClicked.push_back(index); });
		QObject::connect(&view, &ImageView::clicked, &view, [this](const QPointF position) { clicked.push_back(position); });
	}

	void send(const QEvent::Type type, const QPointF position, const Qt::MouseButton button = Qt::LeftButton) {
		const bool isMove  = type == QEvent::MouseMove;
		const bool release = type == QEvent::MouseButtonRelease;
		QMouseEvent event(type, position, position, isMove ? Qt::NoButton : button, release ? Qt::NoButton : button, Qt::NoModifier);
		QCoreApplication::sendEvent(&view, &event);
	}

	const bool offscreen{qputenv("QT_QPA_PLATFORM", "offscreen")}; //!< Before the application: needs no display.
	int argc{1};
	char name[5]{"test"};
	char* argv[2]{name, nullptr};
	QApplication application{argc, argv};

	QImage image{400, 200, QImage::Format_RGB32};
	std::vector<QPointF> corners{{100.0, 40.0}, {300.0, 40.0}, {300.0, 160.0}, {100.0, 160.0}};
	ImageView view;
	std::vector<std::pair<std::size_t, QPointF>> moved;
	std::vector<std::size_t> doubleClicked;
	std::vector<QPointF> clicked;
};

} // namespace

TEST_F(ImageViewTest, DraggedCornerFollowsTheMouse) {
	send(QEvent::MouseButtonPress, {153.0, 132.0}); // Not quite its centre, which must not make it jump.
	send(QEvent::MouseMove, {133.0, 112.0});

	ASSERT_EQ(moved.size(), 1u);
	EXPECT_EQ(moved[0].first, 2u);
	EXPECT_EQ(moved[0].second, QPointF(260.0, 120.0));
	EXPECT_TRUE(clicked.empty());
}

//! As in the camera preview: while dragging, frames keep coming and the moved corner is set.
TEST_F(ImageViewTest, DragGoesOnWithNewFramesAndCorners) {
	send(QEvent::MouseButtonPress, {150.0, 130.0});
	send(QEvent::MouseMove, {130.0, 110.0});
	ASSERT_EQ(moved.size(), 1u);
	corners[2] = moved[0].second;
	view.setCorners(corners);
	view.setImage(image);
	send(QEvent::MouseMove, {120.0, 100.0});

	ASSERT_EQ(moved.size(), 2u);
	EXPECT_EQ(moved[1].first, 2u);
	EXPECT_EQ(moved[1].second, QPointF(240.0, 100.0));
}

TEST_F(ImageViewTest, DragEndsWhenTheCornersAreRemoved) {
	send(QEvent::MouseButtonPress, {150.0, 130.0});
	view.setCorners({});
	send(QEvent::MouseMove, {120.0, 100.0});

	EXPECT_TRUE(moved.empty());
}

//! E.g. a dialog opened during the drag and got the release.
TEST_F(ImageViewTest, LostReleaseDoesNotMoveTheCornerLater) {
	send(QEvent::MouseButtonPress, {50.0, 70.0});
	send(QEvent::MouseButtonPress, {100.0, 100.0}); // On no corner.
	send(QEvent::MouseMove, {130.0, 100.0});

	EXPECT_TRUE(moved.empty());
}

TEST_F(ImageViewTest, DraggedCornerStaysOnTheImage) {
	send(QEvent::MouseButtonPress, {50.0, 70.0});
	send(QEvent::MouseMove, {-80.0, 10.0});
	send(QEvent::MouseMove, {280.0, 190.0});

	ASSERT_EQ(moved.size(), 2u);
	EXPECT_EQ(moved[0].second, QPointF(0.0, 0.0));
	EXPECT_EQ(moved[1].second, QPointF(400.0, 200.0));
}

//! Half of its circle is outside the image then.
TEST_F(ImageViewTest, CornerAtTheImageEdgeCanBeGrabbedFromOutside) {
	view.setCorners({{200.0, 0.0}}); // In the widget: (100, 50).
	send(QEvent::MouseButtonPress, {100.0, 45.0});
	send(QEvent::MouseMove, {100.0, 75.0});

	ASSERT_EQ(moved.size(), 1u);
	EXPECT_EQ(moved[0].second, QPointF(200.0, 60.0));
}

TEST_F(ImageViewTest, ReleasedCornerNoLongerMoves) {
	send(QEvent::MouseButtonPress, {50.0, 70.0});
	send(QEvent::MouseButtonRelease, {50.0, 70.0});
	send(QEvent::MouseMove, {100.0, 100.0});

	EXPECT_TRUE(moved.empty());
}

//! The hand is never quite still between the clicks.
TEST_F(ImageViewTest, DoubleClickReportsTheCornerWithoutMovingIt) {
	send(QEvent::MouseButtonPress, {150.0, 70.0});
	send(QEvent::MouseMove, {151.0, 71.0});
	send(QEvent::MouseButtonRelease, {151.0, 71.0});
	send(QEvent::MouseButtonDblClick, {151.0, 71.0});
	send(QEvent::MouseMove, {180.0, 100.0}); // Before the second release.
	send(QEvent::MouseButtonRelease, {180.0, 100.0});

	EXPECT_EQ(doubleClicked, std::vector<std::size_t>{1u});
	EXPECT_TRUE(moved.empty());
}

TEST_F(ImageViewTest, NextToTheCornersIsAPlainClick) {
	send(QEvent::MouseButtonPress, {100.0, 100.0});
	send(QEvent::MouseMove, {130.0, 100.0});
	send(QEvent::MouseButtonDblClick, {100.0, 100.0});

	EXPECT_EQ(clicked, std::vector<QPointF>{QPointF(200.0, 100.0)});
	EXPECT_TRUE(moved.empty());
	EXPECT_TRUE(doubleClicked.empty());
}

TEST_F(ImageViewTest, RightButtonMovesNothing) {
	send(QEvent::MouseButtonPress, {50.0, 70.0}, Qt::RightButton);
	send(QEvent::MouseMove, {100.0, 100.0}, Qt::RightButton);

	EXPECT_TRUE(moved.empty());
}

TEST_F(ImageViewTest, OnlyTheFirstCornerIsFilled) {
	QImage shown(view.size(), QImage::Format_RGB32); // Not grab(), its size depends on the display scaling.
	view.render(&shown);

	EXPECT_GT(shown.pixelColor(50, 70).green(), 100);
	EXPECT_EQ(shown.pixelColor(150, 70).green(), 0);
	EXPECT_EQ(shown.pixelColor(150, 130).green(), 0);
	EXPECT_EQ(shown.pixelColor(50, 130).green(), 0);
}

} // namespace gtest
} // namespace tengen::vision::gui
