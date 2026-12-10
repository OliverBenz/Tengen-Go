#pragma once

#include "vision/boardReader.hpp"

#include <QImage>
#include <QPointF>
#include <QStringList>
#include <QWidget>

#include <optional>
#include <vector>

class QComboBox;
class QLabel;
class QPushButton;

namespace tengen::vision::gui {

class ImageView;

//! Window showing the camera image, with the choice of camera at the top. Clicking on the image picks the board corners.
class CameraPreviewView : public QWidget {
	Q_OBJECT

public:
	explicit CameraPreviewView(QWidget* parent = nullptr);

	void showDevices(const QStringList& names, std::optional<int> selected); //!< No names greys the choice out and hides the image and Redo.
	void showImage(const QImage& image);                                     //!< A null image clears it.
	//! The board with the stone found on each intersection, in image coordinates.
	void showBoard(const QImage& board, const std::vector<QPointF>& intersections, const std::vector<Stone>& stones);
	void addCorner(QPointF corner); //!< In image coordinates.
	void clearCorners();
	void showStatus(const QString& text);
	bool askCameraUse(); //!< True if the user agrees.

signals:
	void deviceChosen(int index);
	void refreshRequested();
	void cornerPicked(QPointF corner); //!< In image coordinates.
	void redoRequested();
	void closed();

protected:
	void closeEvent(QCloseEvent* event) override;

private:
	QComboBox* m_devices{nullptr}; //!< Camera choice.
	QWidget* m_preview{nullptr};   //!< The image. Hidden without a camera.
	ImageView* m_image{nullptr};   //!< With the picked corners.
	QLabel* m_status{nullptr};     //!< What to do next, or what went wrong. Also without a camera.
	QPushButton* m_redo{nullptr};
};

} // namespace tengen::vision::gui
