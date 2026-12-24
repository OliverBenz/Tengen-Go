#pragma once

#include "model/board.hpp"

#include <QImage>
#include <QPointF>
#include <QStringList>
#include <QWidget>

#include <cstddef>
#include <optional>
#include <vector>

class QComboBox;
class QLabel;
class QPushButton;

namespace tengen::vision::gui {

class ImageView;

//! Window showing the camera image, with the choice of camera at the top. The board corners are dragged on the image.
class CameraPreviewView : public QWidget {
	Q_OBJECT

public:
	explicit CameraPreviewView(QWidget* parent = nullptr);

	void showDevices(const QStringList& names, std::optional<int> selected); //!< No names hides the image and the buttons.
	void showImage(const QImage& image);                                     //!< A null image clears it.
	//! Marks the stones on the image. Intersections go column by column.
	void showBoard(const QImage& image, const std::vector<QPointF>& intersections, const Board& board);
	void showCorners(const std::vector<QPointF>& corners); //!< In image coordinates. The first one is drawn filled.
	void enableButtons(bool accept, bool redo);
	void showStatus(const QString& text);
	bool askMayUseCamera(); //!< True if the user agrees.

signals:
	void deviceChosen(int index);
	void refreshRequested();
	void cornerMoved(std::size_t index, QPointF corner); //!< In image coordinates.
	void cornerDoubleClicked(std::size_t index);
	void acceptRequested();
	void redoRequested();

private:
	QComboBox* m_devices{nullptr}; //!< Camera choice.
	QWidget* m_preview{nullptr};   //!< The image. Hidden without a camera.
	ImageView* m_image{nullptr};   //!< With the board corners.
	QLabel* m_status{nullptr};     //!< What to do next, or what went wrong. Also without a camera.
	QPushButton* m_accept{nullptr};
	QPushButton* m_redo{nullptr};
};

} // namespace tengen::vision::gui
