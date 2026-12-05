#pragma once

#include <QImage>
#include <QList>
#include <QPointF>
#include <QPolygonF>
#include <QRectF>
#include <QStringList>
#include <QWidget>

#include <optional>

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
	//! A null image clears it. The lines and stone outlines go on top, in image coordinates.
	void showImage(const QImage& image, const QList<QPolygonF>& lines = {}, const QList<QRectF>& blackStones = {}, const QList<QRectF>& whiteStones = {});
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
