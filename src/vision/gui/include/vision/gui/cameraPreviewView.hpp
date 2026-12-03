#pragma once

#include <QImage>
#include <QPointF>
#include <QStringList>
#include <QWidget>

#include <optional>

class QComboBox;
class QLabel;

namespace tengen::vision::gui {

class ImageView;

//! Window showing the camera image, with the choice of camera at the top. Clicking on the image picks the board corners.
class CameraPreviewView : public QWidget {
	Q_OBJECT

public:
	explicit CameraPreviewView(QWidget* parent = nullptr);

	void showDevices(const QStringList& names, std::optional<int> selected); //!< No names greys the choice out and hides the rest.
	void showImage(const QImage& image);                                     //!< A null image clears it.
	void addCorner(QPointF corner);                                          //!< In image coordinates.
	void clearCorners();
	void showStatus(const QString& text);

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
	QWidget* m_preview{nullptr};   //!< Image, status and redo. Hidden without a camera.
	ImageView* m_image{nullptr};   //!< With the picked corners.
	QLabel* m_status{nullptr};     //!< What to do next, or what went wrong.
};

} // namespace tengen::vision::gui
