#include "vision/gui/cameraPreviewView.hpp"

#include "imageView.hpp"

#include <QCloseEvent>
#include <QComboBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QStyle>
#include <QToolButton>
#include <QVBoxLayout>

namespace tengen::vision::gui {

CameraPreviewView::CameraPreviewView(QWidget* parent)
    : QWidget(parent, Qt::Window) {
	setWindowTitle(tr("Camera Preview"));
	resize(960, 640);

	m_devices     = new QComboBox(this);
	m_preview     = new QWidget(this);
	m_image       = new ImageView(m_preview);
	m_status      = new QLabel(this);
	auto* refresh = new QToolButton(this);
	m_redo        = new QPushButton(tr("Redo"), this);
	m_devices->setPlaceholderText(tr("No camera"));
	m_status->setWordWrap(true);
	refresh->setIcon(style()->standardIcon(QStyle::SP_BrowserReload));
	refresh->setToolTip(tr("Look for cameras again."));

	auto* topRow = new QHBoxLayout();
	topRow->addStretch();
	topRow->addWidget(m_devices);
	topRow->addWidget(refresh);

	auto* bottomRow = new QHBoxLayout();
	bottomRow->addWidget(m_status, 1);
	bottomRow->addWidget(m_redo);

	auto* previewLayout = new QVBoxLayout(m_preview);
	previewLayout->setContentsMargins(0, 0, 0, 0);
	previewLayout->addWidget(m_image);

	auto* layout = new QVBoxLayout(this);
	layout->addLayout(topRow);
	layout->addWidget(m_preview, 1);
	layout->addLayout(bottomRow);

	connect(m_devices, &QComboBox::activated, this, &CameraPreviewView::deviceChosen); // User choices only.
	connect(refresh, &QToolButton::clicked, this, &CameraPreviewView::refreshRequested);
	connect(m_image, &ImageView::clicked, this, &CameraPreviewView::cornerPicked);
	connect(m_redo, &QPushButton::clicked, this, &CameraPreviewView::redoRequested);
}

void CameraPreviewView::showDevices(const QStringList& names, const std::optional<int> selected) {
	m_devices->clear();
	m_devices->addItems(names);
	m_devices->setCurrentIndex(selected.value_or(-1)); // -1 shows none.
	m_devices->setEnabled(!names.isEmpty());
	m_preview->setVisible(!names.isEmpty());
	m_redo->setVisible(!names.isEmpty());
}

void CameraPreviewView::showImage(const QImage& image) {
	m_image->setImage(image);
	m_image->setIntersections({}, {});
}

void CameraPreviewView::showBoard(const QImage& board, const std::vector<QPointF>& intersections, const std::vector<Board::Stone>& stones) {
	m_image->setImage(board);
	m_image->setIntersections(intersections, stones);
}

void CameraPreviewView::addCorner(const QPointF corner) {
	m_image->addMarker(corner);
}

void CameraPreviewView::clearCorners() {
	m_image->clearMarkers();
}

void CameraPreviewView::showStatus(const QString& text) {
	m_status->setText(text);
}

bool CameraPreviewView::askCameraUse() {
	const QString text = tr("The camera preview finds the board of a real game with a camera. "
	                        "Tengen looks for cameras and uses one only while the preview is open.\n\n"
	                        "Use a camera?");
	return QMessageBox::question(parentWidget(), tr("Camera"), text) == QMessageBox::Yes; // Over the main window: the preview isn't shown yet.
}

void CameraPreviewView::closeEvent(QCloseEvent* event) {
	emit closed();
	QWidget::closeEvent(event);
}

} // namespace tengen::vision::gui
