#include "vision/gui/cameraPreviewView.hpp"

#include "imageView.hpp"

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
	m_accept      = new QPushButton(tr("Accept"), this);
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
	bottomRow->addWidget(m_accept);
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
	connect(m_image, &ImageView::cornerMoved, this, &CameraPreviewView::cornerMoved);
	connect(m_image, &ImageView::cornerDoubleClicked, this, &CameraPreviewView::cornerDoubleClicked);
	connect(m_accept, &QPushButton::clicked, this, &CameraPreviewView::acceptRequested);
	connect(m_redo, &QPushButton::clicked, this, &CameraPreviewView::redoRequested);
}

void CameraPreviewView::showDevices(const QStringList& names, const std::optional<int> selected) {
	m_devices->clear();
	m_devices->addItems(names);
	m_devices->setCurrentIndex(selected.value_or(-1)); // -1 shows none.
	m_preview->setVisible(!names.isEmpty());
	m_accept->setVisible(!names.isEmpty());
	m_redo->setVisible(!names.isEmpty());
}

void CameraPreviewView::showImage(const QImage& image) {
	m_image->setImage(image);
	m_image->setIntersections({}, Board(0u));
}

void CameraPreviewView::showBoard(const QImage& image, const std::vector<QPointF>& intersections, const Board& board) {
	m_image->setImage(image);
	m_image->setIntersections(intersections, board);
}

void CameraPreviewView::showCorners(const std::vector<QPointF>& corners) {
	m_image->setCorners(corners);
}

void CameraPreviewView::enableButtons(const bool accept, const bool redo) {
	m_accept->setEnabled(accept);
	m_redo->setEnabled(redo);
}

void CameraPreviewView::showStatus(const QString& text) {
	m_status->setText(text);
}

bool CameraPreviewView::askMayUseCamera() {
	const QString text = tr("Tengen can follow a game on a real board with a camera. "
	                        "It looks for cameras and uses one only while the camera switch is on.\n\n"
	                        "Use a camera?");
	return QMessageBox::question(parentWidget(), tr("Camera"), text) == QMessageBox::Yes; // Over the main window, where the switch is.
}

} // namespace tengen::vision::gui
