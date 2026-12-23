#pragma once

#include "model/board.hpp"

#include <QImage>
#include <QPointF>
#include <QRectF>
#include <QWidget>

#include <cstddef>
#include <optional>
#include <vector>

namespace tengen::vision::gui {

//! Shows an image scaled to fit, with markers and draggable corners on top. Reports clicks in image coordinates.
class ImageView final : public QWidget {
	Q_OBJECT

public:
	explicit ImageView(QWidget* parent = nullptr);

	void setImage(const QImage& image);
	void addMarker(QPointF marker); //!< In image coordinates.
	void clearMarkers();
	void setCorners(const std::vector<QPointF>& corners);                   //!< In image coordinates. The first one is drawn filled.
	void setIntersections(std::vector<QPointF> intersections, Board board); //!< In image coordinates, column by column.

signals:
	void clicked(QPointF imagePoint);                        //!< Only for left clicks on the image, not on a corner.
	void cornerMoved(std::size_t index, QPointF imagePoint); //!< Dragged there, never off the image. Shown once set.
	void cornerDoubleClicked(std::size_t index);

protected:
	void paintEvent(QPaintEvent* event) override;
	void mousePressEvent(QMouseEvent* event) override;
	void mouseMoveEvent(QMouseEvent* event) override;
	void mouseReleaseEvent(QMouseEvent* event) override;
	void mouseDoubleClickEvent(QMouseEvent* event) override;

private:
	//! A corner held with the mouse. Positions in widget coordinates.
	struct Drag {
		std::size_t index{0};
		QPointF corner{};   //!< When it was pressed.
		QPointF pressed{};  //!< The mouse then.
		bool moving{false}; //!< False until the mouse really moved, so a click leaves the corner where it is.
	};

	std::optional<std::size_t> cornerAt(QPointF position) const; //!< The closest one within reach of the mouse.
	QRectF imageRect() const;                                    //!< Where the image is drawn: scaled to fit, centred.

private:
	QImage m_image{};
	std::vector<QPointF> m_markers{};
	std::vector<QPointF> m_corners{};
	std::optional<Drag> m_drag{};
	std::vector<QPointF> m_intersections{};
	Board m_board{0u};
};

} // namespace tengen::vision::gui
