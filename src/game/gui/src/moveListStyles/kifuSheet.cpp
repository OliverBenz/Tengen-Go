#include "kifuSheet.hpp"

#include "model/coordinate.hpp"
#include "model/gameMove.hpp"

#include <QAbstractItemView>
#include <QFontMetricsF>
#include <QPainter>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <variant>

namespace tengen::gui {

namespace {

//! Fonts and sizes of a cell, all from the panel font.
struct Metrics {
	QFont headerFont;
	QFont numberFont;
	QFont vertexFont;
	qreal stone;  //!< Diameter: a bold three-digit number fits the square inside the stone.
	qreal label;  //!< Line height of the vertex.
	qreal pad;    //!< Space around a stone and its vertex: half a text line.
	qreal header; //!< Height of a header row.
};

Metrics metrics(const QFont& font) {
	// Chosen by eye, not derived.
	static constexpr qreal HEADER_FONT_SCALE = 0.85; //!< Headers a step smaller than the moves, so they read as labels.
	static constexpr qreal VERTEX_FONT_SCALE = 0.9;  //!< Vertices a touch smaller, so the numbered stones lead.

	Metrics sizes{font, font, font, 0.0, 0.0, 0.0, 0.0};
	sizes.headerFont.setPointSizeF(font.pointSizeF() * HEADER_FONT_SCALE);
	sizes.headerFont.setWeight(QFont::DemiBold);
	sizes.numberFont.setBold(true);
	sizes.vertexFont.setPointSizeF(font.pointSizeF() * VERTEX_FONT_SCALE);

	sizes.stone  = std::ceil(QFontMetricsF{sizes.numberFont}.horizontalAdvance("888") * std::numbers::sqrt2);
	sizes.label  = QFontMetricsF{sizes.vertexFont}.height();
	sizes.pad    = QFontMetricsF{font}.height() / 2;
	sizes.header = QFontMetricsF{sizes.headerFont}.height() + sizes.pad;
	return sizes;
}

} // namespace

KifuSheet::KifuSheet(QObject* parent)
    : QStyledItemDelegate(parent) {
}

void KifuSheet::setBoardSize(const unsigned size) {
	m_boardSize = size;
}

void KifuSheet::setStoneTexture(const StoneTexture texture) {
	if (texture == m_texture) {
		return;
	}
	m_texture      = texture;
	m_textureBlack = loadStoneTexture(texture, Player::Black);
	m_textureWhite = loadStoneTexture(texture, Player::White);
	m_scaledBlack  = {}; // Rescale even at the same size.
}

QSize KifuSheet::moveSize(const QFont& font) const {
	const auto sizes   = metrics(font);
	QFont newestVertex = sizes.vertexFont; // The newest vertex is bold, so measure that.
	newestVertex.setBold(true);
	const qreal labelWidth = QFontMetricsF{newestVertex}.horizontalAdvance("Q19");
	return {static_cast<int>(std::ceil(std::max(sizes.stone, labelWidth) + sizes.pad)), static_cast<int>(std::ceil(sizes.stone + sizes.label + sizes.pad))};
}

QSize KifuSheet::sizeHint(const QStyleOptionViewItem& option, const QModelIndex& index) const {
	const int width = qobject_cast<const QAbstractItemView*>(option.widget)->viewport()->width();

	// A header takes the full width, so it sits on a line of its own.
	if (!index.data(MOVE_ROLE).isValid()) {
		return {width, static_cast<int>(std::ceil(metrics(option.font).header))};
	}

	// Five or ten moves per line, so each group fills whole lines.
	// The list wraps an item that reaches the last pixel, so one stays free.
	const int usable  = width - 1;
	const QSize cell  = moveSize(option.font);
	const auto group  = static_cast<int>(PER_GROUP);
	const int perLine = usable >= group * cell.width() ? group : group / 2;
	return {std::max(cell.width(), usable / perLine), cell.height()};
}

void KifuSheet::paint(QPainter* painter, const QStyleOptionViewItem& option, const QModelIndex& index) const {
	static constexpr int HALO_ALPHA       = 60;  //!< Soft, like the board's shadow. Chosen by eye.
	static constexpr qreal PASS_PEN_WIDTH = 1.2; //!< Dashes of the pass circle [px]. Chosen by eye.

	const auto sizes   = metrics(option.font);
	const QColor muted = option.palette.color(QPalette::PlaceholderText);
	const QRectF cell{option.rect};

	painter->save();
	painter->setRenderHints(QPainter::Antialiasing | QPainter::TextAntialiasing);

	const QVariant data = index.data(MOVE_ROLE);
	if (!data.isValid()) {
		// Header: "11 – 20" and a hairline to the right.
		const QString header = index.data(Qt::DisplayRole).toString();
		const QRectF area    = cell.adjusted(sizes.pad, 0, -sizes.pad, 0);
		painter->setFont(sizes.headerFont);
		painter->setPen(muted);
		const QRectF headerText = painter->boundingRect(area, Qt::AlignLeft | Qt::AlignVCenter, header);
		painter->drawText(area, Qt::AlignLeft | Qt::AlignVCenter, header);
		painter->setPen(QPen{option.palette.color(QPalette::Mid), 1.0});
		painter->drawLine(QPointF{headerText.right() + sizes.pad, area.center().y()}, QPointF{area.right(), area.center().y()});
		painter->restore();
		return;
	}

	const auto move      = data.value<GameMove>();
	const auto* place    = std::get_if<Place>(&move.action);
	const bool isNewest  = index.row() == index.model()->rowCount() - 1;
	const QPointF centre = {cell.center().x(), cell.top() + sizes.pad / 2 + sizes.stone / 2};
	const QRectF stoneRect{centre.x() - sizes.stone / 2, centre.y() - sizes.stone / 2, sizes.stone, sizes.stone};

	// Halo behind the newest move, filling the padding around the stone.
	if (isNewest) {
		QColor halo = option.palette.color(QPalette::Highlight);
		halo.setAlpha(HALO_ALPHA);
		painter->setPen(Qt::NoPen);
		painter->setBrush(halo);
		painter->drawEllipse(centre, (sizes.stone + sizes.pad) / 2, (sizes.stone + sizes.pad) / 2);
	}

	if (place) {
		const qreal ratio = painter->device()->devicePixelRatioF();
		painter->drawImage(stoneRect.topLeft(), scaledStone(move.player, qRound(sizes.stone * ratio), ratio));
		// The other stone's colour, as on the board's last-move ring.
		painter->setPen(move.player == Player::Black ? QColor{240, 240, 240} : QColor{20, 20, 20});
	} else {
		// A pass leaves an empty dashed circle, inset by half the pen so it stays inside the stone area.
		const qreal inset = PASS_PEN_WIDTH / 2;
		painter->setPen(QPen{muted, PASS_PEN_WIDTH, Qt::DashLine});
		painter->setBrush(Qt::NoBrush);
		painter->drawEllipse(stoneRect.adjusted(inset, inset, -inset, -inset));
		painter->setPen(muted);
	}
	painter->setFont(sizes.numberFont);
	painter->drawText(stoneRect, Qt::AlignCenter, QString::number(move.moveId));

	QFont vertexFont = sizes.vertexFont;
	vertexFont.setBold(isNewest);
	vertexFont.setItalic(!place);
	painter->setFont(vertexFont);
	painter->setPen(place ? option.palette.color(QPalette::Text) : muted);
	// Named like the board's coordinate labels: column letter, rows counted from the bottom.
	const QString vertex = place ? QString("%1%2").arg(QChar::fromLatin1(COLUMN_LETTERS[place->coord.x])).arg(m_boardSize - place->coord.y) : tr("pass");
	painter->drawText(QRectF{cell.left(), stoneRect.bottom(), cell.width(), sizes.label}, Qt::AlignCenter, vertex);

	painter->restore();
}

const QImage& KifuSheet::scaledStone(const Player player, const int pixels, const qreal ratio) const {
	if (m_scaledBlack.width() != pixels) {
		m_scaledBlack = m_textureBlack.scaled(pixels, pixels, Qt::KeepAspectRatio, Qt::SmoothTransformation);
		m_scaledWhite = m_textureWhite.scaled(pixels, pixels, Qt::KeepAspectRatio, Qt::SmoothTransformation);
		m_scaledBlack.setDevicePixelRatio(ratio);
		m_scaledWhite.setDevicePixelRatio(ratio);
	}
	return player == Player::Black ? m_scaledBlack : m_scaledWhite;
}

} // namespace tengen::gui
