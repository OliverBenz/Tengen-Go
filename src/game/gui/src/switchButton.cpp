#include "switchButton.hpp"

#include <QPainter>

namespace tengen::gui {

static constexpr int SLIDE_MS     = 120;
static constexpr qreal KNOB_INSET = 3.0; //!< Gap between the knob and the edge.

static QColor mix(const QColor& from, const QColor& to, const qreal amount) {
	const auto channel = [amount](const int a, const int b) { return qRound(a + (b - a) * amount); };
	return QColor(channel(from.red(), to.red()), channel(from.green(), to.green()), channel(from.blue(), to.blue()));
}

SwitchButton::SwitchButton(QWidget* parent)
    : QAbstractButton(parent) {
	setCheckable(true);
	setCursor(Qt::PointingHandCursor);
	setFocusPolicy(Qt::StrongFocus);
	setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);

	m_knob.setDuration(SLIDE_MS);
	m_knob.setStartValue(0.0);
	m_knob.setEndValue(1.0);
	connect(&m_knob, &QVariantAnimation::valueChanged, this, qOverload<>(&QWidget::update));
}

void SwitchButton::setOn(const bool on) {
	if (on == isChecked()) {
		return;
	}
	setChecked(on);
	m_knob.setDirection(on ? QAbstractAnimation::Forward : QAbstractAnimation::Backward);
	m_knob.start();
}

QSize SwitchButton::sizeHint() const {
	return {40, 22};
}

void SwitchButton::nextCheckState() {
}

void SwitchButton::paintEvent(QPaintEvent*) {
	const qreal position = m_knob.currentValue().toReal();
	const QRectF track   = QRectF(rect()).adjusted(1, 1, -1, -1);
	const qreal knobSize = track.height() - 2 * KNOB_INSET;
	const qreal travel   = track.width() - 2 * KNOB_INSET - knobSize;
	const QRectF knob(track.left() + KNOB_INSET + position * travel, track.top() + KNOB_INSET, knobSize, knobSize);

	QPainter painter(this);
	painter.setRenderHint(QPainter::Antialiasing);
	painter.setPen(hasFocus() ? QPen(palette().text(), 1.0) : QPen(Qt::NoPen));
	painter.setBrush(mix(palette().color(QPalette::Mid), palette().color(QPalette::Highlight), position));
	painter.drawRoundedRect(track, track.height() / 2, track.height() / 2);

	painter.setPen(Qt::NoPen);
	painter.setBrush(Qt::white);
	painter.drawEllipse(knob);
}

} // namespace tengen::gui
