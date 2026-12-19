#pragma once

#include <QAbstractButton>
#include <QVariantAnimation>

namespace tengen::gui {

//! An on/off switch. A click only asks for the change, setOn() makes it: it never shows a state that isn't real.
class SwitchButton : public QAbstractButton {
	Q_OBJECT

public:
	explicit SwitchButton(QWidget* parent = nullptr);

	void setOn(bool on);

	QSize sizeHint() const override;

protected:
	void nextCheckState() override; //!< Does nothing, see setOn().
	void paintEvent(QPaintEvent* event) override;

private:
	QVariantAnimation m_knob; //!< Slides from 0 (off) to 1 (on).
};

} // namespace tengen::gui
