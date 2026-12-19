#pragma once

#include <QAbstractButton>
#include <QVariantAnimation>

namespace tengen::gui {

//! An on/off toggle switch.
class SwitchButton : public QAbstractButton {
	Q_OBJECT

public:
	explicit SwitchButton(QWidget* parent = nullptr);

	void setOn(bool on); //!< Set the toggle switch to on/off (true/false).

	QSize sizeHint() const override;

protected:
	void nextCheckState() override; //!< Does nothing, see setOn().
	void paintEvent(QPaintEvent* event) override;

private:
	QVariantAnimation m_knob; //!< Slides from 0 (off) to 1 (on).
};

} // namespace tengen::gui
