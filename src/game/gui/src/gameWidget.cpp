#include "gui/gameWidget.hpp"

#include "playerCard.hpp"

#include <QHBoxLayout>
#include <QVBoxLayout>

#include <algorithm>
#include <utility>

namespace tengen::gui {

GameWidget::GameWidget(const Style& initialStyle, QWidget* parent)
    : QWidget(parent) {
	setWindowTitle("Go Game");
	buildLayout(initialStyle);

	connect(m_passButton, &QPushButton::clicked, this, &GameWidget::passEvent);
	connect(m_resignButton, &QPushButton::clicked, this, &GameWidget::resignEvent);
}

GameWidget::~GameWidget() = default;

BoardWidget& GameWidget::boardWidget() {
	return *m_boardWidget;
}

void GameWidget::setPlayers(const QString& playerName, const QString& opponentName, const Player playerColour) {
	m_ownCard->setPlayer(playerColour, playerName);
	m_opponentCard->setPlayer(opponent(playerColour), opponentName);
}

void GameWidget::setCurrentPlayer(const std::optional<Player> player) {
	m_opponentCard->setActive(player == m_opponentCard->colour());
	m_ownCard->setActive(player == m_ownCard->colour());
}

void GameWidget::setGameStateText(const QString& text) {
	m_statusLabel->setText(text);
}

void GameWidget::applyStyle(const Style& style) {
	m_opponentCard->applyStyle(style);
	m_ownCard->applyStyle(style);
	m_boardWidget->applyStyle(style);
}

void GameWidget::resizeEvent(QResizeEvent* event) {
	QWidget::resizeEvent(event); // The layout already placed everything for the new size.

	// The board is square. Any width beyond the height left for it would only open gaps above and below it,
	// pushing the header and buttons away. A maximum, unlike a fixed size, still lets the window shrink.
	const int boardHeight = height() - m_header->height() - m_footer->height();
	setMaximumWidth(std::max(boardHeight, minimumSizeHint().width()));
}

void GameWidget::buildLayout(const Style& initialStyle) {
	static constexpr qreal STATUS_TEXT_SIZE_FACTOR = 1.2; //!< Scale up the status text to make more visible.

	auto* layout = new QVBoxLayout(this);
	layout->setContentsMargins(0, 0, 0, 0);
	layout->setSpacing(0);

	m_header           = new QWidget(this);
	auto* headerLayout = new QHBoxLayout(m_header);
	headerLayout->setContentsMargins(BoardWidget::BOARD_MARGIN, 4, BoardWidget::BOARD_MARGIN, 6); // Room for the cards' shadows.

	m_opponentCard = new PlayerCard(initialStyle, false, m_header);
	m_ownCard      = new PlayerCard(initialStyle, true, m_header);

	m_statusLabel = new QLabel("", m_header);
	m_statusLabel->setAlignment(Qt::AlignCenter);
	QFont statusFont = m_statusLabel->font();
	statusFont.setPointSizeF(statusFont.pointSizeF() * STATUS_TEXT_SIZE_FACTOR);
	m_statusLabel->setFont(statusFont);

	headerLayout->addWidget(m_opponentCard);
	headerLayout->addWidget(m_statusLabel, 1);
	headerLayout->addWidget(m_ownCard);
	layout->addWidget(m_header);

	m_boardWidget = new BoardWidget(initialStyle, this);
	m_boardWidget->setMinimumSize(640, 640);
	layout->addWidget(m_boardWidget, 1);

	m_footer           = new QWidget(this);
	auto* footerLayout = new QHBoxLayout(m_footer);
	footerLayout->setContentsMargins(BoardWidget::BOARD_MARGIN, 0, BoardWidget::BOARD_MARGIN, 0);

	m_passButton   = new QPushButton("Pass", m_footer);
	m_resignButton = new QPushButton("Resign", m_footer);
	footerLayout->addWidget(m_passButton);
	footerLayout->addWidget(m_resignButton);
	footerLayout->addStretch();
	layout->addWidget(m_footer);

	setPlayers("White", "Black", Player::White);
}

} // namespace tengen::gui
