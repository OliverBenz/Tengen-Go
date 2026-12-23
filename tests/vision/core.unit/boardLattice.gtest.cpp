#include "boardLattice.hpp"

#include <algorithm>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

namespace tengen::vision::core::internal {
namespace gtest {

// A full-size lattice grown onto a line beside the board, one short of its faint last row, still finds the board.
TEST(BoardLattice, FullSizeLatticeShiftedOffBoard_FindsBoard) {
	static constexpr int FIRST   = 100; //!< Pixels to the first grid line.
	static constexpr int SPACING = 40;  //!< Pixels between grid lines.
	static constexpr int LAST    = FIRST + 18 * SPACING;

	cv::Mat gray(1000, 1000, CV_8UC1, cv::Scalar(190));
	Crossings crossings{.points = {}, .directions = {cv::Point2f(0.f, 1.f), cv::Point2f(1.f, 0.f)}};
	for (int k = 0; k < 19; ++k) {
		const int position = FIRST + k * SPACING;
		cv::line(gray, {position, FIRST}, {position, LAST}, cv::Scalar(60), 2);
		cv::line(gray, {FIRST, position}, {LAST, position}, cv::Scalar(k == 18 ? 150 : 60), 2); // The last row is faint.
		for (int x = FIRST; x <= LAST && k < 18; x += SPACING) {
			crossings.points.emplace_back(x, position);
		}
	}

	const Lattice lattice{.H = cv::Matx33d(SPACING, 0, FIRST, 0, SPACING, FIRST, 0, 0, 1), .i = {0, 19}, .j = {-1, 18}};
	const BoardGrid board = fitBoardGrid(lattice, crossings, gray);
	EXPECT_EQ(board.lattice.i, cv::Range(0, 19));
	EXPECT_EQ(board.lattice.j, cv::Range(0, 19));
	EXPECT_GE(board.confidence, 0.5);
}

} // namespace gtest
} // namespace tengen::vision::core::internal
