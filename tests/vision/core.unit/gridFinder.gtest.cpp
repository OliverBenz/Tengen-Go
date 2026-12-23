#include "vision/core/boardFinder.hpp"
#include "vision/core/gridFinder.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

namespace tengen::vision::core {
namespace gtest {

// A stray line makes up for a missed outer one, so the line counts match a 13x13 board. The grid is still evenly spaced.
TEST(GridFinderUnit, StrayLineInsteadOfMissedOne_EvenGrid) {
	static constexpr int FIRST   = 40;  //!< Pixels of the warped board to its first grid line.
	static constexpr int LAST    = 959; //!< Pixels to its last grid line.
	static constexpr double STEP = (LAST - FIRST) / 12.0;

	cv::Mat warped(1000, 1000, CV_8UC3, cv::Scalar(120, 170, 210));
	const auto line = [&](const cv::Point from, const cv::Point to) { cv::line(warped, from, to, cv::Scalar(30, 30, 30), 3); };
	for (int k = 0; k < 13; ++k) {
		const int position = FIRST + static_cast<int>(std::lround(k * STEP));
		line({FIRST, position}, {LAST, position});
		if (k != 12) {
			line({position, FIRST}, {position, LAST}); // The last vertical line is missed.
		}
	}
	const int stray = FIRST + static_cast<int>(std::lround(5.5 * STEP));
	line({stray, FIRST}, {stray, LAST});

	const BoardGeometry geometry = analyseGeometry(WarpResult{warped, cv::Mat::eye(3, 3, CV_64F), {}});
	ASSERT_EQ(geometry.boardSize, 13u);
	ASSERT_EQ(geometry.intersections.size(), 169u);
	for (std::size_t column = 1; column < 13u; ++column) {
		const double gap = geometry.intersections[column * 13u].x - geometry.intersections[(column - 1u) * 13u].x;
		EXPECT_NEAR(gap, geometry.spacing, 0.1 * geometry.spacing) << "column " << column;
	}
}

} // namespace gtest
} // namespace tengen::vision::core
