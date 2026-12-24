#pragma once

#include "vision/core/debugVisualizer.hpp"

#include <array>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

// The board is found by its grid, the most regular structure in the image: two families of equally spaced lines.
// 1) findCrossings: the points where lines of both families cross, most of them grid intersections.
// 2) growLattice: a perspective lattice grown over the crossings from a single grid cell, one row or column at a time.
// 3) fitBoardGrid: the 9x9, 13x13 or 19x19 window of the lattice whose lines are drawn and whose margins no line crosses.
namespace tengen::vision::core::internal {

//! Points where lines of the two dominant directions in an image cross.
struct Crossings {
	std::vector<cv::Point2f> points;       //!< Sorted by y.
	std::array<cv::Point2f, 2> directions; //!< Unit direction of each line family.
};

//! Lines in perspective: lattice coordinates (i, j) map to image points through H. Line i runs along j and vice versa.
struct Lattice {
	cv::Matx33d H;
	cv::Range i; //!< Lattice coordinates of the lines along j, end exclusive.
	cv::Range j; //!< Lattice coordinates of the lines along i, end exclusive.
};

//! The grid of a Go board in an image.
struct BoardGrid {
	Lattice lattice;     //!< Spans exactly the board's lines: the same count, 9, 13 or 19, in both ranges.
	double confidence{}; //!< From 0 to 1: how well its lines are drawn, its intersections crossings and its margins clear.
};

//! Crossings of the thin dark lines in \p gray.
Crossings findCrossings(const cv::Mat& gray, DebugVisualizer* debugger);

//! The lattice that explains the most crossings. Nullopt if no grid cell is found.
//! \note See [Geiger 2012] §III-C for seeds that explain the most corners and block each other.
std::optional<Lattice> growLattice(const Crossings& crossings);

//! The board grid within or around \p lattice. Its lines may lie a little beyond the grown lattice when the outer lines
//! show few crossings, and the lattice may have grown onto the board edge or clutter just outside the grid.
//! \note See [Hirsimäki 2005] §3.3 for the margin cue and [Corsolini 2015] for the search over 19, 13 and 9 lines.
BoardGrid fitBoardGrid(const Lattice& lattice, const Crossings& crossings, const cv::Mat& gray);

//! Index of the point closest to \p point, if any lies within \p radius of it.
//! \pre \p points are sorted by y, so only those in the band within \p radius of \p point need a look.
std::optional<std::size_t> nearestCrossing(const std::vector<cv::Point2f>& points, cv::Point2f point, double radius);

//! Image point of lattice coordinates (i, j).
cv::Point2f latticePoint(const cv::Matx33d& H, double i, double j);

} // namespace tengen::vision::core::internal
