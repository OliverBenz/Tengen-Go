#include "boardLattice.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <ranges>
#include <set>
#include <utility>

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

namespace tengen::vision::core::internal {
namespace {

constexpr double MATCH_RADIUS            = 0.3; //!< How far a crossing may lie off its lattice point, in local spacings.
constexpr std::array<int, 3> BOARD_SIZES = {9, 13, 19};
constexpr int LARGEST_BOARD              = 19;

using LatticeCoord = std::pair<int, int>;
using Matches      = std::map<LatticeCoord, std::size_t>; //!< Lattice point to the index of the crossing on it.

double median(std::vector<double> values) {
	assert(!values.empty());

	const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2u);
	std::ranges::nth_element(values, middle);
	return values.size() % 2u == 1u ? *middle : 0.5 * (*middle + *std::max_element(values.begin(), middle));
}

//! Lattice coordinates of the point \p along the line \p index of \p axis (0: a line along j at i = index, 1: vice versa).
cv::Point2d coordOnLine(const std::size_t axis, const double index, const double along) {
	return axis == 0u ? cv::Point2d(index, along) : cv::Point2d(along, index);
}

//! Distance between neighbouring lattice points around (i, j), in pixels.
double spacingAt(const cv::Matx33d& H, const cv::Point2d ij) {
	const cv::Point2f point = latticePoint(H, ij.x, ij.y);
	return 0.5 * (cv::norm(latticePoint(H, ij.x + 1.0, ij.y) - point) + cv::norm(latticePoint(H, ij.x, ij.y + 1.0) - point));
}

//! The crossing on lattice point \p ij, if one lies close enough. None behind the camera, where w turns non-positive
//! (findHomography scales w to 1 at the seed crossing, lattice point (0, 0)).
std::optional<std::size_t> crossingAt(const cv::Matx33d& H, const std::vector<cv::Point2f>& points, const cv::Point2d ij) {
	const bool inFront = H(2, 0) * ij.x + H(2, 1) * ij.y + H(2, 2) > 0.0;
	return inFront ? nearestCrossing(points, latticePoint(H, ij.x, ij.y), MATCH_RADIUS * spacingAt(H, ij)) : std::nullopt;
}

//! Homography through the matched crossings, least squares. Nullopt if they do not determine one.
std::optional<cv::Matx33d> fitted(const Matches& matches, const std::vector<cv::Point2f>& points) {
	std::vector<cv::Point2f> lattice;
	std::vector<cv::Point2f> image;
	for (const auto& [coord, crossing]: matches) {
		lattice.emplace_back(static_cast<float>(coord.first), static_cast<float>(coord.second));
		image.push_back(points[crossing]);
	}
	const cv::Mat H = lattice.size() >= 4u ? cv::findHomography(lattice, image) : cv::Mat();
	return H.empty() ? std::nullopt : std::optional(cv::Matx33d(H));
}

//! Every lattice point of \p lattice that lands on a crossing.
Matches matchedCrossings(const Lattice& lattice, const std::vector<cv::Point2f>& points) {
	Matches matches;
	for (int i = lattice.i.start; i < lattice.i.end; ++i) {
		for (int j = lattice.j.start; j < lattice.j.end; ++j) {
			if (const auto crossing = crossingAt(lattice.H, points, {static_cast<double>(i), static_cast<double>(j)})) {
				matches[{i, j}] = *crossing;
			}
		}
	}
	return matches;
}

//! A lattice grown from one grid cell, given as 4 crossings at lattice points (0, 0), (1, 0), (1, 1) and (0, 1).
//! A row or column is added on any side as long as enough of its points land on crossings, refitting H after each.
//! \note See [Hirsimäki 2005] §3.3 and [Geiger 2012] §III-C.
std::optional<std::pair<Lattice, Matches>> grownFrom(const std::array<std::size_t, 4>& cell, const std::vector<cv::Point2f>& points) {
	static constexpr double MIN_SUPPORT = 0.2; //!< Share of a new line's points that must land on crossings.
	static constexpr int MAX_LINES      = LARGEST_BOARD + 2;

	Matches matches{{{0, 0}, cell[0]}, {{1, 0}, cell[1]}, {{1, 1}, cell[2]}, {{0, 1}, cell[3]}};
	const auto H = fitted(matches, points);
	if (!H) {
		return std::nullopt;
	}
	Lattice lattice{.H = *H, .i = {0, 2}, .j = {0, 2}};

	for (bool grew = true; grew;) {
		grew = false;
		for (const std::size_t axis: {0u, 1u}) {
			cv::Range& lines        = axis == 0u ? lattice.i : lattice.j;
			const cv::Range& across = axis == 0u ? lattice.j : lattice.i;
			for (const bool after: {true, false}) {
				if (lines.size() >= MAX_LINES) {
					break;
				}
				const int line = after ? lines.end : lines.start - 1;
				Matches found;
				for (int along = across.start; along < across.end; ++along) {
					const cv::Point2d ij = coordOnLine(axis, line, along);
					if (const auto crossing = crossingAt(lattice.H, points, ij)) {
						found[{static_cast<int>(ij.x), static_cast<int>(ij.y)}] = *crossing;
					}
				}
				const bool supported = static_cast<double>(found.size()) >= std::max(2.0, MIN_SUPPORT * across.size());
				if (!supported) {
					continue;
				}
				matches.merge(found);
				lines     = after ? cv::Range(lines.start, line + 1) : cv::Range(line, lines.end);
				lattice.H = fitted(matches, points).value_or(lattice.H);
				grew      = true;
			}
		}
	}

	// Refit on every point of the final lattice: points skipped while growing may land on crossings now.
	matches   = matchedCrossings(lattice, points);
	lattice.H = fitted(matches, points).value_or(lattice.H);
	return std::pair{lattice, matchedCrossings(lattice, points)};
}

//! Grid cells to grow from: a crossing, its nearest neighbour along each line family and the crossing completing the cell.
std::vector<std::array<std::size_t, 4>> seedCells(const Crossings& crossings) {
	static constexpr double MAX_ANGLE   = 15.0 * std::numbers::pi / 180.0; //!< Of a neighbour off its line family's direction.
	static constexpr double MAX_RATIO   = 1.6;                             //!< Of the longer cell side to the shorter one.
	static constexpr double MIN_SIDE    = 3.0;                             //!< Pixels. Closer crossings are one crossing seen twice.
	static constexpr double CORNER_SLOP = 0.25;                            //!< How far the fourth corner may lie off, in cell sides.

	const std::vector<cv::Point2f>& points = crossings.points;
	std::vector<std::array<std::size_t, 4>> cells;
	for (std::size_t k = 0; k < points.size(); ++k) {
		std::optional<std::size_t> firstNeighbour; // Along the first line family.
		std::optional<std::size_t> secondNeighbour;
		std::array<double, 2> distance{std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
		for (std::size_t m = 0; m < points.size(); ++m) {
			const cv::Point2f offset = points[m] - points[k];
			const double length      = cv::norm(offset);
			for (std::size_t family = 0; family < 2u; ++family) {
				const bool alongFamily = length >= MIN_SIDE && static_cast<double>(offset.dot(crossings.directions[family])) > std::cos(MAX_ANGLE) * length;
				if (alongFamily && length < distance[family]) {
					(family == 0u ? firstNeighbour : secondNeighbour) = m;
					distance[family]                                  = length;
				}
			}
		}
		const bool distinctNeighbours = firstNeighbour && secondNeighbour && firstNeighbour != secondNeighbour;
		if (!distinctNeighbours || std::max(distance[0], distance[1]) > MAX_RATIO * std::min(distance[0], distance[1])) {
			continue;
		}

		const cv::Point2f fourth = points[*firstNeighbour] + points[*secondNeighbour] - points[k];
		if (const auto corner = nearestCrossing(points, fourth, CORNER_SLOP * std::min(distance[0], distance[1]))) {
			cells.push_back({k, *firstNeighbour, *corner, *secondNeighbour});
		}
	}
	return cells;
}

//! How much darker the lattice line of \p axis through \p ij is than the board on both sides of it, in grey levels.
//! 0 for a step edge such as the board outline, whose sides differ more than the line is dark.
double lineDarkness(const cv::Mat& gray, const cv::Matx33d& H, const std::size_t axis, const cv::Point2d ij) {
	static constexpr double SIDE = 0.3; //!< Where the sides are sampled, in spacings off the line.
	static constexpr int SLOP    = 2;   //!< Pixels the line may lie off its lattice position.
	static constexpr double STEP = 2.0; //!< Sides differing by this many times the darkness make a step edge.
	const auto value             = [&gray](const cv::Point2f p) {
		return static_cast<double>(gray.at<uchar>(std::clamp(cvRound(p.y), 0, gray.rows - 1), std::clamp(cvRound(p.x), 0, gray.cols - 1)));
	};

	const cv::Point2f point  = latticePoint(H, ij.x, ij.y);
	const cv::Point2d sideIJ = axis == 0u ? cv::Point2d(ij.x + SIDE, ij.y) : cv::Point2d(ij.x, ij.y + SIDE);
	const cv::Point2f side   = latticePoint(H, sideIJ.x, sideIJ.y) - point;
	const cv::Point2f unit   = side / static_cast<float>(cv::norm(side));

	double centre = 255.0;
	for (int offset = -SLOP; offset <= SLOP; ++offset) {
		centre = std::min(centre, value(point + static_cast<float>(offset) * unit));
	}
	const double before   = value(point - side);
	const double after    = value(point + side);
	const double darkness = std::min(before, after) - centre;
	return std::abs(before - after) > STEP * darkness ? 0.0 : darkness;
}

//! Line darkness sampled between the lattice points of line \p index of \p axis, across \p span of the other axis.
//! Empty if most of the line lies outside the image.
std::vector<double> darknessAlong(const cv::Mat& gray, const cv::Matx33d& H, const std::size_t axis, const int index, const cv::Range span) {
	static constexpr std::array<double, 3> BETWEEN = {0.25, 0.5, 0.75}; //!< Off the intersections, where stones sit.
	const cv::Rect image({}, gray.size());

	std::vector<double> samples;
	int outside = 0;
	for (int along = span.start; along + 1 < span.end; ++along) {
		for (const double t: BETWEEN) {
			const cv::Point2d ij = coordOnLine(axis, index, along + t);
			if (image.contains(latticePoint(H, ij.x, ij.y))) {
				samples.push_back(lineDarkness(gray, H, axis, ij));
			} else {
				++outside;
			}
		}
	}
	return std::cmp_less(outside, samples.size()) ? samples : std::vector<double>{};
}

//! True if \p lattice is a plausible board: wholly in the image, convex, not tiny and not seen edge-on.
bool isPlausibleBoard(const Lattice& lattice, const cv::Size imageSize) {
	static constexpr double MIN_AREA_SHARE = 0.01; //!< Of the image.
	static constexpr double MIN_SPACING    = 4.0;  //!< Pixels between lines.
	static constexpr double MIN_SINE       = 0.4;  //!< Of the angle between the two line families.

	const double firstI = lattice.i.start;
	const double lastI  = lattice.i.end - 1;
	const double firstJ = lattice.j.start;
	const double lastJ  = lattice.j.end - 1;

	const std::vector<cv::Point2f> outline{latticePoint(lattice.H, firstI, firstJ), latticePoint(lattice.H, lastI, firstJ), latticePoint(lattice.H, lastI, lastJ),
	                                       latticePoint(lattice.H, firstI, lastJ)};
	const cv::Rect2f image({}, cv::Size2f(imageSize));
	const bool inImage = std::ranges::all_of(outline, [&](const cv::Point2f corner) { return image.contains(corner); });
	if (!inImage || !cv::isContourConvex(outline) || cv::contourArea(outline) < MIN_AREA_SHARE * imageSize.area()) {
		return false;
	}

	for (const double i: {firstI, lastI}) {
		for (const double j: {firstJ, lastJ}) {
			const cv::Point2f corner = latticePoint(lattice.H, i, j);
			const cv::Point2f alongI = latticePoint(lattice.H, i + 1.0, j) - corner;
			const cv::Point2f alongJ = latticePoint(lattice.H, i, j + 1.0) - corner;
			const double sine        = std::abs(alongI.cross(alongJ)) / (cv::norm(alongI) * cv::norm(alongJ));
			if (cv::norm(alongI) < MIN_SPACING || cv::norm(alongJ) < MIN_SPACING || sine < MIN_SINE) {
				return false;
			}
		}
	}
	return true;
}

} // namespace

std::optional<std::size_t> nearestCrossing(const std::vector<cv::Point2f>& points, const cv::Point2f point, const double radius) {
	std::optional<std::size_t> nearest;
	double nearestDistance = radius;
	const auto band        = std::ranges::lower_bound(points, point.y - static_cast<float>(radius), {}, &cv::Point2f::y);
	for (auto candidate = band; candidate != points.end() && candidate->y < point.y + static_cast<float>(radius); ++candidate) {
		const double distance = cv::norm(*candidate - point);
		if (distance < nearestDistance) {
			nearest         = static_cast<std::size_t>(candidate - points.begin());
			nearestDistance = distance;
		}
	}
	return nearest;
}

cv::Point2f latticePoint(const cv::Matx33d& H, const double i, const double j) {
	const cv::Vec3d point = H * cv::Vec3d(i, j, 1.0);
	return {static_cast<float>(point[0] / point[2]), static_cast<float>(point[1] / point[2])};
}

Crossings findCrossings(const cv::Mat& gray, DebugVisualizer* debugger) {
	static constexpr int LINE_WIDTH       = 7;     //!< Pixels. Black-hat kernel: dark structures narrower than this are lines.
	static constexpr double STRETCH_SHARE = 0.995; //!< Share of the black-hat pixels below full brightness after stretching.
	static constexpr int ANGLE_BINS       = 180;
	static constexpr int ANGLE_SMOOTHING  = 3;    //!< Bins on either side.
	static constexpr int MIN_FAMILY_GAP   = 25;   //!< Degrees between the two line families.
	static constexpr double FAMILY_SPREAD = 20.0; //!< Degrees a segment may lie off its family, for the perspective.
	static constexpr float EXTENSION      = 4.f;  //!< Pixels a segment is extended at both ends, since LSD breaks lines where they cross.

	// 1. Thin dark lines, whatever the light. The black-hat keeps what is darker than its surroundings and narrower than its
	//    kernel: the grid lines, but not the stones, the board outline or a lamp's glare. Stretched to full contrast.
	cv::Mat darkLines;
	cv::morphologyEx(gray, darkLines, cv::MORPH_BLACKHAT, cv::getStructuringElement(cv::MORPH_RECT, {LINE_WIDTH, LINE_WIDTH}));
	{
		cv::Mat histogram;
		const int channels[]  = {0};
		const int bins[]      = {256};
		const float range[]   = {0.f, 256.f};
		const float* ranges[] = {range};
		cv::calcHist(&darkLines, 1, channels, cv::Mat(), histogram, 1, bins, ranges);
		double count   = 0.0;
		int brightness = 255;
		for (int bin = 0; bin < 256; ++bin) {
			count += static_cast<double>(histogram.at<float>(bin));
			if (count >= STRETCH_SHARE * static_cast<double>(darkLines.total())) {
				brightness = std::max(bin, 1);
				break;
			}
		}
		darkLines.convertTo(darkLines, CV_8U, 255.0 / brightness);
	}
	if (debugger) {
		debugger->add(std::format("Dark Lines ({}px)", gray.cols), darkLines);
	}

	// 2. Line segments and their two dominant directions, from a histogram of the segment angles weighted by length.
	std::vector<cv::Vec4f> segments;
	cv::createLineSegmentDetector(cv::LSD_REFINE_STD)->detect(darkLines, segments);

	const auto angleOf = [](const cv::Vec4f& segment) {
		const double angle = static_cast<double>(std::atan2(segment[3] - segment[1], segment[2] - segment[0])) * 180.0 / std::numbers::pi;
		return angle < 0.0 ? angle + 180.0 : angle; // [0, 180]
	};
	const auto angleBetween = [](const double a, const double b) {
		const double difference = std::abs(a - b);
		return std::min(difference, 180.0 - difference);
	};

	std::array<double, ANGLE_BINS> histogram{};
	for (const auto& segment: segments) {
		const auto bin = static_cast<std::size_t>(angleOf(segment)) % ANGLE_BINS;
		histogram[bin] += static_cast<double>(std::hypot(segment[2] - segment[0], segment[3] - segment[1]));
	}
	std::array<double, ANGLE_BINS> smoothed{};
	for (int bin = 0; bin < ANGLE_BINS; ++bin) {
		for (int offset = -ANGLE_SMOOTHING; offset <= ANGLE_SMOOTHING; ++offset) {
			smoothed[static_cast<std::size_t>(bin)] += histogram[static_cast<std::size_t>((bin + offset + ANGLE_BINS) % ANGLE_BINS)];
		}
	}
	const auto first = static_cast<int>(std::ranges::max_element(smoothed) - smoothed.begin());
	int second       = (first + ANGLE_BINS / 2) % ANGLE_BINS;
	for (int bin = 0; bin < ANGLE_BINS; ++bin) {
		const bool apart = angleBetween(bin, first) >= MIN_FAMILY_GAP;
		if (apart && smoothed[static_cast<std::size_t>(bin)] > smoothed[static_cast<std::size_t>(second)]) {
			second = bin;
		}
	}
	const std::array<double, 2> familyAngles{first + 0.5, second + 0.5};

	// 3. Crossings: where segments of the two families overlap.
	std::array<cv::Mat, 2> families{cv::Mat::zeros(gray.size(), CV_8U), cv::Mat::zeros(gray.size(), CV_8U)};
	for (const auto& segment: segments) {
		const cv::Point2f start(segment[0], segment[1]);
		const cv::Point2f end(segment[2], segment[3]);
		const double length = cv::norm(end - start);
		if (length <= 0.0) {
			continue;
		}

		const double angle         = angleOf(segment);
		const std::size_t family   = angleBetween(angle, familyAngles[0]) <= angleBetween(angle, familyAngles[1]) ? 0u : 1u;
		const cv::Point2f extended = (EXTENSION / static_cast<float>(length)) * (end - start);
		if (angleBetween(angle, familyAngles[family]) <= FAMILY_SPREAD) {
			cv::line(families[family], start - extended, end + extended, 255, 3);
		}
	}

	cv::Mat labels;
	cv::Mat stats;
	cv::Mat centroids;
	const int count = cv::connectedComponentsWithStats(families[0] & families[1], labels, stats, centroids, 8, CV_32S);

	Crossings crossings;
	for (int label = 1; label < count; ++label) {
		crossings.points.emplace_back(static_cast<float>(centroids.at<double>(label, 0)), static_cast<float>(centroids.at<double>(label, 1)));
	}
	std::ranges::sort(crossings.points, {}, &cv::Point2f::y);
	for (std::size_t family = 0; family < 2u; ++family) {
		const double radians         = familyAngles[family] * std::numbers::pi / 180.0;
		crossings.directions[family] = {static_cast<float>(std::cos(radians)), static_cast<float>(std::sin(radians))};
	}

	if (debugger) {
		cv::Mat drawn;
		cv::cvtColor(gray, drawn, cv::COLOR_GRAY2BGR);
		drawn.setTo(cv::Scalar(255, 0, 0), families[0]);
		drawn.setTo(cv::Scalar(0, 255, 0), families[1]);
		for (const auto& point: crossings.points) {
			cv::circle(drawn, point, 3, cv::Scalar(0, 0, 255), cv::FILLED);
		}
		debugger->add(std::format("Crossings ({}px)", gray.cols), drawn);
	}
	return crossings;
}

std::optional<Lattice> growLattice(const Crossings& crossings) {
	static constexpr double DENSE = 0.6; //!< Share of a lattice's points on crossings for it to be the grid.

	std::optional<Lattice> best;
	std::size_t bestExplained = 0;
	std::vector<bool> covered(crossings.points.size(), false); // A seed inside a grid already grown would grow the same one again.
	for (const auto& cell: seedCells(crossings)) {
		if (covered[cell[0]]) {
			continue;
		}

		const auto grown = grownFrom(cell, crossings.points);
		if (!grown) {
			continue;
		}
		const auto& [lattice, matches] = *grown;
		const cv::Matx33d toLattice    = lattice.H.inv();
		const auto between             = std::ranges::count_if(crossings.points, [&](const cv::Point2f point) {
			const cv::Vec3d ij = toLattice * cv::Vec3d(point.x, point.y, 1.0);
			const double i     = ij[0] / ij[2];
			const double j     = ij[1] / ij[2];
			const bool inside  = i > lattice.i.start - 0.5 && i < lattice.i.end - 0.5 && j > lattice.j.start - 0.5 && j < lattice.j.end - 0.5;
			return inside && std::hypot(i - std::round(i), j - std::round(j)) > MATCH_RADIUS;
		});

		// Only the grid itself blocks seeds. Not grid and clutter, which leaves lattice points without crossings, nor a
		// lattice at twice the grid spacing, which leaves crossings between its points. Crossings count, not lattice points:
		// where the lattice spacing shrinks to nothing, several points may claim the same crossing.
		const std::size_t explained = std::ranges::to<std::set>(matches | std::views::values).size();
		const double matched        = static_cast<double>(explained);
		const bool isGrid           = matched >= DENSE * lattice.i.size() * lattice.j.size() && static_cast<double>(between) <= (1.0 - DENSE) * matched;
		if (isGrid) {
			for (const auto& [coord, crossing]: matches) {
				covered[crossing] = true;
			}
		}
		if (explained > bestExplained) {
			best          = lattice;
			bestExplained = explained;
		}
	}
	return best;
}

BoardGrid fitBoardGrid(const Lattice& lattice, const Crossings& crossings, const cv::Mat& gray) {
	static constexpr double DARK_SHARE = 0.3; //!< Of the typical line darkness, for a sample to show a line.
	static constexpr double MAJORITY   = 0.5; //!< Share of samples showing a line above which a line counts as drawn and a cell as crossed.

	// 1. Line darkness of the grown lattice lines and of those up to a full board beyond them.
	std::array<std::map<int, std::vector<double>>, 2> darkness;
	std::vector<double> grownSamples;
	for (const std::size_t axis: {0u, 1u}) {
		const cv::Range lines  = axis == 0u ? lattice.i : lattice.j;
		const cv::Range across = axis == 0u ? lattice.j : lattice.i;
		const int beyond       = std::max(2, LARGEST_BOARD - lines.size()); // Even a full-size lattice may have grown onto a line beside the board.
		for (int line = lines.start - beyond; line < lines.end + beyond; ++line) {
			darkness[axis][line] = darknessAlong(gray, lattice.H, axis, line, across);
			if (line >= lines.start && line < lines.end) {
				grownSamples.append_range(darkness[axis][line]);
			}
		}
	}
	if (grownSamples.empty()) {
		return {.lattice = lattice, .confidence = 0.0};
	}
	const double typicalDarkness = std::max(2.0, median(grownSamples));

	// 2. Share of the samples that show a line: along each line, and in each cell between two neighbouring lines along the
	//    lines of the other family, which cross every cell of a board but none beyond its outer lines. Lines and cells mostly
	//    outside the image are left out.
	const auto lineShare = [&](const std::vector<double>& samples) {
		const auto dark = std::ranges::count_if(samples, [&](const double sample) { return sample > DARK_SHARE * typicalDarkness; });
		return static_cast<double>(dark) / static_cast<double>(samples.size());
	};
	std::array<std::map<int, double>, 2> drawn;
	std::array<std::map<int, double>, 2> crossed; // Cell c lies between the lines c and c + 1.
	for (const std::size_t axis: {0u, 1u}) {
		const cv::Range across = axis == 0u ? lattice.j : lattice.i;
		for (const auto& [line, samples]: darkness[axis]) {
			if (!samples.empty()) {
				drawn[axis][line] = lineShare(samples);
			}
		}
		for (int cell = darkness[axis].begin()->first - 1; cell <= darkness[axis].rbegin()->first; ++cell) {
			std::vector<double> samples;
			int seen = 0; // Lines of the other family mostly in the image within the cell.
			for (int other = across.start; other < across.end; ++other) {
				const std::vector<double> inCell = darknessAlong(gray, lattice.H, 1u - axis, other, {cell, cell + 2});
				seen += inCell.empty() ? 0 : 1;
				samples.append_range(inCell);
			}
			if (2 * seen > across.size()) {
				crossed[axis][cell] = lineShare(samples);
			}
		}
	}

	// 3. The board size and windows that agree best with a board: N drawn lines whose two margin cells no line crosses, all in
	//    the image. A line counts in favour by how far it is drawn above MAJORITY, a margin cell by how far it is crossed below.
	struct Window {
		double score{};
		int first{};
		double drawn{};       //!< Share of the samples showing a line along its lines.
		double clearMargin{}; //!< Share of the samples showing no line in the more crossed of its two margin cells.
	};
	const auto bestWindow = [&](const std::size_t axis, const int size) {
		std::optional<Window> best;
		for (auto first = drawn[axis].begin(); std::distance(first, drawn[axis].end()) >= size; ++first) {
			const auto last    = std::next(first, size);
			const auto before  = crossed[axis].find(first->first - 1);
			const auto after   = crossed[axis].find(first->first + size - 1);
			const bool inImage = std::prev(last)->first == first->first + size - 1 && before != crossed[axis].end() && after != crossed[axis].end();
			if (!inImage) {
				continue;
			}
			double drawnShare = 0.0;
			for (auto line = first; line != last; ++line) {
				drawnShare += line->second / size;
			}
			const double score = size * (drawnShare - MAJORITY) + 2.0 * MAJORITY - before->second - after->second;
			if (!best || score > best->score) {
				best = Window{.score = score, .first = first->first, .drawn = drawnShare, .clearMargin = 1.0 - std::max(before->second, after->second)};
			}
		}
		return best;
	};

	BoardGrid board{.lattice = lattice, .confidence = 0.0};
	std::optional<double> bestScore;
	double drawnLines   = 0.0;
	double clearMargins = 0.0;
	for (const int size: BOARD_SIZES) {
		const auto alongI = bestWindow(0u, size);
		const auto alongJ = bestWindow(1u, size);
		if (alongI && alongJ && (!bestScore || alongI->score + alongJ->score > *bestScore)) {
			bestScore     = alongI->score + alongJ->score;
			drawnLines    = 0.5 * (alongI->drawn + alongJ->drawn);
			clearMargins  = std::min(alongI->clearMargin, alongJ->clearMargin);
			board.lattice = {.H = lattice.H, .i = {alongI->first, alongI->first + size}, .j = {alongJ->first, alongJ->first + size}};
		}
	}

	// 4. Confidence: the weakest of how well the board's lines are drawn, how many of its intersections are crossings and how
	//    clear of lines its margins are.
	if (!bestScore || !isPlausibleBoard(board.lattice, gray.size())) {
		return board;
	}
	const int size             = board.lattice.i.size();
	const double intersections = static_cast<double>(matchedCrossings(board.lattice, crossings.points).size()) / (size * size);
	board.confidence           = std::min({drawnLines, intersections, clearMargins});
	return board;
}

} // namespace tengen::vision::core::internal
