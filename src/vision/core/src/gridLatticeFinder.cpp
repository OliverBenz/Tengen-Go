#include "gridLatticeFinder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

#if defined(VISION_DEBUG_LOGGING) && defined(VISION_LOG_GRIDFINDER)
#include <format>
#include <iostream>
#define DEBUG_LOG(x) std::cout << x;
#else
#define DEBUG_LOG(x) ((void)0);
#endif


/**
 * @brief 1D lattice fitting for Go board grid lines.
 *
 * Input to this module is a *sorted* list of candidate line-center positions per axis (pixels).
 * Detections may have missing lines and may include spurious lines (most commonly the physical board border).
 *
 * We model the grid as a 1D periodic lattice and fit it deterministically:
 *  1) estimate spacing from the mode of adjacent gaps,
 *  2) estimate phase by clustering modulo residuals r_i = c_i mod s,
 *  3) enumerate integer offsets that map detections to lattice indices,
 *  4) score fits by explained structure (inliers/span) and RMS alignment error,
 *  5) choose N jointly across vertical+horizontal fits and reconstruct equally-spaced grids.
 *
 * This avoids tolerance-based snapping loops and naturally rejects border artifacts as outliers.
 */
namespace tengen::vision::core {

/*! Estimate the dominant adjacent gap (grid spacing) using a coarse histogram.
 *  Using a mode (instead of a mean) is fast and robust against outlier gaps introduced by missing/spurious lines.
 *  The histogram only locates the dominant cluster; the returned spacing is the mean of the gaps in it.
 *
 * \param [in] gaps     Adjacent differences between sorted candidate centers (pixels).
 * \param [in] binWidth Histogram bin width (pixels).
 * \return     Estimated spacing in pixels, or 0.0 if @p gaps is empty.
 */
static double modeGap(const std::vector<double>& gaps, double binWidth) {
	// 0. Guard.
	if (gaps.empty()) {
		return 0.0;
	}

	// 1. Determine the observed gap range.
	const double gmin = *std::ranges::min_element(gaps); //!< Min gap (px)
	const double gmax = *std::ranges::max_element(gaps); //!< Max gap (px)

	// 2. Histogram gaps into uniform bins.
	const auto bins = static_cast<std::size_t>(std::ceil((gmax - gmin) / binWidth)) + 1u; //!< Number of bins (>= 1)
	std::vector<int> hist(bins, 0);                                                       //!< Per-bin counts

	//! \param [in] g One adjacent gap (px)
	const auto binOf = [&](const double g) {
		return static_cast<std::size_t>(std::max(0, static_cast<int>(std::floor((g - gmin) / binWidth)))); //!< Bin index
	};

	// g = one adjacent gap (px)
	for (const double g: gaps) {
		const auto b = binOf(g);
		if (b < bins) {
			hist[b]++; // vote
		}
	}

	// 3. Pick the most populated bin.
	const auto bestBin = static_cast<std::size_t>(std::ranges::max_element(hist) - hist.begin()); //!< argmax(hist)

	// 4. Average the gaps forming that cluster. Neighbour bins are included because the bin grid is anchored at
	//    gmin, so a cluster can straddle a bin boundary and split its votes.
	double sum        = 0.0; //!< Sum of the gaps in the dominant cluster (px)
	std::size_t count = 0u;  //!< Number of gaps in the dominant cluster
	for (const double g: gaps) {
		const auto b = binOf(g);
		if (b < bins && b + 1u >= bestBin && b <= bestBin + 1u) { // |b - bestBin| <= 1, without unsigned underflow
			sum += g;
			++count;
		}
	}

	return sum / static_cast<double>(count); // count >= 1: bestBin is an argmax, so it holds at least one gap.
}

/*! Positive modulo helper in [0, period).
 * \param [in] x      Value to wrap.
 * \param [in] period Period (must be > 0).
 * \return Wrapped value in [0, period), or 0.0 if @p period <= 0.
 */
static double positiveFmod(const double x, const double period) {
	if (period <= 0.0) {
		return 0.0;
	}

	double r = std::fmod(x, period); // raw fmod result
	if (r < 0.0) {
		r += period; // shift into [0, period)
	}
	if (r >= period) {
		r = 0.0; // guard against rare numerical edge cases
	}
	return r;
}

/*! Estimate the dominant lattice phase (offset) given a spacing.
 * For a true lattice with spacing s, centers c_i cluster around a common residual in:
 *   r_i = c_i mod s
 * We histogram residuals to find the dominant cluster and then compute a circular mean within that cluster neighborhood for sub-bin precision (handles
 * wrap-around at 0/s).
 *
 * \param [in] centersSorted Sorted candidate center positions (pixels).
 * \param [in] spacing       Lattice spacing (pixels).
 * \return     Phase r* in [0, spacing).
 */
static double dominantResidualPhase(const std::vector<double>& centersSorted, const double spacing) {
	if (centersSorted.empty() || spacing <= 0.) {
		return 0.;
	}

	// 1. Compute residuals r_i = c_i mod spacing, wrapped to [0, spacing).
	std::vector<double> residuals; // residuals in [0, spacing)
	residuals.reserve(centersSorted.size());
	for (const auto c: centersSorted) { // c = candidate center (px)
		residuals.push_back(positiveFmod(c, spacing));
	}

	// 2. Histogram residuals to find the dominant phase cluster.
	const double binWidth = std::clamp(0.04 * spacing, 1.0, 4.0);                         //!< Px (few pixels)
	const int bins        = std::max(8, static_cast<int>(std::ceil(spacing / binWidth))); //!< Number of bins around [0, spacing)
	std::vector<int> hist(static_cast<std::size_t>(bins), 0);                             //!< Residual histogram

	for (const double r: residuals) {
		int b = static_cast<int>(std::floor(r / binWidth));   //!< Bin index
		b     = std::clamp(b, 0, static_cast<int>(bins) - 1); // Safety clamp
		hist[static_cast<std::size_t>(b)]++;                  // Vote
	}

	//! \param [in] i Histogram bin index
	const auto smoothedCount = [&](const int i) -> int {
		const int prev = (i - 1 + bins) % bins;                                                                                 //!< Wrap-around previous
		const int next = (i + 1) % bins;                                                                                        //!< Wrap-around next
		return hist[static_cast<std::size_t>(prev)] + hist[static_cast<std::size_t>(i)] + hist[static_cast<std::size_t>(next)]; // 3-bin smoothing
	};

	// 3. Pick the (smoothed) mode bin.
	int bestBin   = 0;                  // best bin index
	int bestCount = -1;                 // best smoothed count
	for (int i = 0; i < bins; ++i) {    // i = bin index
		const int c = smoothedCount(i); // smoothed votes
		if (c > bestCount) {
			bestCount = c;
			bestBin   = i;
		}
	}

	const int prev = (bestBin - 1 + bins) % bins; //!< Neighborhood bin
	const int next = (bestBin + 1) % bins;        //!< Neighborhood bin

	// 4. Compute circular mean inside the dominant bin window (bestBin +/- 1) to get sub-bin phase.
	double sumSin = 0.0; // sum of sin(angle)
	double sumCos = 0.0; // sum of cos(angle)
	int used      = 0;   // number of residuals used

	//! r = residual (px)
	for (const double r: residuals) {
		int b = static_cast<int>(std::floor(r / binWidth)); //!< Bin index
		b     = std::clamp(b, 0, bins - 1);                 // safety clamp
		if (b != bestBin && b != prev && b != next) {
			continue; // keep dominant cluster only
		}

		const double ang = 2. * std::numbers::pi * (r / spacing); // map residual to a circle angle
		sumSin += std::sin(ang);
		sumCos += std::cos(ang);
		++used;
	}

	if (used == 0 || (std::abs(sumSin) + std::abs(sumCos)) < 1e-12) {
		// Fallback: center of dominant bin (still deterministic).
		const double phase = (static_cast<double>(bestBin) + 0.5) * binWidth; // bin center (px)
		return std::clamp(phase, 0.0, std::nextafter(spacing, 0.0));
	}

	// 5. Convert circular mean back to a phase in pixels.
	double ang = std::atan2(sumSin, sumCos); // mean angle in [-pi, pi]
	if (ang < 0.0) {
		ang += 2. * std::numbers::pi;
	}
	const double phase = (ang / (2. * std::numbers::pi)) * spacing; // phase r* (px)
	return std::clamp(phase, 0.0, std::nextafter(spacing, 0.0));
}

namespace {

struct LatticeScore {
	double rms{std::numeric_limits<double>::infinity()}; //!< RMS alignment error (px) over inlier indices
	std::size_t inliers{0};                              //!< Number of lattice indices k that received a match
	int span{0};                                         //!< Contiguous index span covered by inliers
	int offset{0};                                       //!< Integer multiple of spacing applied to the phase
};

//! Detections one lattice fit is evaluated on.
struct Variant {
	std::vector<double> centers; //!< Sorted candidate centers (px)
	std::size_t windowStart{0};  //!< Index of the first or dropped detection. Deterministic tie-break proxy.
};

//! Best lattice found for one variant.
struct VariantFit {
	LatticeScore score{};                                   //!< Best offset's score
	double start{0.0};                                      //!< Lattice start grid[0] (px)
	double spacing{0.0};                                    //!< Lattice spacing (px)
	double phase{0.0};                                      //!< Phase r* (px)
	double gapRms{std::numeric_limits<double>::infinity()}; //!< Adjacent-gap irregularity of the variant (px)
	std::size_t windowStart{0};                             //!< See Variant::windowStart
};

//! Both axes fitted for one board size.
struct JointCandidate {
	std::size_t N{0u};                                   //!< Board size
	double score{0.0};                                   //!< Combined ranking score; larger is better
	double rms{std::numeric_limits<double>::infinity()}; //!< Combined weighted RMS (px)
	std::size_t inliersTotal{0u};                        //!< ScoreV.inliers + scoreH.inliers
	std::vector<double> v;                               //!< Fitted vertical grid for this N
	std::vector<double> h;                               //!< Fitted horizontal grid for this N
};

} // namespace

//! Differences between neighbouring sorted centers (px).
static std::vector<double> adjacentGaps(const std::vector<double>& centers) {
	std::vector<double> gaps;
	if (centers.size() > 1u) {
		gaps.reserve(centers.size() - 1u);
	}
	for (std::size_t i = 0; i + 1 < centers.size(); ++i) {
		gaps.push_back(centers[i + 1] - centers[i]);
	}
	return gaps;
}

/*! Score a specific lattice start (phase + offset) for a given spacing and N.
 *  Each detected center is assigned to its nearest lattice index:
 *    k = round((c - start) / spacing)
 *  For each k we keep only the best-matching detection (smallest |error|).
 *  The score is computed from indices that got a match (inliers), their covered span, and the RMS alignment error.
 * \param [in]  centersSorted Sorted candidate center positions (pixels).
 * \param [in]  start         Lattice start position grid[0] (pixels).
 * \param [in]  spacing       Lattice spacing (pixels).
 * \param [in]  N             Board size (number of lines on this axis).
 * \param [out] outScore      Filled with inlier/span/RMS metrics if a valid score can be computed.
 * \return      True if at least one inlier was found; false otherwise.
 */
static bool evaluateLatticeOffset(const std::vector<double>& centersSorted, double start, double spacing, std::size_t N, LatticeScore& outScore) {
	// 0. Guard.
	if (N <= 0 || spacing <= 0.0) {
		return false;
	}

	// 1. For each lattice index k, keep the closest detected center (best absolute residual).
	std::vector<double> bestErr(N, std::numeric_limits<double>::infinity()); // per-k best error (px)
	std::vector<uint8_t> has(N, 0u);                                         // per-k match flag

	for (const double c: centersSorted) {           // c = detected center (px)
		const double kReal = (c - start) / spacing; // real-valued index
		const auto k       = std::lround(kReal);    // nearest lattice index
		if (k < 0 || std::cmp_greater_equal(k, N)) {
			continue;
		}

		const double predicted = start + static_cast<double>(k) * spacing; // lattice position for k
		const double e         = c - predicted;                            // residual error (px)
		const double ae        = std::abs(e);                              // |residual| (px)

		const std::size_t ki = static_cast<std::size_t>(k); // k as size_t for indexing
		if (has[ki] == 0u || ae < std::abs(bestErr[ki])) {
			bestErr[ki] = e;
			has[ki]     = 1u;
		}
	}

	// 2. Compute inlier count, covered span, and RMS error.
	double sumSq     = 0.0;                // sum of squared errors
	unsigned inliers = 0u;                 // number of matched indices
	std::size_t minK = N;                  // smallest matched k
	std::size_t maxK = 0;                  // largest matched k
	for (std::size_t k = 0u; k < N; ++k) { // k = lattice index
		if (has[k] == 0u) {
			continue;
		}
		++inliers;
		sumSq += bestErr[k] * bestErr[k];
		minK = std::min(minK, k);
		maxK = std::max(maxK, k);
	}

	if (inliers == 0u) {
		return false;
	}

	// 3. Fill output score.
	outScore.rms     = std::sqrt(sumSq / static_cast<double>(inliers));
	outScore.inliers = inliers;
	outScore.span    = (maxK >= minK) ? static_cast<int>(maxK - minK + 1) : 0;
	return true;
}

/*! Detections to fit a lattice of size N on:
 *  - contiguous windows of size N (or all detections if there are fewer),
 *  - with exactly N detections also every "drop-one" subset, so one spurious border line can be removed and the missing
 *    true line extrapolated by the lattice fit.
 */
static std::vector<Variant> buildVariants(const std::vector<double>& centersSorted, const std::size_t N) {
	const std::size_t M          = centersSorted.size();   // number of detections
	const std::size_t windowSize = M >= N ? N : M;         //!< Window size
	const std::size_t windows    = M >= N ? M - N + 1 : 1; //!< Number of contiguous windows

	std::vector<Variant> variants;
	for (std::size_t window = 0; window < windows; ++window) {
		const auto beginIt = centersSorted.begin() + static_cast<std::ptrdiff_t>(window);
		const auto endIt   = beginIt + static_cast<std::ptrdiff_t>(windowSize);
		variants.push_back({std::vector<double>(beginIt, endIt), window});
	}

	if (M == N) {
		for (std::size_t drop = 0; drop < M; ++drop) {
			Variant variant{.centers = {}, .windowStart = drop};
			variant.centers.reserve(M - 1);
			for (std::size_t i = 0; i < M; ++i) {
				if (i != drop) {
					variant.centers.push_back(centersSorted[i]);
				}
			}
			variants.push_back(std::move(variant));
		}
	}
	return variants;
}

//! Integer offsets to test: start = phase + offset * spacing. They come from mapping detections to approximate lattice indices.
static std::vector<int> candidateOffsets(const std::vector<double>& centers, const double phase, const double spacing, const std::size_t N) {
	std::vector<int> offsets; // unique offsets to test
	offsets.reserve(centers.size() * N);
	for (const double c: centers) {
		const int k = static_cast<int>(std::lround((c - phase) / spacing)); // approximate lattice index of the detection
		for (int j = 0; std::cmp_less(j, N); ++j) {                         // j = candidate lattice index [0..N-1]
			offsets.push_back(k - j);
		}
	}

	std::ranges::sort(offsets);
	offsets.erase(std::ranges::unique(offsets).begin(), offsets.end());
	return offsets;
}

//! Selection within one variant: maximize explained structure first (inliers/span), then minimize alignment error.
static bool isBetterOffset(const LatticeScore& score, const LatticeScore& best) {
	static constexpr double RMS_EPS = 1e-6;                                           //!< Epsilon for RMS comparisons (numerical stability)
	const bool betterInliers        = score.inliers > best.inliers;                   //!< Prefer more matched lattice indices
	const bool equalInliers         = score.inliers == best.inliers;                  //!< Tie on inliers
	const bool betterSpan           = score.span > best.span;                         //!< Prefer larger covered index span
	const bool equalSpan            = score.span == best.span;                        //!< Tie on span
	const bool betterRms            = score.rms + RMS_EPS < best.rms;                 //!< Prefer smaller RMS alignment error
	const bool equalRms             = std::abs(score.rms - best.rms) <= RMS_EPS;      //!< Tie on RMS
	const bool betterOffset         = std::abs(score.offset) < std::abs(best.offset); //!< Prefer smaller |offset| (more centered indexing)

	return betterInliers || (equalInliers && (betterSpan || (equalSpan && (betterRms || (equalRms && betterOffset)))));
}

/*! Fit a lattice of size N to the detections of one variant.
 *  Estimates spacing from the modal adjacent gap (modeGap()), phase by clustering modulo residuals (dominantResidualPhase()),
 *  then scores every integer offset by inliers/span + RMS and keeps the best.
 * \return Nullopt if no lattice fits.
 */
static std::optional<VariantFit> fitVariant(const Variant& variant, const std::size_t N) {
	const std::vector<double>& centers = variant.centers;
	if (centers.size() < 2) {
		return std::nullopt;
	}

	// 1. Estimate spacing from adjacent gaps (windowed to reduce influence of border outliers).
	const std::vector<double> gaps = adjacentGaps(centers); //!< Adjacent gaps (px)
	const double spacing           = modeGap(gaps, 4.0);    // spacing estimate (px)
	if (spacing < 1e-6 || !std::isfinite(spacing)) {
		return std::nullopt;
	}

	// 2. Gap regularity (tie-break within this N): true grid lines have near-constant adjacent gaps.
	double gapSumSq = 0.0; //!< sum of squared gap residuals
	for (const auto g: gaps) {
		const double d = g - spacing;
		gapSumSq += d * d;
	}
	const double gapRms = gaps.empty() ? std::numeric_limits<double>::infinity() : std::sqrt(gapSumSq / static_cast<double>(gaps.size()));

	// 3. Estimate phase from modulo residual clustering.
	const double phase = dominantResidualPhase(centers, spacing); // phase r* (px)

	// 4. Evaluate each offset and keep the best.
	VariantFit fit{.spacing = spacing, .phase = phase, .gapRms = gapRms, .windowStart = variant.windowStart};
	for (const int offset: candidateOffsets(centers, phase, spacing, N)) {
		const double start = phase + static_cast<double>(offset) * spacing; //!< candidate grid[0] (px)

		LatticeScore score{}; //!< score for this candidate start
		score.offset = offset;
		if (!evaluateLatticeOffset(centers, start, spacing, N, score)) {
			continue;
		}
		if (isBetterOffset(score, fit.score)) {
			fit.score = score;
			fit.start = start;
		}
	}

	if (!std::isfinite(fit.score.rms) || fit.score.inliers == 0) {
		return std::nullopt;
	}
	return fit;
}

/*! Select the best variant for this N using a composite objective:
 *    objective = rms + lambdaGap * gapRms + lambdaMiss * missingLines + lambdaSpacing * |spacing - globalModeSpacing|.
 *  The spacing consistency term stabilizes selection when drop-one variants can overfit a subset.
 */
static bool isBetterVariant(const VariantFit& current, const VariantFit& best, const std::size_t N, const double globalModeSpacing) {
	static constexpr double RMS_EPS  = 1e-6; //!< Epsilon for floating comparisons
	static constexpr double LAMBDA_G = 0.35; //!< Weight for adjacent-gap irregularity
	static constexpr double LAMBDA_M = 2.00; //!< Weight per missing lattice line (N - inliers)
	static constexpr double LAMBDA_S = 1.50; //!< Weight for spacing deviation from global mode spacing

	const double missCur        = static_cast<double>(N) - static_cast<double>(current.score.inliers);
	const double missBest       = static_cast<double>(N) - static_cast<double>(best.score.inliers);
	const double spacingDevCur  = std::isfinite(globalModeSpacing) ? std::abs(current.spacing - globalModeSpacing) : 0.0;
	const double spacingDevBest = std::isfinite(globalModeSpacing) ? std::abs(best.spacing - globalModeSpacing) : 0.0;
	const double objectiveCur   = current.score.rms + LAMBDA_G * current.gapRms + LAMBDA_M * missCur + LAMBDA_S * spacingDevCur;
	const double objectiveBest  = best.score.rms + LAMBDA_G * best.gapRms + LAMBDA_M * missBest + LAMBDA_S * spacingDevBest;

	const bool betterObjective  = objectiveCur + RMS_EPS < objectiveBest;
	const bool equalObjective   = std::abs(objectiveCur - objectiveBest) <= RMS_EPS;
	const bool betterInliers    = current.score.inliers > best.score.inliers;
	const bool equalInliers     = current.score.inliers == best.score.inliers;
	const bool betterSpan       = current.score.span > best.score.span;
	const bool equalSpan        = current.score.span == best.score.span;
	const bool betterGapRms     = current.gapRms + RMS_EPS < best.gapRms;
	const bool equalGapRms      = std::abs(current.gapRms - best.gapRms) <= RMS_EPS;
	const bool betterRms        = current.score.rms + RMS_EPS < best.score.rms;
	const bool equalRms         = std::abs(current.score.rms - best.score.rms) <= RMS_EPS;
	const bool betterSpacingDev = spacingDevCur + RMS_EPS < spacingDevBest;
	const bool equalSpacingDev  = std::abs(spacingDevCur - spacingDevBest) <= RMS_EPS;
	const bool preferLeftWindow = current.windowStart < best.windowStart;

	return betterObjective ||
	       (equalObjective &&
	        (betterInliers ||
	         (equalInliers &&
	          (betterSpan || (equalSpan && (betterGapRms || (equalGapRms && (betterRms || (equalRms && (betterSpacingDev || (equalSpacingDev && preferLeftWindow)))))))))));
}

/*! Fit a 1D equally-spaced lattice to candidate centers for a fixed N.
 *  Every variant of the detections (buildVariants()) gets its own fit (fitVariant()), the best one (isBetterVariant()) is
 *  reconstructed as the full lattice.
 *
 * \param [in] centersSorted Sorted candidate center positions for one axis (pixels).
 * \param [in] N             Board size to fit (number of lines on this axis).
 * \return     Selected lattice positions (size = N). Nullopt if no lattice fit was found.
 */
static std::optional<std::vector<double>> selectGridByLatticeFit(const std::vector<double>& centersSorted, const std::size_t N) {
	// Need enough detections to estimate spacing/phase robustly.
	if (centersSorted.size() < 6) {
		return std::nullopt;
	}

	// Global mode spacing from the full axis candidates (used as a consistency prior across variants).
	const double globalModeSpacing = modeGap(adjacentGaps(centersSorted), 4.0);

	VariantFit best{}; //!< Best fit for this N
	for (const Variant& variant: buildVariants(centersSorted, N)) {
		const auto fit = fitVariant(variant, N);
		if (fit && isBetterVariant(*fit, best, N, globalModeSpacing)) {
			best = *fit;
		}
	}

	if (!std::isfinite(best.score.rms) || best.score.inliers == 0u) {
		DEBUG_LOG(std::format(" - Fit N={}: no valid lattice fit\n", N));
		return std::nullopt;
	}

	DEBUG_LOG(std::format(" - Fit N={}: rms={:.3f}px inliers={}/{} span={} gapRms={:.3f}px windowStart={}\n", N, best.score.rms, best.score.inliers, N,
	                      best.score.span, best.gapRms, best.windowStart));

	// Reconstruct the full lattice for this N.
	std::vector<double> grid(N);
	for (std::size_t k = 0u; k < N; ++k) { // k = lattice line index
		grid[k] = best.start + static_cast<double>(k) * best.spacing;
	}

	DEBUG_LOG(std::format("Selected N={} spacing={:.3f} phase={:.3f} offset={} rms={:.3f}px inliers={}/{} windowStart={}\n", N, best.spacing, best.phase,
	                      best.score.offset, best.score.rms, best.score.inliers, N, best.windowStart));

	return grid;
}

static bool isValidBoardSize(const std::size_t n) {
	return n == 9u || n == 13u || n == 19u;
}

//! How well a candidate's implied span matches the expected axis extent. 1.0 = perfect match.
//! Rejects a smaller N that only "explains" the detections because occlusion removed some. 0 disables it.
static double extentFitScore(const double span, const double expectedExtent) {
	if (!(expectedExtent > 0.0) || !std::isfinite(span)) {
		return 1.0;
	}
	const double ratio = span / expectedExtent;
	return 1.0 / (1.0 + std::abs(ratio - 1.0));
}

static double safeRatio(const std::size_t num, const std::size_t den) {
	return den == 0u ? 0.0 : static_cast<double>(num) / static_cast<double>(den);
}

static double harmonicMean(const double a, const double b) {
	const double sum = a + b;
	return (sum <= 0.0) ? 0.0 : (2.0 * a * b) / sum;
}

static bool isBetterJointCandidate(const JointCandidate& lhs, const JointCandidate& rhs) {
	static constexpr double SCORE_EPS = 1e-12; //!< Epsilon for score comparisons.
	static constexpr double RMS_EPS   = 1e-6;  //!< Epsilon for RMS comparisons.

	if (std::abs(lhs.score - rhs.score) > SCORE_EPS) {
		return lhs.score > rhs.score;
	}
	if (std::abs(lhs.rms - rhs.rms) > RMS_EPS) {
		return lhs.rms < rhs.rms; // Prefer smaller alignment error.
	}
	if (lhs.inliersTotal != rhs.inliersTotal) {
		return lhs.inliersTotal > rhs.inliersTotal; // Prefer more absolute inliers.
	}
	return rhs.N == 0u || lhs.N < rhs.N; // Deterministic tie-break.
}

//! Fit both axes for board size N and score them together. Nullopt if an axis has no lattice fit.
static std::optional<JointCandidate> fitJoint(const std::vector<double>& vCenters, const std::vector<double>& hCenters, const std::size_t N,
                                              const double expectedExtentV, const double expectedExtentH) {
	auto vGrid = selectGridByLatticeFit(vCenters, N); //!< Fitted vertical grid for this N
	if (!vGrid) {
		return std::nullopt;
	}
	auto hGrid = selectGridByLatticeFit(hCenters, N); //!< Fitted horizontal grid for this N
	if (!hGrid) {
		return std::nullopt;
	}

	// Just need two lines for spacing calculation
	if (vGrid->size() < 2u || hGrid->size() < 2u) {
		return std::nullopt;
	}

	const double vStart   = vGrid->front();            //!< Vertical grid[0] (px)
	const double vSpacing = (*vGrid)[1] - (*vGrid)[0]; //!< Vertical spacing (px)
	const double hStart   = hGrid->front();            //!< Horizontal grid[0] (px)
	const double hSpacing = (*hGrid)[1] - (*hGrid)[0]; //!< Horizontal spacing (px)
	if (!(vSpacing > 1e-6 && hSpacing > 1e-6 && std::isfinite(vSpacing) && std::isfinite(hSpacing))) {
		return std::nullopt;
	}

	// Re-score against the full candidate lists to get robust inlier counts.
	LatticeScore scoreV{}; //!< Vertical axis score vs all candidates
	LatticeScore scoreH{}; //!< Horizontal axis score vs all candidates
	if (!evaluateLatticeOffset(vCenters, vStart, vSpacing, N, scoreV)) {
		return std::nullopt;
	}
	if (!evaluateLatticeOffset(hCenters, hStart, hSpacing, N, scoreH)) {
		return std::nullopt;
	}

	const auto totalInliers   = scoreV.inliers + scoreH.inliers;                            //!< Total explained lines
	const double completeness = safeRatio(totalInliers, 2u * N);                            //!< Fraction of lattice lines explained.
	const double coverage     = safeRatio(totalInliers, vCenters.size() + hCenters.size()); //!< Fraction of detections explained.
	const double balanced     = harmonicMean(completeness, coverage);                       //!< Joint quality (avoid N-size bias).
	const double rms          = (totalInliers > 0)                                          //!< Combined weighted RMS (px)
	                                    ? std::sqrt((scoreV.rms * scoreV.rms * static_cast<double>(scoreV.inliers) +
	                                                 scoreH.rms * scoreH.rms * static_cast<double>(scoreH.inliers)) /
	                                                static_cast<double>(totalInliers))
	                                    : std::numeric_limits<double>::infinity();

	// This N's implied physical span (outermost fitted lines), compared against the known board extent.
	const double spanV     = vGrid->back() - vGrid->front();
	const double spanH     = hGrid->back() - hGrid->front();
	const double extentFit = harmonicMean(extentFitScore(spanV, expectedExtentV), extentFitScore(spanH, expectedExtentH));

	// Multiplied rather than ranked one after the other: expectedExtent depends on how BoardFinder framed
	// the board, which varies too much for it to overrule the line evidence on its own.
	const double score = extentFit * balanced;

	DEBUG_LOG(std::format(" - Joint N={}: spanV={:.1f}/{:.1f} spanH={:.1f}/{:.1f} extentFit={:.3f} balanced={:.3f} completeness={:.3f} coverage={:.3f} "
	                      "rms={:.3f}px inliers={} score={:.3f}\n",
	                      N, spanV, expectedExtentV, spanH, expectedExtentH, extentFit, balanced, completeness, coverage, rms, totalInliers, score));

	return JointCandidate{.N = N, .score = score, .rms = rms, .inliersTotal = totalInliers, .v = std::move(*vGrid), .h = std::move(*hGrid)};
}

bool findGrid(const std::vector<double>& vCenters, const std::vector<double>& hCenters, std::vector<double>& vGrid, std::vector<double>& hGrid,
              const std::vector<std::size_t>& candidateNs, double expectedExtentV, double expectedExtentH) {
#ifndef NDEBUG
	// Estimate a spacing from the vertical axis for logging / sanity checks.
	DEBUG_LOG("DEBUG: Estimated spacing s=" << modeGap(adjacentGaps(vCenters), 4.0));
#endif

	std::vector<std::size_t> NsAll; //!< Candidate board sizes to evaluate.
	NsAll.reserve(candidateNs.size());
	for (const auto n: candidateNs) {
		if (isValidBoardSize(n)) {
			NsAll.push_back(n);
		}
	}
	if (NsAll.empty()) {
		return false;
	}

	// Jointly select N using both axes. This avoids locking onto a wrong N when one axis happens to
	// have an exact valid count due to missing detections (e.g., 13x13 board with 9 detected lines).
	std::optional<JointCandidate> best;
	for (const auto N: NsAll) {
		auto current = fitJoint(vCenters, hCenters, N, expectedExtentV, expectedExtentH);
		if (current && (!best || isBetterJointCandidate(*current, *best))) {
			best = std::move(current);
		}
	}

	// Must have a valid selection.
	if (!best || best->N == 0) {
		return false;
	}

	// Output fitted lattices for both axes.
	// Even when detections happen to have exactly N candidates, one or more can still be a border artifact
	// replacing a true grid line. Always using the fitted lattice avoids locking onto that failure mode.
	vGrid = std::move(best->v);
	hGrid = std::move(best->h);

	// Ensure consistency.
	return isValidBoardSize(vGrid.size()) && isValidBoardSize(hGrid.size()) && vGrid.size() == hGrid.size();
}

bool findGrid(const std::vector<double>& vCenters, const std::vector<double>& hCenters, std::vector<double>& vGrid, std::vector<double>& hGrid,
              double expectedExtentV, double expectedExtentH) {
	static const std::vector<std::size_t> kDefaultNs = {19u, 13u, 9u};
	return findGrid(vCenters, hCenters, vGrid, hGrid, kDefaultNs, expectedExtentV, expectedExtentH);
}

} // namespace tengen::vision::core
