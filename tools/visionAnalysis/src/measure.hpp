#pragma once

#include "corpus.hpp"

#include "vision/core/gridFinder.hpp"

namespace tengen::vision::analysis {

//! cornerOffset() or gridOffset() below this: every corner lies nearer its labelled grid corner than any other intersection.
inline constexpr double ON_GRID_LINE = 0.5;

//! Geometry measured for one image. Fields stay at their defaults when an earlier stage failed.
struct Measurement {
	std::filesystem::path image;
	bool boardFound{};    //!< BoardFinder produced a valid warp.
	Corners contour{};    //!< BoardFinder's quad, original image space.
	unsigned boardSize{}; //!< GridFinder's detected size, 0 when it failed.
	double spacing{};     //!< GridFinder's grid spacing in B space (px).

	double cornerOffset{}; //!< cornerOffset() of BoardFinder's quad.
	double gridFill{};     //!< Fraction of the B_0 canvas spanned by the labelled grid.
	double spacingError{}; //!< Spacing deviation from the labelled grid, as a signed fraction.
	double gridOffset{};   //!< gridOffset() of GridFinder's result.
};

Measurement measureImage(const std::filesystem::path& image, const std::optional<GroundTruth>& truth);

//! Worst distance of \p quad's corners to the labelled grid corners, in labelled grid spacings (image space).
double cornerOffset(const Corners& quad, const GroundTruth& truth);

//! Worst corner distance under the permutation minimising total distance, since corners are unordered.
double cornerDistance(const Corners& lhs, const Corners& rhs);

//! Worst distance of the outermost detected intersections to the labelled grid corners, in labelled grid spacings.
//! \pre \p geometry is valid (core::isValidGeometry()).
double gridOffset(const core::BoardGeometry& geometry, const GroundTruth& truth);

//! Per-corner median quad. A fixed-camera series should hold still, so this is its reference.
Corners medianQuad(const std::vector<Corners>& quads);

} // namespace tengen::vision::analysis
