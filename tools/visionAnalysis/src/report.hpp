#pragma once

#include "boardAccuracy.hpp"
#include "gridAccuracy.hpp"
#include "measure.hpp"

namespace tengen::vision::analysis {

//! Each image against its labelled ground truth.
void printLabelledReport(const ImageSet& set, const std::vector<Measurement>& measurements);

//! Each frame against the set's own median quad. A fixed camera should not move, so drift means a failure.
void printSeriesReport(const ImageSet& set, const std::vector<Measurement>& measurements);

//! BoardFinder outcome counts and runtimes per disturbance.
void printBoardAccuracy(const std::vector<BoardAccuracy>& accuracies);

//! GridFinder outcome counts per input quad.
void printGridAccuracy(const std::vector<GridAccuracy>& accuracies);

} // namespace tengen::vision::analysis
