#pragma once

#include "vision/boardWarp.hpp"
#include "vision/core/boardFinder.hpp"

#include <optional>

namespace tengen::vision::internal {

//! The board within the corners as core::warpToCorners warps it, but turned so the first corner is at the top left.
//! H_0 maps the frame onto the turned board. None if the corners span no board.
std::optional<core::WarpResult> warpToPicked(const cv::Mat& frame, const BoardCorners& corners);

} // namespace tengen::vision::internal
