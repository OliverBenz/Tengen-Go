#pragma once

#include "vision/image.hpp"

#include <QImage>

namespace tengen::vision::gui {

Image toImage(const QImage& image);
QImage toQImage(const Image& image); //!< A copy that owns its pixels, so it outlives the image.

} // namespace tengen::vision::gui
