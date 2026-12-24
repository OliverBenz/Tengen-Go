#include "imageConversion.hpp"

#include <cstddef>

namespace tengen::vision::gui {

Image toImage(const QImage& image) {
	const QImage bgrImage = image.convertToFormat(QImage::Format_BGR888);
	Image result{.width = bgrImage.width(), .height = bgrImage.height(), .data = {}};
	result.data.reserve(std::size_t{3} * static_cast<std::size_t>(bgrImage.width()) * static_cast<std::size_t>(bgrImage.height()));
	for (int y = 0; y < bgrImage.height(); ++y) { // Its rows may be padded, an Image's are not.
		result.data.insert(result.data.end(), bgrImage.constScanLine(y), bgrImage.constScanLine(y) + qsizetype{3} * bgrImage.width());
	}
	return result;
}

QImage toQImage(const Image& image) {
	return QImage(image.data.data(), image.width, image.height, qsizetype{3} * image.width, QImage::Format_BGR888).copy();
}

} // namespace tengen::vision::gui
