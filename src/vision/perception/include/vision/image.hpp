#pragma once

#include <cstdint>
#include <vector>

namespace tengen::vision {

//! An 8 bit colour image.
struct Image {
	int width{0};                     //!< Width of the image.
	int height{0};                    //!< Height of the image.
	std::vector<std::uint8_t> data{}; //!< In BGR format, row after row.
};

} // namespace tengen::vision
