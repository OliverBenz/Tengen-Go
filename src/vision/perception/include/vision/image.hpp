#pragma once

#include <cstdint>
#include <vector>

namespace tengen::vision {

//! An 8 bit RGB image, row after row.
struct Image {
	int width{0};
	int height{0};
	std::vector<std::uint8_t> rgb{};
};

} // namespace tengen::vision
