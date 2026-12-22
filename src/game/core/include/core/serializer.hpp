#pragma once

#include "model/board.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>

namespace tengen {
//! dotBW .. Text using '.' for empty 'B' for black and 'W' for white. Each board row in new line. Whitespace is ignored.
//! e.g 3x3 board  W . B
//                 W B .
//                 B . W
enum class SerializeFormat : std::uint8_t {
	dotBW
};


/*! Read a board state from a single file.
 *  \param [in]  filePath The file containing the board information in the specified format.
 *  \param [in]  format   The formt in which the board state is serialized in the given file.
 *  \returns     The board as specified in the file, or why it could not be read.
 */
std::expected<Board, std::string> readBoard(const std::filesystem::path& testFile, SerializeFormat format = SerializeFormat::dotBW);

} // namespace tengen
