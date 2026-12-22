#include "core/serializer.hpp"
#include "model/gameUpdates.hpp"

#include <algorithm>
#include <cassert>
#include <format>
#include <fstream>
#include <string>

namespace tengen {

static std::expected<Board, std::string> readDotBWBoard(const std::filesystem::path& testFile) {
	assert(testFile.extension().string() == ".txt"); // Our TXT testfiles must be stored as such.

	std::ifstream file(testFile);
	if (!file.is_open()) {
		return std::unexpected(std::format("Could not open file: {}", testFile.string()));
	}

	// Get first line, check board size.
	std::string line;
	std::getline(file, line);
	line.erase(std::remove_if(line.begin(), line.end(), ::isspace), line.end());

	const auto size = static_cast<unsigned>(line.size());
	if (!isSupportedBoardSize(size)) {
		return std::unexpected(std::format("Invalid board size: {}", size));
	}

	Board board(size);
	unsigned y = 0u; //!< Board y coordinate.
	do {
		line.erase(std::remove_if(line.begin(), line.end(), ::isspace), line.end());

		assert(y < board.size());
		if (line.size() != board.size()) {
			return std::unexpected("Invalid test file format");
		}

		unsigned x = 0u;
		for (const auto token: line) {
			switch (token) {
			case '.':
				break;
			case 'B':
				board.place({x, y}, Board::Stone::Black);
				break;
			case 'W':
				board.place({x, y}, Board::Stone::White);
				break;
			default:
				return std::unexpected("Invalid test file format");
			}
			++x;
		}

		++y;
		assert(x == board.size());
	} while (std::getline(file, line));

	return board;
}

std::expected<Board, std::string> readBoard(const std::filesystem::path& testFile, SerializeFormat format) {
	switch (format) {
	case SerializeFormat::dotBW:
		return readDotBWBoard(testFile);
	}
	return std::unexpected("Unknown serialize format");
}

} // namespace tengen
