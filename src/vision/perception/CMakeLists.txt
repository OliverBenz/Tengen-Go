include_guard(GLOBAL)

set(targetName visionPerception)

# TODO: We still need this if tengen::vision::core links OpenCV privately?
find_package(OpenCV ${TENGEN_OPENCV_MIN_VERSION} REQUIRED)

# Get files to build
set(headers
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/source.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/vision.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/manualSetup.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/image.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/boardWarp.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/camera.hpp"
)
set(sources
	"${CMAKE_CURRENT_LIST_DIR}/src/vision.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/manualSetup.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/boardWarp.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/camera.cpp"
)

add_library(${targetName} STATIC ${headers} ${sources})
add_library(tengen::vision::perception ALIAS ${targetName})

target_include_directories(${targetName}
	PUBLIC
		"${CMAKE_CURRENT_LIST_DIR}/include"
)
target_link_libraries(${targetName}
	PRIVATE
		tengen::vision::core
	PUBLIC
		tengen::game::model
)

set_target_properties(${targetName}
	PROPERTIES
		FOLDER "${IDE_FOLDER_SOURCE}/vision"
)

# Setup project settings
set_target_configuration(${targetName} Config::Default)
set_output_directory(${targetName})
