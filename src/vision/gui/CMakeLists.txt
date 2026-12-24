include_guard(GLOBAL)

set(targetName visionGui)

find_package(Qt6 ${TENGEN_QT_MIN_VERSION} REQUIRED COMPONENTS Widgets Multimedia Concurrent)

# Get files to build
set(headers
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/gui/manualSetupView.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/gui/camera.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/gui/cameraBoardReader.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/gui/cameraPreviewView.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/include/vision/gui/cameraPreviewPresenter.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/imageConversion.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/imageView.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/settings.hpp"
)
set(sources
	"${CMAKE_CURRENT_LIST_DIR}/src/manualSetupView.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/camera.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/cameraBoardReader.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/cameraPreviewView.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/cameraPreviewPresenter.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/imageConversion.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/src/imageView.cpp"
)

add_library(${targetName} STATIC ${headers} ${sources})
add_library(tengen::vision::gui ALIAS ${targetName})

target_include_directories(${targetName}
	PUBLIC
		"${CMAKE_CURRENT_LIST_DIR}/include"
)
target_link_libraries(${targetName}
	PUBLIC
		tengen::vision::perception
		Qt6::Widgets
		Qt6::Multimedia
	PRIVATE
		Qt6::Concurrent
)

set_target_properties(${targetName}
	PROPERTIES
		FOLDER  "${IDE_FOLDER_SOURCE}/vision"
		AUTOMOC ON # Auto handling of QT Meta-Object Compiler
)

# Setup project settings
set_target_configuration(${targetName} Config::Default)
set_output_directory(${targetName})
