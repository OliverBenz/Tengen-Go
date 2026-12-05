include_guard(GLOBAL)

set(targetName manualSetup)

find_package(Qt6 ${TENGEN_QT_MIN_VERSION} REQUIRED COMPONENTS Widgets)

# Opens the camera itself, so it is a tool and not part of Tengen, see docs/Privacy.md.
add_executable(${targetName}
	"${CMAKE_CURRENT_LIST_DIR}/main.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/manualSetup.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/manualSetup.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/manualSetupPresenter.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/manualSetupPresenter.cpp"
	"${CMAKE_CURRENT_LIST_DIR}/camera.hpp"
	"${CMAKE_CURRENT_LIST_DIR}/camera.cpp"
)

target_link_libraries(${targetName}
	PRIVATE
		tengen::vision::gui
		tengen::vision::core
		Qt6::Widgets
)
set_target_properties(${targetName}
	PROPERTIES
		FOLDER  "${IDE_FOLDER_TOOLS}"
		AUTOMOC ON # Auto handling of QT Meta-Object Compiler
)

# Setup project settings
set_target_configuration(${targetName} Config::Default)
set_output_directory(${targetName})
tengen_deploy_qt(${targetName})
tengen_copy_runtime_dlls(${targetName})
