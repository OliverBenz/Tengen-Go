include_guard(GLOBAL)

set(targetName visionGui.integration)

add_executable(${targetName}
    "${CMAKE_CURRENT_LIST_DIR}/cameraBoardReader.gtest.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/camera.gtest.cpp"
)

# Needs Qt's platform plugins, which are not copied next to the tests on Windows.
if(NOT WIN32)
    target_sources(${targetName}
        PRIVATE
            "${CMAKE_CURRENT_LIST_DIR}/cameraPreviewPresenter.gtest.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/imageView.gtest.cpp"
    )
endif()

# The image view is private to the vision gui library.
target_include_directories(${targetName}
    PRIVATE
        "${CMAKE_SOURCE_DIR}/src/vision/gui/src"
)

# Link to required libraries
target_link_libraries(${targetName}
    PRIVATE
        tengen::game::core
        tengen::vision::gui
        GTest::gtest_main
)

set_target_properties(${targetName}
    PROPERTIES
        FOLDER "${IDE_FOLDER_TESTS}/vision"
)

target_compile_definitions(${targetName} PRIVATE PATH_TEST_IMG="${CMAKE_CURRENT_LIST_DIR}/../resource/")

# Setup project settings
set_target_configuration(${targetName} Config::Default)
set_output_directory(${targetName})
tengen_copy_runtime_dlls(${targetName})

# Add tests
include(GoogleTest)
gtest_discover_tests(${targetName})
