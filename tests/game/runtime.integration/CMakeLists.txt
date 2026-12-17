include_guard(GLOBAL)

set(targetName gameRuntime.integration)

add_executable(${targetName}
    "${CMAKE_CURRENT_LIST_DIR}/cameraGame.gtest.cpp"
)

# Link to required libraries
target_link_libraries(${targetName}
    PRIVATE
        tengen::game::core
        tengen::game::runtime
        tengen::vision::core
        tengen::vision::perception
        GTest::gtest_main
)

set_target_properties(${targetName}
    PROPERTIES
        FOLDER "${IDE_FOLDER_TESTS}/game"
)

target_compile_definitions(${targetName} PRIVATE PATH_TEST_IMG="${CMAKE_CURRENT_LIST_DIR}/../../vision/resource/")

# Setup project settings
set_target_configuration(${targetName} Config::Default)
set_output_directory(${targetName})
tengen_copy_runtime_dlls(${targetName})

# Add tests
include(GoogleTest)
gtest_discover_tests(${targetName})
