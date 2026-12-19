include_guard(GLOBAL)

set(targetName visionPerception.integration)

add_executable(${targetName}
    "${CMAKE_CURRENT_LIST_DIR}/boardReader.gtest.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/boardWarp.gtest.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/symmetryBreaking.gtest.cpp"
)

target_link_libraries(${targetName}
    PRIVATE
        tengen::game::core
        tengen::vision::core
        tengen::vision::perception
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
