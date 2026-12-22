include_guard(GLOBAL)

set(targetName visionAnalysis)

set(headers
    "${CMAKE_CURRENT_LIST_DIR}/src/boardAccuracy.hpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/corpus.hpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/gridAccuracy.hpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/measure.hpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/report.hpp"
)
set(sources
    "${CMAKE_CURRENT_LIST_DIR}/src/main.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/boardAccuracy.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/corpus.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/gridAccuracy.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/measure.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/report.cpp"
)

add_executable(${targetName} ${headers} ${sources})

target_link_libraries(${targetName}
    PRIVATE
        tengen::vision::core
        nlohmann_json::nlohmann_json
)

set_target_properties(${targetName}
    PROPERTIES
        FOLDER "${IDE_FOLDER_TOOLS}"
)

target_compile_definitions(${targetName}
    PRIVATE
        PATH_TEST_IMG="${CMAKE_SOURCE_DIR}/tests/vision/resource/"
)

# Setup project settings
set_target_configuration(${targetName} Config::Default)
set_output_directory(${targetName})
tengen_copy_runtime_dlls(${targetName})
