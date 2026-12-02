cmake_minimum_required(VERSION 3.30)
project(wesl-cpp VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# When consumed through add_subdirectory()/FetchContent, only the interface
# library is built; the executables are opt-in.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(WESL_IS_TOP_LEVEL ON)
else()
    set(WESL_IS_TOP_LEVEL OFF)
endif()

if(WESL_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- options ----
option(WESL_BUILD_CLI "Build the wesl CLI (drop-in replacement for wesl-cli)" ${WESL_IS_TOP_LEVEL})
option(WESL_BUILD_TESTS "Build the wesl-cpp tester and unit tests" ${WESL_IS_TOP_LEVEL})
option(WESL_BUILD_PARITY "Build the parity harness comparing wesl-cpp against wesl-rs" ${WESL_IS_TOP_LEVEL})
option(WESL_HEADER_ONLY "Consume wesl as a header-only library (default ON); when OFF, build the optional single-TU wesl.cpp" ON)
option(WESL_ENABLE_TIDY "Run clang-tidy on all targets" OFF)

# ---- default spec-test corpus ----
# wesl-test runs the shared JSON test corpus from the sibling wesl-rs checkout.
# The path is baked in so `ctest` works from the build directory; pass
# -DWESL_SPEC_TESTS_DIR=<dir> to point at another corpus.
set(WESL_SPEC_TESTS_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../wesl-rs/crates/wesl-test/spec-tests"
    CACHE PATH "Default spec-tests directory for wesl-test")

# ---- header-only core library (INTERFACE) ----
add_library(wesl INTERFACE)
add_library(wesl::wesl ALIAS wesl)
target_include_directories(wesl INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(wesl INTERFACE cxx_std_23)

# ---- optional compiled mode: one translation unit ----
if(NOT WESL_HEADER_ONLY)
    add_library(wesl-compiled STATIC src/wesl.cpp)
    target_link_libraries(wesl-compiled PUBLIC wesl)
    set_target_properties(wesl-compiled PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# ---- warnings ----
function(wesl_apply_warnings target)
    target_compile_options(${target} PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow
        -Wnon-virtual-dtor -Wold-style-cast -Wcast-align -Wunused -Woverloaded-virtual
        -Wnull-dereference -Wdouble-promotion -Wformat=2
    )
    if(WESL_ENABLE_TIDY AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_target_properties(${target} PROPERTIES
            CXX_CLANG_TIDY "clang-tidy;--config-file=${CMAKE_CURRENT_SOURCE_DIR}/.clang-tidy"
        )
    endif()
endfunction()

# ---- CLI ----
if(WESL_BUILD_CLI)
    add_executable(wesl-cli src/main.cpp)
    if(WESL_HEADER_ONLY)
        target_link_libraries(wesl-cli PRIVATE wesl)
    else()
        target_link_libraries(wesl-cli PRIVATE wesl-compiled)
    endif()
    wesl_apply_warnings(wesl-cli)
endif()

# ---- tester ----
if(WESL_BUILD_TESTS)
    add_executable(wesl-test tests/test_main.cpp)
    if(WESL_HEADER_ONLY)
        target_link_libraries(wesl-test PRIVATE wesl)
    else()
        target_link_libraries(wesl-test PRIVATE wesl-compiled)
    endif()
    wesl_apply_warnings(wesl-test)
    target_compile_definitions(wesl-test
        PRIVATE WESL_SPEC_TESTS_DIR="${WESL_SPEC_TESTS_DIR}")
    enable_testing()
    add_test(NAME wesl-test COMMAND wesl-test)
endif()

# ---- parity harness ----
if(WESL_BUILD_PARITY)
    add_executable(wesl-parity parity/parity_main.cpp)
    if(WESL_HEADER_ONLY)
        target_link_libraries(wesl-parity PRIVATE wesl)
    else()
        target_link_libraries(wesl-parity PRIVATE wesl-compiled)
    endif()
    wesl_apply_warnings(wesl-parity)
endif()
