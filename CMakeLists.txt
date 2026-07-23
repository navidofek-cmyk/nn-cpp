cmake_minimum_required(VERSION 3.16)
project(nn_cpp20 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(nn INTERFACE)
target_include_directories(nn INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(approximate src/main.cpp)
target_link_libraries(approximate PRIVATE nn)

if(MSVC)
    target_compile_options(approximate PRIVATE /W4)
else()
    target_compile_options(approximate PRIVATE -Wall -Wextra -O2)
endif()

enable_testing()
add_executable(nn_tests tests/test_nn.cpp)
target_link_libraries(nn_tests PRIVATE nn)
add_test(NAME nn_tests COMMAND nn_tests)
