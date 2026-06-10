cmake_minimum_required(VERSION 3.10)
project(PAO_Project VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Debug)
add_compile_options(-g -O0)

find_package(SDL2 REQUIRED)
include_directories(${CMAKE_SOURCE_DIR}/inc ${SDL2_INCLUDE_DIRS})

set(SOURCES
    src/main.cpp
    src/hello.cpp
    src/app.cpp
)

add_executable(pao ${SOURCES})

if (TARGET SDL2::SDL2)
    target_link_libraries(pao PRIVATE SDL2::SDL2)
else()
    target_link_libraries(pao PRIVATE ${SDL2_LIBRARIES})
endif()
