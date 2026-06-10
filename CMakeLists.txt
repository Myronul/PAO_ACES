cmake_minimum_required(VERSION 3.10)
project(PAO_Project VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Debug)
add_compile_options(-g -O2)

find_package(OpenMP)
find_package(OpenCL REQUIRED)

find_package(SDL2 REQUIRED)
include_directories(${CMAKE_SOURCE_DIR}/inc ${SDL2_INCLUDE_DIRS})

set(SOURCES
    src/main.cpp
    src/hello.cpp
    src/app.cpp
)

add_executable(pao ${SOURCES})

if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|AMD64")
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(pao PRIVATE -mtune=native -msse2 -mssse3 -msse4.1 -msse4.2 -mno-avx -mno-avx2 -mfpmath=sse -fno-math-errno)
    endif()
endif()

if (OpenMP_CXX_FOUND)
    target_link_libraries(pao PRIVATE OpenMP::OpenMP_CXX)
endif()

if (TARGET OpenCL::OpenCL)
    target_link_libraries(pao PRIVATE OpenCL::OpenCL)
else()
    target_include_directories(pao PRIVATE ${OpenCL_INCLUDE_DIRS})
    target_link_libraries(pao PRIVATE ${OpenCL_LIBRARIES})
endif()

if (TARGET SDL2::SDL2)
    target_link_libraries(pao PRIVATE SDL2::SDL2)
else()
    target_link_libraries(pao PRIVATE ${SDL2_LIBRARIES})
endif()
