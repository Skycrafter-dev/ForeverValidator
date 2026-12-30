# radeon_check.py's build: ForeverValidator with HIP and radeon_check.cpp, nothing else.
cmake_minimum_required(VERSION 3.30)
project(ForeverValidatorRadeonCheck LANGUAGES CXX)
enable_language(HIP)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." validator EXCLUDE_FROM_ALL)
find_package(Threads REQUIRED)
add_executable(radeon-check radeon_check.cpp)
target_link_libraries(radeon-check PRIVATE forevervalidator_native forevervalidator_core Threads::Threads)
target_compile_features(radeon-check PRIVATE cxx_std_17)
