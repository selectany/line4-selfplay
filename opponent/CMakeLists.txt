cmake_minimum_required(VERSION 3.16)
project(line4_opponent LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(line4_opponent line4_opponent.cpp)
target_compile_features(line4_opponent PRIVATE cxx_std_17)
if(MSVC)
  target_compile_options(line4_opponent PRIVATE /W4)
else()
  target_compile_options(line4_opponent PRIVATE -Wall -Wextra)
endif()
