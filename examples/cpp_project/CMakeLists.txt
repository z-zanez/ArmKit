cmake_minimum_required(VERSION 3.20)
project(ArmKitCppExample LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -m aks.cpp cmake-dir
    OUTPUT_VARIABLE ARMKIT_CMAKE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
include("${ARMKIT_CMAKE_DIR}/ArmKit.cmake")
armkit_add_operator(affine SOURCE operators.py ENTRY affine SPEC affine.json)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE affine)
