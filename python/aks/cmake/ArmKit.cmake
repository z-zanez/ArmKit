include_guard(GLOBAL)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Build-host Python only. Consumers link dl and include a header-only wrapper;
# they do not link Python, LLVM, or generated numerical C++ sources.
execute_process(COMMAND "${Python3_EXECUTABLE}" -m aks.cpp sdk
    --output "${CMAKE_CURRENT_BINARY_DIR}/armkit-sdk" --print-inputs
    OUTPUT_VARIABLE _armkit_sdk_inputs OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _armkit_sdk_result ERROR_VARIABLE _armkit_sdk_error)
if(NOT _armkit_sdk_result EQUAL 0)
    message(FATAL_ERROR "ArmKit SDK configuration failed: ${_armkit_sdk_error}")
endif()
string(REPLACE "\n" ";" _armkit_sdk_inputs "${_armkit_sdk_inputs}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/../cpp.py" ${_armkit_sdk_inputs})
if(NOT TARGET ArmKit::Runtime)
    add_library(ArmKit::Runtime INTERFACE IMPORTED GLOBAL)
    set_target_properties(ArmKit::Runtime PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}/armkit-sdk/include"
        INTERFACE_COMPILE_FEATURES cxx_std_17
        INTERFACE_LINK_LIBRARIES "${CMAKE_DL_LIBS}")
endif()

function(armkit_add_operator name)
    cmake_parse_arguments(AK "" "SOURCE;ENTRY;SPEC" "DEPENDS" ${ARGN})
    if(AK_UNPARSED_ARGUMENTS OR NOT AK_SOURCE OR NOT AK_ENTRY OR NOT AK_SPEC)
        message(FATAL_ERROR "armkit_add_operator(name SOURCE file ENTRY function SPEC json [DEPENDS files...])")
    endif()
    if(NOT name MATCHES "^[A-Za-z][A-Za-z0-9_]*$")
        message(FATAL_ERROR "ArmKit operator target must be an identifier")
    endif()
    get_filename_component(source "${AK_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    get_filename_component(spec "${AK_SPEC}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    set(root "${CMAKE_CURRENT_BINARY_DIR}/armkit/${name}")
    set(header "${root}/include/${name}.hpp")
    add_custom_command(OUTPUT "${header}"
        COMMAND "${Python3_EXECUTABLE}" -m aks.cpp compile "${source}"
            --entry "${AK_ENTRY}" --spec "${spec}" --build-root "${root}"
            --header "${header}" --name "${name}" --depfile "${root}/dependencies.d"
        DEPENDS "${source}" "${spec}" ${AK_DEPENDS}
        DEPFILE "${root}/dependencies.d"
        COMMENT "Compiling ArmKit DSL ${name}"
        VERBATIM)
    add_custom_target(${name}_armkit_build DEPENDS "${header}")
    add_library(${name} INTERFACE)
    add_dependencies(${name} ${name}_armkit_build)
    target_link_libraries(${name} INTERFACE ArmKit::Runtime)
    target_include_directories(${name} INTERFACE "${root}/include")
    set_property(TARGET ${name} PROPERTY ARMKIT_BUILD_ROOT "${root}")
    set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES "${root}")
endfunction()
