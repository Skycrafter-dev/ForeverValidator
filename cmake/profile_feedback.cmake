# Compiler options for FOREVERVALIDATOR_PROFILE = GENERATE or USE.
# Only the order and the shape of the machine code follow the profile. The
# float arithmetic keeps its options, so results stay the same.

if(CMAKE_CONFIGURATION_TYPES)
    if(NOT "Release" IN_LIST CMAKE_CONFIGURATION_TYPES)
        message(WARNING "FOREVERVALIDATOR_PROFILE only changes Release builds")
    endif()
elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(WARNING
        "FOREVERVALIDATOR_PROFILE only changes Release builds; "
        "CMAKE_BUILD_TYPE is \"${CMAKE_BUILD_TYPE}\"")
endif()

get_filename_component(FOREVERVALIDATOR_PROFILE_PATH
    "${FOREVERVALIDATOR_PROFILE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(FOREVERVALIDATOR_PROFILE STREQUAL "GENERATE")
        set(FOREVERVALIDATOR_PROFILE_COMPILE_OPTIONS
            "-fprofile-generate"
            "-fprofile-dir=${FOREVERVALIDATOR_PROFILE_PATH}")
        set(FOREVERVALIDATOR_PROFILE_LINK_OPTIONS "-fprofile-generate")
    else()
        # GCC finds an object's counts by the object's full path.
        string(REPLACE "/" "#" FOREVERVALIDATOR_PROFILE_PREFIX
            "${CMAKE_BINARY_DIR}/")
        file(GLOB FOREVERVALIDATOR_PROFILE_ALL
            "${FOREVERVALIDATOR_PROFILE_PATH}/*.gcda")
        set(FOREVERVALIDATOR_PROFILE_FOUND FALSE)
        foreach(file IN LISTS FOREVERVALIDATOR_PROFILE_ALL)
            get_filename_component(name "${file}" NAME)
            string(FIND "${name}" "${FOREVERVALIDATOR_PROFILE_PREFIX}" at)
            if(at EQUAL 0)
                set(FOREVERVALIDATOR_PROFILE_FOUND TRUE)
                break()
            endif()
        endforeach()
        if(NOT FOREVERVALIDATOR_PROFILE_FOUND)
            message(FATAL_ERROR
                "FOREVERVALIDATOR_PROFILE is USE, but "
                "${FOREVERVALIDATOR_PROFILE_PATH} has no profile (*.gcda) of "
                "this build folder. Build here with GENERATE first and run "
                "that forevervalidator on some replays.")
        endif()
        # Threads may lose counts of each other. A file that changed since the
        # training only loses its profile, with a warning.
        set(FOREVERVALIDATOR_PROFILE_COMPILE_OPTIONS
            "-fprofile-use"
            "-fprofile-dir=${FOREVERVALIDATOR_PROFILE_PATH}"
            "-fprofile-correction"
            "-Wno-missing-profile"
            "-Wno-error=coverage-mismatch")
        set(FOREVERVALIDATOR_PROFILE_LINK_OPTIONS
            ${FOREVERVALIDATOR_PROFILE_COMPILE_OPTIONS})
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    if(FOREVERVALIDATOR_PROFILE STREQUAL "GENERATE")
        set(FOREVERVALIDATOR_PROFILE_COMPILE_OPTIONS
            "-fprofile-generate=${FOREVERVALIDATOR_PROFILE_PATH}")
        # clang-cl names the profile runtime in the objects instead.
        if(NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            set(FOREVERVALIDATOR_PROFILE_LINK_OPTIONS
                ${FOREVERVALIDATOR_PROFILE_COMPILE_OPTIONS})
        endif()
    else()
        set(FOREVERVALIDATOR_PROFILE_DATA
            "${FOREVERVALIDATOR_PROFILE_PATH}/forevervalidator.profdata")
        file(GLOB FOREVERVALIDATOR_PROFILE_ALL
            "${FOREVERVALIDATOR_PROFILE_PATH}/*.profraw")
        if(FOREVERVALIDATOR_PROFILE_ALL)
            string(REGEX MATCH "^[0-9]+" major "${CMAKE_CXX_COMPILER_VERSION}")
            get_filename_component(compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
            find_program(FOREVERVALIDATOR_LLVM_PROFDATA
                NAMES "llvm-profdata-${major}" llvm-profdata
                HINTS "${compiler_dir}")
            if(NOT FOREVERVALIDATOR_LLVM_PROFDATA)
                message(FATAL_ERROR
                    "FOREVERVALIDATOR_PROFILE is USE, but llvm-profdata, which "
                    "merges the profile, was not found; set "
                    "FOREVERVALIDATOR_LLVM_PROFDATA to its path")
            endif()
            execute_process(
                COMMAND "${FOREVERVALIDATOR_LLVM_PROFDATA}" merge
                    -o "${FOREVERVALIDATOR_PROFILE_DATA}"
                    ${FOREVERVALIDATOR_PROFILE_ALL}
                RESULT_VARIABLE merge_result
                ERROR_VARIABLE merge_error)
            if(NOT merge_result EQUAL 0)
                message(FATAL_ERROR
                    "llvm-profdata could not merge the profile in "
                    "${FOREVERVALIDATOR_PROFILE_PATH}: ${merge_error}")
            endif()
        elseif(NOT EXISTS "${FOREVERVALIDATOR_PROFILE_DATA}")
            message(FATAL_ERROR
                "FOREVERVALIDATOR_PROFILE is USE, but "
                "${FOREVERVALIDATOR_PROFILE_PATH} has no profile (*.profraw or "
                "forevervalidator.profdata). Build with GENERATE first and run "
                "that forevervalidator on some replays.")
        endif()
        set(FOREVERVALIDATOR_PROFILE_COMPILE_OPTIONS
            "-fprofile-use=${FOREVERVALIDATOR_PROFILE_DATA}"
            "-Wno-profile-instr-unprofiled"
            "-Wno-error=profile-instr-out-of-date"
            "-Wno-error=backend-plugin")
    endif()
else()
    message(FATAL_ERROR
        "FOREVERVALIDATOR_PROFILE is not supported with "
        "${CMAKE_CXX_COMPILER_ID}; use GCC, clang or clang-cl, or set it OFF")
endif()

message(STATUS
    "ForeverValidator profile feedback: ${FOREVERVALIDATOR_PROFILE}, "
    "${FOREVERVALIDATOR_PROFILE_PATH}")
