# In a FOREVERVALIDATOR_PROFILE=GENERATE build: the program that runs the
# training, and the target forevervalidator-profile-train that runs it and merges
# the profile (profile_train.cmake).

add_executable(forevervalidator-profile-trainer
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/profile_training/profile_trainer.cpp")
target_link_libraries(forevervalidator-profile-trainer PRIVATE
    forevervalidator_native
    forevervalidator_core)
forevervalidator_configure_target(forevervalidator-profile-trainer)
if(WIN32)
    # What a static OpenSSL needs.
    target_link_libraries(forevervalidator-profile-trainer PRIVATE
        ws2_32 gdi32 crypt32)
endif()
if(FOREVERVALIDATOR_RELEASE_IPO_AVAILABLE)
    set_property(TARGET forevervalidator-profile-trainer PROPERTY
        INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
endif()

string(REGEX MATCH "^[0-9]+" FOREVERVALIDATOR_COMPILER_MAJOR
    "${CMAKE_CXX_COMPILER_VERSION}")
get_filename_component(FOREVERVALIDATOR_COMPILER_DIR
    "${CMAKE_CXX_COMPILER}" DIRECTORY)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(FOREVERVALIDATOR_PROFILE_KIND GNU)
    set(FOREVERVALIDATOR_PROFILE_MERGE_TOOL "")
    target_compile_definitions(forevervalidator-profile-trainer PRIVATE
        FOREVERVALIDATOR_PROFILE_RUNTIME_GCC=1)
else()
    set(FOREVERVALIDATOR_PROFILE_KIND CLANG)
    find_program(FOREVERVALIDATOR_LLVM_PROFDATA
        NAMES "llvm-profdata-${FOREVERVALIDATOR_COMPILER_MAJOR}" llvm-profdata
        HINTS "${FOREVERVALIDATOR_COMPILER_DIR}")
    set(FOREVERVALIDATOR_PROFILE_MERGE_TOOL "${FOREVERVALIDATOR_LLVM_PROFDATA}")
    target_compile_definitions(forevervalidator-profile-trainer PRIVATE
        FOREVERVALIDATOR_PROFILE_RUNTIME_CLANG=1)
endif()

add_custom_target(forevervalidator-profile-train
    COMMAND "${CMAKE_COMMAND}"
        "-DTRAINER=$<TARGET_FILE:forevervalidator-profile-trainer>"
        "-DKIND=${FOREVERVALIDATOR_PROFILE_KIND}"
        "-DMERGE_TOOL=${FOREVERVALIDATOR_PROFILE_MERGE_TOOL}"
        "-DPROFILE_DIR=${FOREVERVALIDATOR_PROFILE_PATH}"
        "-DPACKS=${FOREVERVALIDATOR_PROFILE_PACKS}"
        "-DREPLAYS=${FOREVERVALIDATOR_PROFILE_REPLAYS}"
        "-DCOUNT=${FOREVERVALIDATOR_PROFILE_COUNT}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/profile_train.cmake"
    USES_TERMINAL
    VERBATIM)
