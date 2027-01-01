cmake_minimum_required(VERSION 3.21)

project(ForeverValidator VERSION 0.2.5 LANGUAGES CXX)

option(FOREVERVALIDATOR_BUILD_CLI "Build the ForeverValidator CLI"
       ${PROJECT_IS_TOP_LEVEL})
option(FOREVERVALIDATOR_BUILD_TESTS "Build ForeverValidator public tests" OFF)
option(FOREVERVALIDATOR_ENABLE_RELEASE_IPO
       "Enable interprocedural optimization (GCC LTO, Clang ThinLTO) in Release builds"
       ON)
option(FOREVERVALIDATOR_CLANG_CL_PRECISE_FP
       "clang-cl: /fp:precise without contraction, the float rules of the Linux builds, instead of /fp:strict"
       OFF)
option(FOREVERVALIDATOR_WINDOWS_TICK_CALL
       "Windows with clang or clang-cl: the functions of a tick call each other the way the other systems do, without saving ten vector registers each time"
       ON)
set(FOREVERVALIDATOR_PROFILE "OFF" CACHE STRING
    "Profile feedback in Release builds: GENERATE builds a binary that records what it runs, USE optimizes for that record")
set_property(CACHE FOREVERVALIDATOR_PROFILE PROPERTY STRINGS OFF GENERATE USE)
set(FOREVERVALIDATOR_PROFILE_DIR "${CMAKE_BINARY_DIR}/profile" CACHE PATH
    "Folder of the recorded profile")
set(FOREVERVALIDATOR_PROFILE_PACKS "" CACHE PATH
    "Packs folder of the game for the target forevervalidator-profile-train")
set(FOREVERVALIDATOR_PROFILE_REPLAYS "" CACHE STRING
    "Folders or .Replay.Gbx files to train with, ; between them")
set(FOREVERVALIDATOR_PROFILE_COUNT "12" CACHE STRING
    "Replays taken from each training folder")
option(FOREVERVALIDATOR_ENABLE_CUDA
       "Build the optional NVIDIA CUDA simulation backend" OFF)
option(FOREVERVALIDATOR_ENABLE_HIP
       "Build the optional HIP simulation backend" OFF)
option(FOREVERVALIDATOR_ENABLE_VULKAN
       "Build the portable Vulkan Compute simulation backend" ON)
set(FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_JOBS "1" CACHE STRING
    "Parallel NVCC optimization jobs per CUDA translation unit; may change code generation (1 disables)")
set(FOREVERVALIDATOR_CUDA_SEARCH_PREBUILT_OBJECT "" CACHE FILEPATH
    "Exact prebuilt cuda_search_executor object for release/CI reuse")

if(FOREVERVALIDATOR_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
            "FOREVERVALIDATOR_ENABLE_CUDA is ON, but no CUDA compiler "
            "was found")
    endif()
    enable_language(CUDA)
    include(cmake/CudaCompilerFaults.cmake)
    if(CMAKE_CUDA_SIMULATE_ID STREQUAL "MSVC")
        # cl.exe as nvcc's host compiler: the GCC builtins and attributes that
        # the card's sources spell
        add_compile_options(
            "$<$<COMPILE_LANGUAGE:CUDA>:--pre-include=${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_msvc_compat.h>")
    endif()
    find_package(CUDAToolkit REQUIRED)
    if(NOT ("${FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_JOBS}"
            MATCHES "^[1-9][0-9]*$"))
        message(FATAL_ERROR
            "FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_JOBS must be a positive "
            "integer")
    endif()
    if(NOT ("${FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_JOBS}" STREQUAL "1"))
        include(CheckCompilerFlag)
        check_compiler_flag(
            CUDA
            "--split-compile=${FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_JOBS}"
            FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_SUPPORTED)
    endif()
endif()

if(FOREVERVALIDATOR_ENABLE_HIP)
    if(CMAKE_VERSION VERSION_LESS 3.30)
        message(FATAL_ERROR "HIP requires CMake 3.30 or newer")
    endif()
    enable_language(HIP)
    find_path(FOREVERVALIDATOR_HIP_INCLUDE_DIR hip/hip_runtime.h
        HINTS "$ENV{HIP_PATH}/include" "$ENV{ROCM_PATH}/include"
        REQUIRED)
    if(CMAKE_HIP_PLATFORM STREQUAL "nvidia")
        find_package(CUDAToolkit REQUIRED)
        include(cmake/CudaCompilerFaults.cmake)
    else()
        # AMD: every kernel gets a scratch size its waves may run with, right
        # after its file is compiled (some sizes reset the display's driver).
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        string(APPEND CMAKE_HIP_COMPILE_OBJECT
            ";\"${Python3_EXECUTABLE}\" \"${CMAKE_CURRENT_SOURCE_DIR}/tools/hip_scratch_sizes.py\" <OBJECT>")
    endif()
endif()

if(FOREVERVALIDATOR_ENABLE_VULKAN)
    find_package(Vulkan 1.2 REQUIRED)
endif()

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(ZLIB REQUIRED)

set(FOREVERVALIDATOR_RELEASE_IPO_AVAILABLE OFF)
if(FOREVERVALIDATOR_ENABLE_RELEASE_IPO AND
   CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    # Clang's objects are bitcode then: whatever links the library needs a
    # linker that reads it (lld-link for clang-cl). The check links a program.
    include(CheckIPOSupported)
    check_ipo_supported(
        RESULT FOREVERVALIDATOR_RELEASE_IPO_AVAILABLE
        OUTPUT FOREVERVALIDATOR_RELEASE_IPO_ERROR
        LANGUAGES CXX)
    if(NOT FOREVERVALIDATOR_RELEASE_IPO_AVAILABLE)
        message(WARNING
            "Release IPO is unavailable; using the portable non-IPO "
            "build: ${FOREVERVALIDATOR_RELEASE_IPO_ERROR}")
    endif()
elseif(FOREVERVALIDATOR_ENABLE_RELEASE_IPO)
    message(STATUS
        "Release IPO is enabled only for GCC and Clang; using the portable "
        "non-IPO build")
endif()

set(FOREVERVALIDATOR_PROFILE_COMPILE_OPTIONS "")
set(FOREVERVALIDATOR_PROFILE_LINK_OPTIONS "")
if(FOREVERVALIDATOR_PROFILE STREQUAL "GENERATE" OR
   FOREVERVALIDATOR_PROFILE STREQUAL "USE")
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/profile_feedback.cmake")
elseif(FOREVERVALIDATOR_PROFILE)
    message(FATAL_ERROR
        "FOREVERVALIDATOR_PROFILE must be OFF, GENERATE or USE, not "
        "\"${FOREVERVALIDATOR_PROFILE}\"")
endif()

file(GLOB_RECURSE FOREVERVALIDATOR_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/format/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/validation/api/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/validation/evaluation/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/validation/planning/*.cpp")
list(FILTER FOREVERVALIDATOR_CORE_SOURCES EXCLUDE REGEX
    "/simulation/backends/cuda/cuda_driver_shim\.cpp$")
list(FILTER FOREVERVALIDATOR_CORE_SOURCES EXCLUDE REGEX
    "/simulation/backends/hip/.*\.cpp$")
file(GLOB_RECURSE FOREVERVALIDATOR_JSON_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/validation/serialization/*.cpp")
file(GLOB_RECURSE FOREVERVALIDATOR_NATIVE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/native/*.cpp")
file(GLOB_RECURSE FOREVERVALIDATOR_CLI_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/app/cli/*.cpp")

function(forevervalidator_configure_target target)
    target_compile_features(${target} PUBLIC cxx_std_17)
    target_compile_definitions(${target} PRIVATE
        NOMINMAX
        OPENSSL_SUPPRESS_DEPRECATED)
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" OR MSVC)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
            "$<$<COMPILE_LANGUAGE:CXX>:/wd4996>")
        if(FOREVERVALIDATOR_CLANG_CL_PRECISE_FP AND
           CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:/fp:precise>"
                "$<$<COMPILE_LANGUAGE:CXX>:/clang:-ffp-contract=off>")
        else()
            target_compile_options(${target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:/fp:strict>")
        endif()
    else()
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-Wall>"
            "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
            "$<$<COMPILE_LANGUAGE:CXX>:-Wno-deprecated-declarations>"
            "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>"
            "$<$<COMPILE_LANGUAGE:CXX>:-frandom-seed=forevervalidator>"
            "$<$<COMPILE_LANGUAGE:CXX>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.>")
    endif()
    foreach(option IN LISTS FOREVERVALIDATOR_PROFILE_COMPILE_OPTIONS)
        target_compile_options(${target} PRIVATE
            "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:${option}>")
    endforeach()
    # Whatever links the libraries needs these too.
    foreach(option IN LISTS FOREVERVALIDATOR_PROFILE_LINK_OPTIONS)
        target_link_options(${target} PUBLIC
            "$<$<CONFIG:Release>:${option}>")
    endforeach()
endfunction()

add_library(forevervalidator_core STATIC ${FOREVERVALIDATOR_CORE_SOURCES})
add_library(ForeverValidator::core ALIAS forevervalidator_core)
target_include_directories(forevervalidator_core
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(forevervalidator_core
    PUBLIC OpenSSL::Crypto ZLIB::ZLIB)
forevervalidator_configure_target(forevervalidator_core)
if(WIN32 AND NOT FOREVERVALIDATOR_WINDOWS_TICK_CALL)
    # Whatever includes the internal headers has to call the same way.
    target_compile_definitions(forevervalidator_core PUBLIC
        FOREVERVALIDATOR_NO_WINDOWS_TICK_CALL)
endif()
target_sources(forevervalidator_core PRIVATE
    src/simulation/backends/hip/generated/hip_backend.cpp)
if(FOREVERVALIDATOR_ENABLE_HIP)
    file(GLOB FOREVERVALIDATOR_HIP_DEVICE_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/hip/generated/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/hip/generated/core/*.cu")
    if(NOT FOREVERVALIDATOR_BUILD_TESTS)
        # (kernels for single steps of the physics, which only the tests run)
        list(FILTER FOREVERVALIDATOR_HIP_DEVICE_SOURCES EXCLUDE REGEX
            "/hip_(arithmetic|dynamics|collision|physics_step|race|vehicle_prefix|vehicle_force)_certification[.]cu$")
    endif()
    file(GLOB FOREVERVALIDATOR_HIP_HOST_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/hip/generated/*.cpp")
    list(REMOVE_ITEM FOREVERVALIDATOR_HIP_HOST_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/hip/generated/hip_backend.cpp")
    set_source_files_properties(${FOREVERVALIDATOR_HIP_DEVICE_SOURCES}
        PROPERTIES LANGUAGE HIP)
    set_source_files_properties(src/simulation/backends/hip/hip_device_choice.cu
        PROPERTIES LANGUAGE HIP)
    target_sources(forevervalidator_core PRIVATE
        ${FOREVERVALIDATOR_HIP_DEVICE_SOURCES}
        ${FOREVERVALIDATOR_HIP_HOST_SOURCES}
        src/simulation/backends/hip/hip_device_choice.cu
        src/simulation/backends/hip/hip_state_bridge.cpp)
    target_include_directories(forevervalidator_core PRIVATE
        "${FOREVERVALIDATOR_HIP_INCLUDE_DIR}")
    target_compile_definitions(forevervalidator_core PUBLIC
        FOREVERVALIDATOR_HAS_HIP=1)
    if(CMAKE_HIP_PLATFORM STREQUAL "nvidia")
        target_compile_options(forevervalidator_core PRIVATE
            "$<$<COMPILE_LANGUAGE:HIP>:--expt-relaxed-constexpr>"
            "$<$<COMPILE_LANGUAGE:HIP>:--fmad=false>"
            "$<$<COMPILE_LANGUAGE:HIP>:--prec-div=true>"
            "$<$<COMPILE_LANGUAGE:HIP>:--prec-sqrt=true>"
            "$<$<COMPILE_LANGUAGE:HIP>:--ftz=false>")
        target_compile_definitions(forevervalidator_core PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_NVIDIA__=1>")
        target_link_libraries(forevervalidator_core PUBLIC CUDA::cudart)
        if(NOT FOREVERVALIDATOR_ENABLE_CUDA)
            target_sources(forevervalidator_core PRIVATE
                src/simulation/backends/cuda/cuda_driver_shim.cpp)
        endif()
    else()
        target_compile_definitions(forevervalidator_core PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>")
        target_compile_options(forevervalidator_core PRIVATE
            "$<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>"
            "$<$<COMPILE_LANGUAGE:HIP>:-fno-fast-math>")
    endif()
else()
    target_compile_definitions(forevervalidator_core PUBLIC
        FOREVERVALIDATOR_HAS_HIP=0)
endif()
if(FOREVERVALIDATOR_ENABLE_VULKAN)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(FOREVERVALIDATOR_VULKAN_TIMELINE_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_timeline.spv")
    set(FOREVERVALIDATOR_VULKAN_TIMELINE_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_timeline_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_FINISH_REFINEMENT_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_finish_refinement.spv")
    set(FOREVERVALIDATOR_VULKAN_FINISH_REFINEMENT_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_finish_refinement_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_FINISH_PROBE_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_finish_probe.spv")
    set(FOREVERVALIDATOR_VULKAN_FINISH_PROBE_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_finish_probe_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_GENERATE_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_generate.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_GENERATE_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_generate_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_INITIALIZE_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_initialize.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_INITIALIZE_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_initialize_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PREPARE_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_prepare.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PREPARE_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_prepare_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_physics.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_physics_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_physics_steady_velocity_water.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_physics_steady_velocity_water_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_FORCE_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_physics_steady_velocity_water_force.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_FORCE_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_physics_steady_velocity_water_force_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_DETECT_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_physics_steady_velocity_water_detect.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_DETECT_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_physics_steady_velocity_water_detect_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_RESPOND_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_physics_steady_velocity_water_respond.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_RESPOND_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_physics_steady_velocity_water_respond_spirv.h")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_EVALUATE_SPIRV
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/vulkan/vulkan_search_evaluate.spv")
    set(FOREVERVALIDATOR_VULKAN_SEARCH_EVALUATE_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/forevervalidator_vulkan_search_evaluate_spirv.h")
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_TIMELINE_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_TIMELINE_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_TIMELINE_HEADER}"
                --symbol ForeverValidatorVulkanTimelineSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_TIMELINE_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_FINISH_REFINEMENT_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_FINISH_REFINEMENT_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_FINISH_REFINEMENT_HEADER}"
                --symbol ForeverValidatorVulkanFinishRefinementSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_FINISH_REFINEMENT_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_FINISH_PROBE_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_FINISH_PROBE_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_FINISH_PROBE_HEADER}"
                --symbol ForeverValidatorVulkanFinishProbeSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_FINISH_PROBE_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_SEARCH_GENERATE_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_SEARCH_GENERATE_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_SEARCH_GENERATE_HEADER}"
                --symbol ForeverValidatorVulkanSearchGenerateSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_SEARCH_GENERATE_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_SEARCH_INITIALIZE_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_SEARCH_INITIALIZE_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_SEARCH_INITIALIZE_HEADER}"
                --symbol ForeverValidatorVulkanSearchInitializeSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_SEARCH_INITIALIZE_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_SEARCH_PREPARE_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_SEARCH_PREPARE_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_SEARCH_PREPARE_HEADER}"
                --symbol ForeverValidatorVulkanSearchPrepareSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PREPARE_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_SEARCH_EVALUATE_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_SEARCH_EVALUATE_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_SEARCH_EVALUATE_HEADER}"
                --symbol ForeverValidatorVulkanSearchEvaluateSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_SEARCH_EVALUATE_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_HEADER}"
                --symbol ForeverValidatorVulkanSearchPhysicsSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_HEADER}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                --input "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_SPIRV}"
                --output "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_HEADER}"
                --symbol ForeverValidatorVulkanSearchPhysicsSteadyVelocityWaterSpirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_SPIRV}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
        VERBATIM)
    foreach(PHASE IN ITEMS FORCE DETECT RESPOND)
        add_custom_command(
            OUTPUT "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_${PHASE}_HEADER}"
            COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                    --input "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_${PHASE}_SPIRV}"
                    --output "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_${PHASE}_HEADER}"
                    --symbol "ForeverValidatorVulkanSearchPhysicsSteadyVelocityWater${PHASE}Spirv"
            DEPENDS
                    "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_${PHASE}_SPIRV}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
            VERBATIM)
    endforeach()
    add_custom_target(forevervalidator_vulkan_timeline_spirv
        DEPENDS
                "${FOREVERVALIDATOR_VULKAN_TIMELINE_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_FINISH_REFINEMENT_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_FINISH_PROBE_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_GENERATE_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_INITIALIZE_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PREPARE_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_FORCE_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_DETECT_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_PHYSICS_STEADY_VELOCITY_WATER_RESPOND_HEADER}"
                "${FOREVERVALIDATOR_VULKAN_SEARCH_EVALUATE_HEADER}")
    add_dependencies(forevervalidator_core
        forevervalidator_vulkan_timeline_spirv)
    target_include_directories(forevervalidator_core PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(forevervalidator_core PUBLIC Vulkan::Vulkan)
    target_compile_definitions(forevervalidator_core PUBLIC
        FOREVERVALIDATOR_HAS_VULKAN=1)
    message(STATUS "ForeverValidator Vulkan Compute backend enabled")
else()
    target_compile_definitions(forevervalidator_core PUBLIC
        FOREVERVALIDATOR_HAS_VULKAN=0)
    message(STATUS "ForeverValidator Vulkan Compute backend disabled")
endif()
if(FOREVERVALIDATOR_ENABLE_CUDA)
    target_sources(forevervalidator_core PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_backend.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_stunt_certification.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_scene_storage.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_driver_shim.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_timeline_executor.cu")
    # Kernels for single steps of the physics, which only the tests run.
    if(FOREVERVALIDATOR_BUILD_TESTS)
        target_sources(forevervalidator_core PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_arithmetic_certification.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_dynamics_certification.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_collision_certification.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_physics_step_certification.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_race_certification.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_vehicle_prefix_certification.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_vehicle_force_certification.cu")
        target_compile_definitions(forevervalidator_core PRIVATE
            FOREVERVALIDATOR_GPU_CERTIFICATION=1)
    endif()
    if(FOREVERVALIDATOR_CUDA_SEARCH_PREBUILT_OBJECT)
        if(NOT EXISTS "${FOREVERVALIDATOR_CUDA_SEARCH_PREBUILT_OBJECT}")
            message(FATAL_ERROR
                "FOREVERVALIDATOR_CUDA_SEARCH_PREBUILT_OBJECT does not exist: "
                "${FOREVERVALIDATOR_CUDA_SEARCH_PREBUILT_OBJECT}")
        endif()
        set_source_files_properties(
            "${FOREVERVALIDATOR_CUDA_SEARCH_PREBUILT_OBJECT}"
            PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
        target_sources(forevervalidator_core PRIVATE
            "${FOREVERVALIDATOR_CUDA_SEARCH_PREBUILT_OBJECT}")
        message(STATUS
            "ForeverValidator using prebuilt CUDA search object: "
            "${FOREVERVALIDATOR_CUDA_SEARCH_PREBUILT_OBJECT}")
    else()
        target_sources(forevervalidator_core PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_search_executor.cu")
    endif()
    target_sources(forevervalidator_core PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_search_batch.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_search_candidates.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_search_winner.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_search_simulation.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_search_simulation_stadium.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_search_simulation_stunts.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_core_launches.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_table.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_wide.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_judged.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_judged_table.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_judged_cars.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_judged_cars_table.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_wide_table.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_cars.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_finish.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_finish_table.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_clips.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_cars_table.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_clips_table.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_scripts_plain_table.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_scripts.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/core/cuda_search_core_scripts_plain.cu")
    target_link_libraries(forevervalidator_core PUBLIC CUDA::cudart)
    target_compile_definitions(forevervalidator_core PUBLIC
        FOREVERVALIDATOR_HAS_CUDA=1)
    target_compile_options(forevervalidator_core PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--prec-sqrt=true>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>")
    if(FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_SUPPORTED AND
       NOT ("${FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_JOBS}" STREQUAL "1"))
        target_compile_options(forevervalidator_core PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--split-compile=${FOREVERVALIDATOR_CUDA_SPLIT_COMPILE_JOBS}>")
    endif()
    set_target_properties(forevervalidator_core PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
        CUDA_SEPARABLE_COMPILATION OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
            set_property(TARGET forevervalidator_core PROPERTY
                CUDA_ARCHITECTURES native)
        else()
            set_property(TARGET forevervalidator_core PROPERTY
                CUDA_ARCHITECTURES "75-real;80-real;86")
        endif()
    endif()
    # (its kernel for the other cars; the other two have files of their own)
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/cuda_search_simulation.cu"
        PROPERTIES COMPILE_DEFINITIONS FOREVERVALIDATOR_SIMULATION_PART=1)
    # Kernels that are compiled separately: the ones for maps with scripts and
    # those of finish times. The kernels of a file then share the functions that
    # they call; otherwise ptxas copies them for each kernel, which takes it up to ten times
    # as long and more than 4 GB. The shared code may not use more registers than
    # the launch bounds leave a search kernel: 96 on sm_120. A library for each
    # file, device-linked by itself: they have functions of the same names. Each
    # call adds to the stack, whose largest need of any kernel the card sets aside
    # for every thread: compare it (cuobjdump -elf, MIN_STACK_SIZE) before a file
    # comes in here. The kernels of cuda_search_simulation.cu went from 10.4 to
    # 15.5 KB and are out again.
    foreach(kernels
            cuda_search_scripts
            cuda_timeline_scripts
            cuda_search_finish)
        set(library forevervalidator_${kernels})
        add_library(${library} STATIC
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/cuda/${kernels}.cu")
        target_include_directories(${library} PRIVATE
            "$<TARGET_PROPERTY:forevervalidator_core,INCLUDE_DIRECTORIES>")
        target_compile_definitions(${library} PRIVATE
            "$<TARGET_PROPERTY:forevervalidator_core,COMPILE_DEFINITIONS>")
        target_compile_options(${library} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>"
            "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
            "$<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true>"
            "$<$<COMPILE_LANGUAGE:CUDA>:--prec-sqrt=true>"
            "$<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-maxrregcount=96>")
        set_target_properties(${library} PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_EXTENSIONS OFF
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        # Position-independent as forevervalidator_core is: both follow
        # CMAKE_POSITION_INDEPENDENT_CODE (the property takes no generator
        # expression, so a shared module could not link this library).
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            get_target_property(architectures forevervalidator_core
                CUDA_ARCHITECTURES)
            set_property(TARGET ${library} PROPERTY
                CUDA_ARCHITECTURES "${architectures}")
        endif()
        target_link_libraries(${library} PUBLIC CUDA::cudart)
        target_link_libraries(forevervalidator_core PUBLIC ${library})
    endforeach()
    message(STATUS "ForeverValidator CUDA backend enabled")
else()
    message(STATUS
        "ForeverValidator CUDA backend disabled "
        "(set FOREVERVALIDATOR_ENABLE_CUDA=ON to enable)")
endif()

if(FOREVERVALIDATOR_RELEASE_IPO_AVAILABLE)
    set_property(TARGET forevervalidator_core PROPERTY
        INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    if(MSVC)
        # Only the C++ files use it: the graphics card files compile as without.
        target_compile_definitions(forevervalidator_core PRIVATE
            "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:FOREVERVALIDATOR_RELEASE_IPO_BUILD=1>")
    else()
        target_compile_definitions(forevervalidator_core PRIVATE
            "$<$<CONFIG:Release>:FOREVERVALIDATOR_RELEASE_IPO_BUILD=1>")
    endif()
    # Keep Reference routing and its observable mesh boundary as ordinary
    # externally visible code while the OptimizedCpu hot graph is optimized across files.
    set_source_files_properties(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/backends/reference/reference_backend.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/physics/geometry/mesh_collision_queries.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/runtime/replay_simulation_runtime.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation/runtime/replay_simulation_session.cpp"
        PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Release>:-fno-lto>")
endif()

add_library(forevervalidator_json STATIC ${FOREVERVALIDATOR_JSON_SOURCES})
add_library(ForeverValidator::json ALIAS forevervalidator_json)
target_include_directories(forevervalidator_json
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(forevervalidator_json PUBLIC forevervalidator_core)
forevervalidator_configure_target(forevervalidator_json)

add_library(forevervalidator_native STATIC ${FOREVERVALIDATOR_NATIVE_SOURCES})
add_library(ForeverValidator::native ALIAS forevervalidator_native)
target_include_directories(forevervalidator_native
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(forevervalidator_native PUBLIC forevervalidator_core)
if(WIN32)
    # Where the player's documents are.
    target_link_libraries(forevervalidator_native PUBLIC shell32 ole32)
endif()
forevervalidator_configure_target(forevervalidator_native)

if(FOREVERVALIDATOR_BUILD_CLI)
    add_executable(forevervalidator ${FOREVERVALIDATOR_CLI_SOURCES})
    target_include_directories(forevervalidator PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(forevervalidator PRIVATE
        forevervalidator_native
        forevervalidator_json
        forevervalidator_core)
    if(WIN32)
        target_link_libraries(forevervalidator PRIVATE
            ws2_32
            gdi32
            crypt32)
    endif()
    if(MINGW)
        target_link_options(forevervalidator PRIVATE
            -static
            -Wl,--no-insert-timestamp)
    endif()
    forevervalidator_configure_target(forevervalidator)
    if(FOREVERVALIDATOR_RELEASE_IPO_AVAILABLE)
        set_property(TARGET forevervalidator PROPERTY
            INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
endif()

if(FOREVERVALIDATOR_PROFILE STREQUAL "GENERATE")
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/profile_training_target.cmake")
endif()

option(FOREVERVALIDATOR_BUILD_SEARCH_BENCH
       "Build forevervalidator-search-bench: the speed of the optimized CPU as a search uses it" OFF)
if(FOREVERVALIDATOR_BUILD_SEARCH_BENCH)
    find_package(Threads REQUIRED)
    add_executable(forevervalidator-search-bench
        tools/search_bench/search_bench.cpp)
    target_link_libraries(forevervalidator-search-bench PRIVATE
        forevervalidator_native
        forevervalidator_core
        Threads::Threads)
    if(WIN32)
        # What a static OpenSSL needs.
        target_link_libraries(forevervalidator-search-bench PRIVATE
            ws2_32 gdi32 crypt32)
    endif()
    if(MINGW)
        target_link_options(forevervalidator-search-bench PRIVATE -static)
    endif()
    forevervalidator_configure_target(forevervalidator-search-bench)
    if(FOREVERVALIDATOR_RELEASE_IPO_AVAILABLE)
        set_property(TARGET forevervalidator-search-bench PROPERTY
            INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
endif()

option(FOREVERVALIDATOR_BUILD_CPU_MATRIX
       "Build forevervalidator-cpu-matrix: the optimized CPU against stored Reference results, and its speed, per map" OFF)
if(FOREVERVALIDATOR_BUILD_CPU_MATRIX)
    add_executable(forevervalidator-cpu-matrix
        tools/search_bench/cpu_matrix.cpp)
    target_link_libraries(forevervalidator-cpu-matrix PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-cpu-matrix)
    if(FOREVERVALIDATOR_RELEASE_IPO_AVAILABLE)
        set_property(TARGET forevervalidator-cpu-matrix PROPERTY
            INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    endif()
endif()

option(FOREVERVALIDATOR_BUILD_SEARCH_MATRIX
       "Build forevervalidator-search-matrix: the speed and the results of every kind of search on one engine" OFF)
set(FOREVERVALIDATOR_SEARCH_MATRIX_FOREVERTAS "" CACHE PATH
    "A ForeverTAS checkout, for forevervalidator-search-matrix's distance around walls (its table is built there)")
if(FOREVERVALIDATOR_BUILD_SEARCH_MATRIX)
    find_package(Threads REQUIRED)
    add_executable(forevervalidator-search-matrix
        tools/search_matrix/search_matrix.cpp)
    target_link_libraries(forevervalidator-search-matrix PRIVATE
        forevervalidator_native
        forevervalidator_core
        Threads::Threads)
    if(FOREVERVALIDATOR_SEARCH_MATRIX_FOREVERTAS)
        target_sources(forevervalidator-search-matrix PRIVATE
            "${FOREVERVALIDATOR_SEARCH_MATRIX_FOREVERTAS}/src/evaluators/around_walls_distance.cpp")
        target_include_directories(forevervalidator-search-matrix PRIVATE
            "${FOREVERVALIDATOR_SEARCH_MATRIX_FOREVERTAS}/src")
        target_compile_definitions(forevervalidator-search-matrix PRIVATE
            FOREVERVALIDATOR_SEARCH_MATRIX_AROUND_WALLS=1)
    endif()
    if(WIN32)
        target_link_libraries(forevervalidator-search-matrix PRIVATE
            ws2_32 gdi32 crypt32)
    endif()
    forevervalidator_configure_target(forevervalidator-search-matrix)
endif()

if(FOREVERVALIDATOR_BUILD_TESTS)
    enable_testing()

    if(FOREVERVALIDATOR_ENABLE_HIP)
        # Several tests read headers from inside the library that hold HIP's
        # own types.
        target_include_directories(forevervalidator_core INTERFACE
            "$<BUILD_INTERFACE:${FOREVERVALIDATOR_HIP_INCLUDE_DIR}>")
        if(CMAKE_HIP_PLATFORM STREQUAL "nvidia")
            target_compile_definitions(forevervalidator_core INTERFACE
                "$<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_NVIDIA__=1>>")
        else()
            target_compile_definitions(forevervalidator_core INTERFACE
                "$<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>>")
        endif()
    endif()

    add_executable(forevervalidator-custom-volume-tests tests/cuda_custom_volume_tests.cpp)
    target_include_directories(forevervalidator-custom-volume-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    forevervalidator_configure_target(forevervalidator-custom-volume-tests)
    add_test(NAME forevervalidator-custom-volume COMMAND forevervalidator-custom-volume-tests)

    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME forevervalidator-hip-scratch-sizes COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_scratch_sizes_tests.py")

    add_executable(forevervalidator-search-event-capacity-tests
        tests/search_event_capacity_tests.cpp)
    add_executable(forevervalidator-search-segments-tests
        tests/cuda_search_segments_tests.cpp)
    target_include_directories(forevervalidator-search-segments-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    forevervalidator_configure_target(forevervalidator-search-segments-tests)
    add_test(NAME forevervalidator-search-segments
             COMMAND forevervalidator-search-segments-tests)
    target_include_directories(forevervalidator-search-event-capacity-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    forevervalidator_configure_target(forevervalidator-search-event-capacity-tests)
    add_test(NAME forevervalidator-search-event-capacity
             COMMAND forevervalidator-search-event-capacity-tests)

    add_executable(forevervalidator-race-camera-tests
        tests/race_camera_tests.cpp)
    target_include_directories(forevervalidator-race-camera-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-race-camera-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-race-camera-tests)
    add_test(NAME forevervalidator-race-camera
             COMMAND forevervalidator-race-camera-tests)

    add_executable(forevervalidator-native-race-camera-tests
        tests/native_race_camera_tests.cpp)
    target_include_directories(forevervalidator-native-race-camera-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_compile_definitions(forevervalidator-native-race-camera-tests PRIVATE
        NATIVE_CAMERA_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/data/camera/ordinary-race.bin")
    target_link_libraries(forevervalidator-native-race-camera-tests PRIVATE forevervalidator_native)
    forevervalidator_configure_target(forevervalidator-native-race-camera-tests)
    add_test(NAME forevervalidator-native-race-camera
             COMMAND forevervalidator-native-race-camera-tests)

    add_executable(forevervalidator-pack-image-tests tests/installed_pack_image_tests.cpp)
    target_include_directories(forevervalidator-pack-image-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-pack-image-tests PRIVATE forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-pack-image-tests)
    add_test(NAME forevervalidator-pack-image COMMAND forevervalidator-pack-image-tests)
    add_test(NAME forevervalidator-pack-image-installed COMMAND forevervalidator-pack-image-tests installed)
    set_tests_properties(forevervalidator-pack-image-installed PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(forevervalidator-race-camera-pack-tests
        tests/race_camera_pack_tests.cpp)
    target_include_directories(forevervalidator-race-camera-pack-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-race-camera-pack-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-race-camera-pack-tests)
    add_test(NAME forevervalidator-race-camera-pack
             COMMAND forevervalidator-race-camera-pack-tests)

    find_package(Threads REQUIRED)
    add_executable(forevervalidator-pack-sharing-tests tests/installed_pack_sharing_tests.cpp)
    target_include_directories(forevervalidator-pack-sharing-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-pack-sharing-tests PRIVATE forevervalidator_core Threads::Threads)
    forevervalidator_configure_target(forevervalidator-pack-sharing-tests)
    add_test(NAME forevervalidator-pack-sharing COMMAND forevervalidator-pack-sharing-tests)

    add_executable(forevervalidator-terrain-modifier-material-tests tests/terrain_modifier_material_tests.cpp)
    target_include_directories(forevervalidator-terrain-modifier-material-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-terrain-modifier-material-tests PRIVATE forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-terrain-modifier-material-tests)
    add_test(NAME forevervalidator-terrain-modifier-material COMMAND forevervalidator-terrain-modifier-material-tests)
    set_tests_properties(forevervalidator-terrain-modifier-material PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(forevervalidator-pack-folder-name-tests tests/installed_pack_folder_name_tests.cpp)
    target_include_directories(forevervalidator-pack-folder-name-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-pack-folder-name-tests PRIVATE forevervalidator_native)
    forevervalidator_configure_target(forevervalidator-pack-folder-name-tests)
    add_test(NAME forevervalidator-pack-folder-name COMMAND forevervalidator-pack-folder-name-tests)

    add_executable(forevervalidator-pack-provider-isolation-tests tests/installed_pack_provider_isolation_tests.cpp)
    target_link_libraries(forevervalidator-pack-provider-isolation-tests PRIVATE forevervalidator_native)
    forevervalidator_configure_target(forevervalidator-pack-provider-isolation-tests)
    add_test(NAME forevervalidator-pack-provider-isolation COMMAND forevervalidator-pack-provider-isolation-tests)
    set_tests_properties(forevervalidator-pack-provider-isolation PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(forevervalidator-custom-block-tests
        tests/custom_block_tests.cpp)
    target_link_libraries(forevervalidator-custom-block-tests PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-custom-block-tests)
    target_include_directories(forevervalidator-custom-block-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-custom-blocks
             COMMAND forevervalidator-custom-block-tests)

    add_executable(forevervalidator-tmunlimiter-map-version-tests
        tests/tmunlimiter_map_version_tests.cpp)
    target_link_libraries(forevervalidator-tmunlimiter-map-version-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-tmunlimiter-map-version-tests)
    target_include_directories(forevervalidator-tmunlimiter-map-version-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-tmunlimiter-map-version
             COMMAND forevervalidator-tmunlimiter-map-version-tests)

    add_executable(forevervalidator-race-clip-plan-tests
        tests/race_clip_plan_tests.cpp)
    target_link_libraries(forevervalidator-race-clip-plan-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-race-clip-plan-tests)
    target_include_directories(forevervalidator-race-clip-plan-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-race-clip-plan
             COMMAND forevervalidator-race-clip-plan-tests)

    add_executable(forevervalidator-cuda-exact-math-pair-tests
        tests/cuda_exact_math_pair_tests.cpp)
    forevervalidator_configure_target(forevervalidator-cuda-exact-math-pair-tests)
    target_include_directories(forevervalidator-cuda-exact-math-pair-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-cuda-exact-math-pair
             COMMAND forevervalidator-cuda-exact-math-pair-tests)

    add_executable(forevervalidator-search-angle-tests
        tests/search_angle_tests.cpp)
    forevervalidator_configure_target(forevervalidator-search-angle-tests)
    target_include_directories(forevervalidator-search-angle-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME forevervalidator-search-angle
             COMMAND forevervalidator-search-angle-tests)

    add_executable(forevervalidator-thin-triangle-contact-tests
        tests/thin_triangle_contact_tests.cpp)
    target_link_libraries(forevervalidator-thin-triangle-contact-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-thin-triangle-contact-tests)
    target_include_directories(forevervalidator-thin-triangle-contact-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-thin-triangle-contact
             COMMAND forevervalidator-thin-triangle-contact-tests)

    add_executable(forevervalidator-tmunlimiter-motion-tests
        tests/tmunlimiter_motion_tests.cpp)
    target_link_libraries(forevervalidator-tmunlimiter-motion-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-tmunlimiter-motion-tests)
    target_include_directories(forevervalidator-tmunlimiter-motion-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-tmunlimiter-motion
             COMMAND forevervalidator-tmunlimiter-motion-tests)

    add_executable(forevervalidator-recorded-replay-tests
        tests/recorded_replay_tests.cpp)
    target_link_libraries(forevervalidator-recorded-replay-tests PRIVATE
        forevervalidator_json
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-recorded-replay-tests)
    target_include_directories(forevervalidator-recorded-replay-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    set(recorded_gpu_parts)
    if(FOREVERVALIDATOR_ENABLE_CUDA)
        list(APPEND recorded_gpu_parts cuda-finish)
    endif()
    if(FOREVERVALIDATOR_ENABLE_HIP)
        list(APPEND recorded_gpu_parts hip-finish)
    endif()
    # (a replay or a piece of one each, as many as the test has: another number
    # is an error)
    foreach(replay RANGE 1 79)
        if(FOREVERVALIDATOR_ENABLE_CUDA)
            list(APPEND recorded_gpu_parts cuda-${replay}/79)
        endif()
        if(FOREVERVALIDATOR_ENABLE_HIP)
            list(APPEND recorded_gpu_parts hip-${replay}/79)
        endif()
    endforeach()
    foreach(part reference-1 reference-2 reference-3 reference-4
                 reference-5 reference-6 reference-7 reference-8
                 reference-9 reference-10 reference-11 reference-12
                 optimized-cpu-1 optimized-cpu-2 optimized-cpu-3 optimized-cpu-4
                 optimized-cpu-5 optimized-cpu-6 optimized-cpu-7 optimized-cpu-8
                 optimized-cpu-9 optimized-cpu-10 optimized-cpu-11 optimized-cpu-12
                 sandbox-1 sandbox-2 sandbox-3 sandbox-4
                 sandbox-5 sandbox-6 sandbox-7 sandbox-8
                 sandbox-9 sandbox-10 sandbox-11 sandbox-12
                 sandbox-13 sandbox-14 sandbox-15 sandbox-16
                 sandbox-17 sandbox-18 sandbox-19 sandbox-20
                 sandbox-21 sandbox-22 sandbox-23 sandbox-24
                 maps-1 maps-2 maps-3 invalid
                 ${recorded_gpu_parts})
        string(REGEX REPLACE "/.*" "" name ${part})
        add_test(NAME forevervalidator-recorded-replay-${name}
                 COMMAND forevervalidator-recorded-replay-tests
                         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays" ${part})
        set_tests_properties(forevervalidator-recorded-replay-${name} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    add_executable(forevervalidator-script-digest-tests
        tests/script_digest_tests.cpp)
    target_link_libraries(forevervalidator-script-digest-tests PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-script-digest-tests)
    target_include_directories(forevervalidator-script-digest-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-script-digest
             COMMAND forevervalidator-script-digest-tests)

    add_executable(forevervalidator-script-car-growth-tests
        tests/script_car_growth_tests.cpp)
    target_link_libraries(forevervalidator-script-car-growth-tests PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-script-car-growth-tests)
    target_include_directories(forevervalidator-script-car-growth-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-script-car-growth
             COMMAND forevervalidator-script-car-growth-tests
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays")
    set_tests_properties(forevervalidator-script-car-growth PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(forevervalidator-speed-cap-burnout-tests
        tests/speed_cap_burnout_tests.cpp)
    target_link_libraries(forevervalidator-speed-cap-burnout-tests PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-speed-cap-burnout-tests)
    target_include_directories(forevervalidator-speed-cap-burnout-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-speed-cap-burnout
             COMMAND forevervalidator-speed-cap-burnout-tests
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays/recorded-countdown.Replay.Gbx")
    set_tests_properties(forevervalidator-speed-cap-burnout PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(forevervalidator-sandbox-copies-tests
        tests/sandbox_copies_tests.cpp)
    target_link_libraries(forevervalidator-sandbox-copies-tests PRIVATE
        forevervalidator_native
        forevervalidator_core
        Threads::Threads)
    forevervalidator_configure_target(forevervalidator-sandbox-copies-tests)
    target_include_directories(forevervalidator-sandbox-copies-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-sandbox-copies
             COMMAND forevervalidator-sandbox-copies-tests
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays")
    set_tests_properties(forevervalidator-sandbox-copies PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(forevervalidator-many-ticks-tests
        tests/many_ticks_tests.cpp)
    target_link_libraries(forevervalidator-many-ticks-tests PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-many-ticks-tests)
    target_include_directories(forevervalidator-many-ticks-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    foreach(replay recorded-countdown reloaded-state stunts-late-finish)
        add_test(NAME forevervalidator-many-ticks-${replay}
                 COMMAND forevervalidator-many-ticks-tests
                         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays/${replay}.Replay.Gbx")
        set_tests_properties(forevervalidator-many-ticks-${replay} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    add_executable(forevervalidator-contact-checks-tests
        tests/contact_checks_tests.cpp)
    target_link_libraries(forevervalidator-contact-checks-tests PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-contact-checks-tests)
    foreach(replay recorded-countdown tmunlimiter-20-other-car tmunlimiter-20-car-size tmunlimiter-11-clips tmunlimiter-20-moving-block)
        add_test(NAME forevervalidator-contact-checks-${replay}
                 COMMAND forevervalidator-contact-checks-tests
                         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays/${replay}.Replay.Gbx")
        set_tests_properties(forevervalidator-contact-checks-${replay} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    add_executable(forevervalidator-search-race-clips-tests
        tests/search_race_clips_tests.cpp)
    target_link_libraries(forevervalidator-search-race-clips-tests PRIVATE
        forevervalidator_native
        forevervalidator_core
        Threads::Threads)
    forevervalidator_configure_target(forevervalidator-search-race-clips-tests)
    foreach(engine cuda hip)
        # one of the test's Pieces each, so that none takes a card a minute
        foreach(part RANGE 1 53)
            add_test(NAME forevervalidator-search-race-clips-${engine}-${part}
                     COMMAND forevervalidator-search-race-clips-tests
                             "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays" ${engine} part=${part}/53)
            set_tests_properties(forevervalidator-search-race-clips-${engine}-${part} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
    endforeach()

    add_executable(forevervalidator-search-cancel-tests
        tests/search_cancel_tests.cpp)
    target_link_libraries(forevervalidator-search-cancel-tests PRIVATE
        forevervalidator_native
        forevervalidator_core
        Threads::Threads)
    forevervalidator_configure_target(forevervalidator-search-cancel-tests)
    foreach(engine cuda hip)
        foreach(part RANGE 1 9)
            add_test(NAME forevervalidator-search-cancel-${engine}-${part}
                     COMMAND forevervalidator-search-cancel-tests
                             "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays" ${engine} part=${part}/9)
            set_tests_properties(forevervalidator-search-cancel-${engine}-${part} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
    endforeach()

    add_executable(forevervalidator-condition-values-tests
        tests/condition_values_tests.cpp)
    target_link_libraries(forevervalidator-condition-values-tests PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-condition-values-tests)
    foreach(engine cuda hip)
        # one of the test's Cases each, so that none takes a card a minute
        foreach(part RANGE 1 17)
            add_test(NAME forevervalidator-condition-values-${engine}-${part}
                     COMMAND forevervalidator-condition-values-tests
                             "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays" ${engine} part=${part}/17)
            add_test(NAME forevervalidator-condition-values-${engine}-${part}-old-kernel
                     COMMAND forevervalidator-condition-values-tests
                             "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays" ${engine} part=${part}/17)
            set_tests_properties(forevervalidator-condition-values-${engine}-${part}
                                 forevervalidator-condition-values-${engine}-${part}-old-kernel
                                 PROPERTIES SKIP_RETURN_CODE 77)
            set_tests_properties(forevervalidator-condition-values-${engine}-${part}-old-kernel
                                 PROPERTIES ENVIRONMENT "FOREVERVALIDATOR_NO_SEARCH_CORE=1")
        endforeach()
    endforeach()

    add_executable(forevervalidator-map-copy-tests
        tests/map_copy_tests.cpp)
    target_link_libraries(forevervalidator-map-copy-tests PRIVATE
        forevervalidator_native
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-map-copy-tests)
    foreach(engine cuda hip)
        add_test(NAME forevervalidator-map-copy-${engine}
                 COMMAND forevervalidator-map-copy-tests
                         "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays" ${engine})
        set_tests_properties(forevervalidator-map-copy-${engine} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    add_executable(forevervalidator-concurrent-load-tests
        tests/concurrent_load_tests.cpp)
    target_link_libraries(forevervalidator-concurrent-load-tests PRIVATE
        forevervalidator_native
        forevervalidator_core
        Threads::Threads)
    forevervalidator_configure_target(forevervalidator-concurrent-load-tests)
    # (reads the game's random sequence after a load: an internal header)
    target_include_directories(forevervalidator-concurrent-load-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME forevervalidator-concurrent-load
             COMMAND forevervalidator-concurrent-load-tests
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays")
    set_tests_properties(forevervalidator-concurrent-load PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(forevervalidator-finish-time-tests
        tests/replay_finish_time_estimator_tests.cpp)
    target_include_directories(forevervalidator-finish-time-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-finish-time-tests PRIVATE
        forevervalidator_json
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-finish-time-tests)
    add_test(NAME forevervalidator-finish-time
             COMMAND forevervalidator-finish-time-tests)

    add_executable(forevervalidator-backend-routing-tests
        tests/backend_routing_tests.cpp)
    target_include_directories(forevervalidator-backend-routing-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-backend-routing-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-backend-routing-tests)
    add_test(NAME forevervalidator-backend-routing
             COMMAND forevervalidator-backend-routing-tests)

    add_executable(forevervalidator-optimized-cpu-contact-tests
        tests/optimized_cpu_contact_tests.cpp)
    target_include_directories(forevervalidator-optimized-cpu-contact-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-optimized-cpu-contact-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-optimized-cpu-contact-tests)
    # (the instruction set is chosen once for a process)
    foreach(instructions avx512 avx2 avx sse2 scalar)
        add_test(NAME forevervalidator-optimized-cpu-contacts-${instructions}
                 COMMAND forevervalidator-optimized-cpu-contact-tests)
        set_tests_properties(forevervalidator-optimized-cpu-contacts-${instructions}
            PROPERTIES ENVIRONMENT "FOREVERVALIDATOR_CPU=${instructions}")
    endforeach()

    add_executable(forevervalidator-optimized-cpu-kernel-near-search-tests
        tests/optimized_cpu_near_search_tests.cpp)
    target_include_directories(
        forevervalidator-optimized-cpu-kernel-near-search-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-optimized-cpu-kernel-near-search-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-optimized-cpu-kernel-near-search-tests)
    foreach(instructions avx512 avx2 avx sse2)
        add_test(NAME forevervalidator-optimized-cpu-near-search-${instructions}
                 COMMAND forevervalidator-optimized-cpu-kernel-near-search-tests)
        set_tests_properties(
            forevervalidator-optimized-cpu-near-search-${instructions}
            PROPERTIES ENVIRONMENT "FOREVERVALIDATOR_CPU=${instructions}")
    endforeach()

    add_executable(forevervalidator-optimized-cpu-kernel-near-scene-tests
        tests/optimized_cpu_near_scene_tests.cpp)
    target_include_directories(
        forevervalidator-optimized-cpu-kernel-near-scene-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-optimized-cpu-kernel-near-scene-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-optimized-cpu-kernel-near-scene-tests)
    foreach(instructions avx512 avx2 avx sse2)
        add_test(NAME forevervalidator-optimized-cpu-near-scene-${instructions}
                 COMMAND forevervalidator-optimized-cpu-kernel-near-scene-tests)
        set_tests_properties(
            forevervalidator-optimized-cpu-near-scene-${instructions}
            PROPERTIES ENVIRONMENT "FOREVERVALIDATOR_CPU=${instructions}")
    endforeach()

    add_executable(forevervalidator-optimized-cpu-kernel-shape-places-tests
        tests/optimized_cpu_shape_places_tests.cpp)
    target_include_directories(
        forevervalidator-optimized-cpu-kernel-shape-places-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-optimized-cpu-kernel-shape-places-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-optimized-cpu-kernel-shape-places-tests)
    add_test(NAME forevervalidator-optimized-cpu-shape-places
             COMMAND forevervalidator-optimized-cpu-kernel-shape-places-tests)

    add_executable(forevervalidator-optimized-cpu-box-edge-tests
        tests/optimized_cpu_box_edge_tests.cpp)
    target_include_directories(forevervalidator-optimized-cpu-box-edge-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-optimized-cpu-box-edge-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-optimized-cpu-box-edge-tests)
    foreach(instructions avx512 avx2 avx sse2 scalar)
        add_test(NAME forevervalidator-optimized-cpu-box-edges-${instructions}
                 COMMAND forevervalidator-optimized-cpu-box-edge-tests)
        set_tests_properties(forevervalidator-optimized-cpu-box-edges-${instructions}
            PROPERTIES ENVIRONMENT "FOREVERVALIDATOR_CPU=${instructions}")
    endforeach()

    add_executable(forevervalidator-cuda-state-layout-tests
        tests/cuda_state_layout_tests.cpp)
    target_include_directories(
        forevervalidator-cuda-state-layout-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-cuda-state-layout-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-cuda-state-layout-tests)
    add_test(NAME forevervalidator-cuda-state-layout
             COMMAND forevervalidator-cuda-state-layout-tests)

    add_executable(forevervalidator-cuda-scene-pair-corpora-tests
        tests/cuda_scene_pair_corpora_tests.cpp)
    target_include_directories(
        forevervalidator-cuda-scene-pair-corpora-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-cuda-scene-pair-corpora-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-cuda-scene-pair-corpora-tests)
    add_test(NAME forevervalidator-cuda-scene-pair-corpora
             COMMAND forevervalidator-cuda-scene-pair-corpora-tests)

    add_executable(forevervalidator-cuda-map-table-tests
        tests/cuda_map_table_tests.cpp)
    target_include_directories(
        forevervalidator-cuda-map-table-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-cuda-map-table-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-cuda-map-table-tests)
    add_test(NAME forevervalidator-cuda-map-table
             COMMAND forevervalidator-cuda-map-table-tests)

    add_executable(forevervalidator-core-way-tests
        tests/core_way_tests.cpp)
    target_include_directories(
        forevervalidator-core-way-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    forevervalidator_configure_target(
        forevervalidator-core-way-tests)
    add_test(NAME forevervalidator-core-way
             COMMAND forevervalidator-core-way-tests)

    add_executable(forevervalidator-launch-start-tests
        tests/launch_start_tests.cpp)
    target_include_directories(
        forevervalidator-launch-start-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    forevervalidator_configure_target(
        forevervalidator-launch-start-tests)
    add_test(NAME forevervalidator-launch-start
             COMMAND forevervalidator-launch-start-tests)

    add_executable(forevervalidator-ordered-search-admission-tests
        tests/ordered_search_admission_tests.cpp)
    target_include_directories(forevervalidator-ordered-search-admission-tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME forevervalidator-ordered-search-admission
        COMMAND forevervalidator-ordered-search-admission-tests)

    add_executable(forevervalidator-car-trigger-distance-tests
        tests/car_trigger_distance_tests.cpp)
    target_include_directories(forevervalidator-car-trigger-distance-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include")
    forevervalidator_configure_target(forevervalidator-car-trigger-distance-tests)
    add_test(NAME forevervalidator-car-trigger-distance
        COMMAND forevervalidator-car-trigger-distance-tests)

    add_executable(forevervalidator-replay-stunt-judge-tests
        tests/replay_stunt_judge_tests.cpp)
    target_include_directories(forevervalidator-replay-stunt-judge-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-replay-stunt-judge-tests PRIVATE
        forevervalidator_native)
    forevervalidator_configure_target(forevervalidator-replay-stunt-judge-tests)
    add_test(NAME forevervalidator-replay-stunt-judge
        COMMAND forevervalidator-replay-stunt-judge-tests)

    add_executable(forevervalidator-backend-failure-tests
        tests/backend_failure_tests.cpp)
    target_include_directories(forevervalidator-backend-failure-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-backend-failure-tests PRIVATE
        Threads::Threads)
    forevervalidator_configure_target(forevervalidator-backend-failure-tests)
    add_test(NAME forevervalidator-backend-failure
        COMMAND forevervalidator-backend-failure-tests)

    add_executable(forevervalidator-cuda-candidate-events-tests
        tests/cuda_candidate_events_tests.cpp)
    target_include_directories(
        forevervalidator-cuda-candidate-events-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    forevervalidator_configure_target(
        forevervalidator-cuda-candidate-events-tests)
    add_test(NAME forevervalidator-cuda-candidate-events
             COMMAND forevervalidator-cuda-candidate-events-tests)

    add_executable(forevervalidator-cuda-static-configuration-tests
        tests/cuda_static_configuration_tests.cpp)
    target_include_directories(
        forevervalidator-cuda-static-configuration-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-cuda-static-configuration-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-cuda-static-configuration-tests)
    add_test(NAME forevervalidator-cuda-static-configuration
             COMMAND forevervalidator-cuda-static-configuration-tests)

    if(FOREVERVALIDATOR_ENABLE_VULKAN)
        add_executable(forevervalidator-vulkan-timeline-tests
            tests/vulkan_timeline_executor_tests.cpp)
        target_include_directories(
            forevervalidator-vulkan-timeline-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-vulkan-timeline-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-vulkan-timeline-tests)
        add_test(NAME forevervalidator-vulkan-timeline
                 COMMAND forevervalidator-vulkan-timeline-tests)
    endif()

    if(FOREVERVALIDATOR_ENABLE_HIP)
        add_executable(forevervalidator-hip-arithmetic-tests
            tests/hip_arithmetic_tests.cpp)
        target_include_directories(
            forevervalidator-hip-arithmetic-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-hip-arithmetic-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-hip-arithmetic-tests)
        add_test(NAME forevervalidator-hip-arithmetic
            COMMAND forevervalidator-hip-arithmetic-tests)
        if(CMAKE_HIP_PLATFORM STREQUAL "nvidia")
            add_test(NAME forevervalidator-hip-unavailable
                COMMAND forevervalidator-hip-arithmetic-tests --unavailable)
            set_tests_properties(forevervalidator-hip-unavailable PROPERTIES
                ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")
        endif()

        # CPU only: the HIP search configuration carries the CUDA one's
        # condition, its plain-rule count included
        add_executable(forevervalidator-hip-state-bridge-tests
            tests/hip_state_bridge_tests.cpp)
        target_include_directories(
            forevervalidator-hip-state-bridge-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${FOREVERVALIDATOR_HIP_INCLUDE_DIR}")
        if(CMAKE_HIP_PLATFORM STREQUAL "nvidia")
            target_compile_definitions(
                forevervalidator-hip-state-bridge-tests PRIVATE
                __HIP_PLATFORM_NVIDIA__=1)
        else()
            target_compile_definitions(
                forevervalidator-hip-state-bridge-tests PRIVATE
                __HIP_PLATFORM_AMD__=1)
        endif()
        target_link_libraries(
            forevervalidator-hip-state-bridge-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-hip-state-bridge-tests)
        add_test(NAME forevervalidator-hip-state-bridge
            COMMAND forevervalidator-hip-state-bridge-tests)

        add_executable(forevervalidator-hip-timeline-tests
            tests/generated/hip_timeline_executor_tests.cpp)
        target_include_directories(
            forevervalidator-hip-timeline-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${FOREVERVALIDATOR_HIP_INCLUDE_DIR}")
        if(CMAKE_HIP_PLATFORM STREQUAL "nvidia")
            target_compile_definitions(
                forevervalidator-hip-timeline-tests PRIVATE
                __HIP_PLATFORM_NVIDIA__=1)
        else()
            target_compile_definitions(
                forevervalidator-hip-timeline-tests PRIVATE
                __HIP_PLATFORM_AMD__=1)
        endif()
        target_link_libraries(
            forevervalidator-hip-timeline-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-hip-timeline-tests)
        add_test(NAME forevervalidator-hip-timeline
            COMMAND forevervalidator-hip-timeline-tests)

        foreach(hip_test IN ITEMS
                search_branch_state
                search_winner_reduction
                custom_volume
                modifier_event_ops
                candidate_events
                state_layout
                static_configuration
                dynamics
                stunt
                collision
                race
                finish_time_origin
                search_angle
                search_slices)
            set(hip_test_source
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/generated/hip_${hip_test}_tests.cpp")
            if(hip_test STREQUAL "search_branch_state" OR
               hip_test STREQUAL "search_angle" OR
               hip_test STREQUAL "search_winner_reduction" OR
               hip_test STREQUAL "finish_time_origin")
                set(hip_test_source
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/generated/hip_${hip_test}_tests.cu")
                set_source_files_properties("${hip_test_source}"
                    PROPERTIES LANGUAGE HIP)
            endif()
            add_executable(forevervalidator-hip-${hip_test}-tests
                "${hip_test_source}")
            target_include_directories(
                forevervalidator-hip-${hip_test}-tests PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/src"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests"
                "${FOREVERVALIDATOR_HIP_INCLUDE_DIR}")
            if(CMAKE_HIP_PLATFORM STREQUAL "nvidia")
                target_compile_definitions(
                    forevervalidator-hip-${hip_test}-tests PRIVATE
                    "$<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_NVIDIA__=1>")
                target_compile_options(
                    forevervalidator-hip-${hip_test}-tests PRIVATE
                    "$<$<COMPILE_LANGUAGE:HIP>:--fmad=false>"
                    "$<$<COMPILE_LANGUAGE:HIP>:--prec-div=true>"
                    "$<$<COMPILE_LANGUAGE:HIP>:--prec-sqrt=true>"
                    "$<$<COMPILE_LANGUAGE:HIP>:--ftz=false>")
            else()
                target_compile_definitions(
                    forevervalidator-hip-${hip_test}-tests PRIVATE
                    "$<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>")
                target_compile_options(
                    forevervalidator-hip-${hip_test}-tests PRIVATE
                    "$<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off>"
                    "$<$<COMPILE_LANGUAGE:HIP>:-fno-fast-math>")
            endif()
            target_link_libraries(
                forevervalidator-hip-${hip_test}-tests PRIVATE
                forevervalidator_core)
            forevervalidator_configure_target(
                forevervalidator-hip-${hip_test}-tests)
            add_test(NAME forevervalidator-hip-${hip_test}
                COMMAND forevervalidator-hip-${hip_test}-tests)
        endforeach()
    endif()

    if(FOREVERVALIDATOR_ENABLE_HIP AND FOREVERVALIDATOR_ENABLE_CUDA AND
       CMAKE_HIP_PLATFORM STREQUAL "nvidia")
        add_executable(forevervalidator-hip-cuda-timeline-parity-tests
            tests/hip_cuda_timeline_parity_tests.cpp)
        target_include_directories(
            forevervalidator-hip-cuda-timeline-parity-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${FOREVERVALIDATOR_HIP_INCLUDE_DIR}")
        target_compile_definitions(
            forevervalidator-hip-cuda-timeline-parity-tests PRIVATE
            __HIP_PLATFORM_NVIDIA__=1)
        target_link_libraries(
            forevervalidator-hip-cuda-timeline-parity-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-hip-cuda-timeline-parity-tests)
        add_test(NAME forevervalidator-hip-cuda-timeline-parity
            COMMAND forevervalidator-hip-cuda-timeline-parity-tests)

        add_executable(forevervalidator-hip-cuda-search-parity-tests
            tests/hip_cuda_search_parity_tests.cpp)
        target_include_directories(
            forevervalidator-hip-cuda-search-parity-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${FOREVERVALIDATOR_HIP_INCLUDE_DIR}")
        target_compile_definitions(
            forevervalidator-hip-cuda-search-parity-tests PRIVATE
            __HIP_PLATFORM_NVIDIA__=1)
        target_link_libraries(
            forevervalidator-hip-cuda-search-parity-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-hip-cuda-search-parity-tests)
        add_test(NAME forevervalidator-hip-cuda-search-parity
            COMMAND forevervalidator-hip-cuda-search-parity-tests)
    endif()

    if(FOREVERVALIDATOR_ENABLE_CUDA)
        # The kernels of the tests calculate as the library's do.
        add_compile_options(
            "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
            "$<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true>"
            "$<$<COMPILE_LANGUAGE:CUDA>:--prec-sqrt=true>"
            "$<$<COMPILE_LANGUAGE:CUDA>:--ftz=false>")
        add_executable(forevervalidator-cuda-arithmetic-tests
            tests/cuda_arithmetic_tests.cpp)
        target_include_directories(
            forevervalidator-cuda-arithmetic-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-arithmetic-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-cuda-arithmetic-tests)
        add_test(NAME forevervalidator-cuda-arithmetic
                 COMMAND forevervalidator-cuda-arithmetic-tests)

        add_executable(forevervalidator-cuda-driver-shim-tests
            src/simulation/backends/cuda/cuda_driver_shim.cpp
            tests/cuda_driver_shim_tests.cpp)
        target_include_directories(forevervalidator-cuda-driver-shim-tests PRIVATE
            ${CUDAToolkit_INCLUDE_DIRS})
        forevervalidator_configure_target(forevervalidator-cuda-driver-shim-tests)
        add_test(NAME forevervalidator-cuda-driver-shim
            COMMAND forevervalidator-cuda-driver-shim-tests)

        add_executable(forevervalidator-cuda-dynamics-tests
            tests/cuda_dynamics_tests.cpp)
        target_include_directories(
            forevervalidator-cuda-dynamics-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-dynamics-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-cuda-dynamics-tests)
        add_test(NAME forevervalidator-cuda-dynamics
                 COMMAND forevervalidator-cuda-dynamics-tests)

        add_executable(forevervalidator-cuda-timeline-tests
            tests/cuda_timeline_executor_tests.cpp)
        target_include_directories(
            forevervalidator-cuda-timeline-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-timeline-tests PRIVATE
            forevervalidator_core CUDA::cudart)
        forevervalidator_configure_target(
            forevervalidator-cuda-timeline-tests)
        add_test(NAME forevervalidator-cuda-timeline
                 COMMAND forevervalidator-cuda-timeline-tests)

        add_executable(forevervalidator-cuda-search-slices-tests
            tests/cuda_search_slices_tests.cpp)
        target_include_directories(
            forevervalidator-cuda-search-slices-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-search-slices-tests PRIVATE
            forevervalidator_core CUDA::cudart)
        forevervalidator_configure_target(
            forevervalidator-cuda-search-slices-tests)
        add_test(NAME forevervalidator-cuda-search-slices
                 COMMAND forevervalidator-cuda-search-slices-tests)

        add_executable(forevervalidator-cuda-stunt-tests
            tests/cuda_stunt_tests.cpp)
        target_include_directories(
            forevervalidator-cuda-stunt-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-stunt-tests PRIVATE
            forevervalidator_core)
        forevervalidator_configure_target(
            forevervalidator-cuda-stunt-tests)
        add_test(NAME forevervalidator-cuda-stunts
                 COMMAND forevervalidator-cuda-stunt-tests)

        add_executable(forevervalidator-cuda-collision-tests
            tests/cuda_collision_tests.cpp)
        target_include_directories(
            forevervalidator-cuda-collision-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-collision-tests PRIVATE
            forevervalidator_core CUDA::cudart)
        forevervalidator_configure_target(
            forevervalidator-cuda-collision-tests)
        add_test(NAME forevervalidator-cuda-collision
                 COMMAND forevervalidator-cuda-collision-tests)

        add_executable(forevervalidator-cuda-race-tests
            tests/cuda_race_tests.cpp)
        target_include_directories(
            forevervalidator-cuda-race-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-race-tests PRIVATE
            forevervalidator_core CUDA::cudart)
        forevervalidator_configure_target(
            forevervalidator-cuda-race-tests)
        add_test(NAME forevervalidator-cuda-race
                 COMMAND forevervalidator-cuda-race-tests)

        add_executable(forevervalidator-cuda-finish-time-origin-tests
            tests/cuda_finish_time_origin_tests.cu)
        target_include_directories(
            forevervalidator-cuda-finish-time-origin-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-finish-time-origin-tests PRIVATE
            CUDA::cudart)
        forevervalidator_configure_target(
            forevervalidator-cuda-finish-time-origin-tests)
        add_test(NAME forevervalidator-cuda-finish-time-origin
                 COMMAND forevervalidator-cuda-finish-time-origin-tests)

        add_executable(forevervalidator-cuda-map-fill-tests
            tests/cuda_map_fill_tests.cpp
            tests/cuda_map_fill_tests.cu)
        target_include_directories(
            forevervalidator-cuda-map-fill-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-map-fill-tests PRIVATE
            forevervalidator_core
            CUDA::cudart)
        forevervalidator_configure_target(
            forevervalidator-cuda-map-fill-tests)
        add_test(NAME forevervalidator-cuda-map-fill
                 COMMAND forevervalidator-cuda-map-fill-tests)

        add_executable(forevervalidator-cuda-search-angle-tests
            tests/cuda_search_angle_tests.cu)
        target_include_directories(
            forevervalidator-cuda-search-angle-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_link_libraries(
            forevervalidator-cuda-search-angle-tests PRIVATE
            CUDA::cudart
            Threads::Threads)
        forevervalidator_configure_target(
            forevervalidator-cuda-search-angle-tests)
        add_test(NAME forevervalidator-cuda-search-angle
                 COMMAND forevervalidator-cuda-search-angle-tests)
        set_tests_properties(forevervalidator-cuda-search-angle PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(forevervalidator-cuda-search-winner-reduction-tests
            tests/cuda_search_winner_reduction_tests.cu)
        target_include_directories(
            forevervalidator-cuda-search-winner-reduction-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        forevervalidator_configure_target(
            forevervalidator-cuda-search-winner-reduction-tests)
        add_test(NAME forevervalidator-cuda-search-winner-reduction
                 COMMAND
                 forevervalidator-cuda-search-winner-reduction-tests)

        add_executable(forevervalidator-cuda-modifier-event-ops-tests
            tests/cuda_modifier_event_ops_tests.cpp)
        target_include_directories(
            forevervalidator-cuda-modifier-event-ops-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        forevervalidator_configure_target(
            forevervalidator-cuda-modifier-event-ops-tests)
        add_test(NAME forevervalidator-cuda-modifier-event-ops
                 COMMAND
                 forevervalidator-cuda-modifier-event-ops-tests)

        add_executable(forevervalidator-cuda-search-branch-state-tests
            tests/cuda_search_branch_state_tests.cu)
        target_include_directories(
            forevervalidator-cuda-search-branch-state-tests PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src")
        target_link_libraries(
            forevervalidator-cuda-search-branch-state-tests PRIVATE
            CUDA::cudart)
        forevervalidator_configure_target(
            forevervalidator-cuda-search-branch-state-tests)
        add_test(NAME forevervalidator-cuda-search-branch-state
                 COMMAND forevervalidator-cuda-search-branch-state-tests)
    endif()

    add_executable(forevervalidator-render-scene-tests
        tests/render_scene_tests.cpp)
    target_include_directories(forevervalidator-render-scene-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-render-scene-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-render-scene-tests)
    add_test(NAME forevervalidator-render-scene
             COMMAND forevervalidator-render-scene-tests)

    add_executable(forevervalidator-replay-control-plan-tests
        tests/replay_control_plan_tests.cpp)
    target_include_directories(
        forevervalidator-replay-control-plan-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-replay-control-plan-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-replay-control-plan-tests)
    add_test(NAME forevervalidator-replay-control-plan
        COMMAND forevervalidator-replay-control-plan-tests)

    add_executable(forevervalidator-checkpoint-freewheel-tests
        tests/checkpoint_freewheel_tests.cpp)
    target_include_directories(
        forevervalidator-checkpoint-freewheel-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-checkpoint-freewheel-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-checkpoint-freewheel-tests)
    add_test(NAME forevervalidator-checkpoint-freewheel
        COMMAND forevervalidator-checkpoint-freewheel-tests)

    add_executable(forevervalidator-replay-decoration-size-tests
        tests/replay_decoration_size_tests.cpp)
    target_include_directories(
        forevervalidator-replay-decoration-size-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(
        forevervalidator-replay-decoration-size-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-replay-decoration-size-tests)
    add_test(NAME forevervalidator-replay-decoration-size
        COMMAND forevervalidator-replay-decoration-size-tests)

    add_executable(forevervalidator-damaged-file-tests
        tests/damaged_file_tests.cpp)
    target_include_directories(forevervalidator-damaged-file-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-damaged-file-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-damaged-file-tests)
    add_test(NAME forevervalidator-damaged-files
        COMMAND forevervalidator-damaged-file-tests)

    add_executable(forevervalidator-replay-layout-tests
        tests/replay_layout_tests.cpp)
    target_include_directories(forevervalidator-replay-layout-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-replay-layout-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-replay-layout-tests)
    add_test(NAME forevervalidator-replay-layouts
        COMMAND forevervalidator-replay-layout-tests
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/replays/puzzle.Replay.Gbx")

    add_executable(forevervalidator-replay-scene-unresolved-blocks-tests
        tests/replay_scene_unresolved_blocks_tests.cpp)
    target_include_directories(forevervalidator-replay-scene-unresolved-blocks-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-replay-scene-unresolved-blocks-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(
        forevervalidator-replay-scene-unresolved-blocks-tests)
    add_test(NAME forevervalidator-replay-scene-unresolved-blocks
        COMMAND forevervalidator-replay-scene-unresolved-blocks-tests)

    add_executable(forevervalidator-pack-path-locale-tests
        tests/pack_path_locale_tests.cpp)
    target_include_directories(forevervalidator-pack-path-locale-tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(forevervalidator-pack-path-locale-tests PRIVATE
        forevervalidator_core)
    forevervalidator_configure_target(forevervalidator-pack-path-locale-tests)
    add_test(NAME forevervalidator-pack-path-locale
        COMMAND forevervalidator-pack-path-locale-tests)
    set_tests_properties(forevervalidator-pack-path-locale PROPERTIES
        SKIP_RETURN_CODE 77)
endif()
