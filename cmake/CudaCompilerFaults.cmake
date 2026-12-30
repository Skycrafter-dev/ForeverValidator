# Ways around faults of the CUDA compiler, for every CUDA file. Included right after enable_language(CUDA).
#
# nvcc 12.8 puts two local arrays on the same place of the stack while both are in use: a loop that calls an inlined function
# with an array of its own, and reads another array between the calls, reads what the function left there. Seen in the code of
# old and new cards alike: on an RTX 50 the Twin's check of its random numbers never ended (sm_120), on a T4 a few candidates
# of the exact search lost contacts (sm_75). Without the sharing of stack places every array has its own, for some 2 KB more
# stack a lane in the exact search. Whether other releases of nvcc have the fault is not known; 12.0 takes the options too.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0
        AND NOT CMAKE_CUDA_FLAGS MATCHES "no-stack-coloring")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcicc --Xllc -Xcicc -no-stack-coloring")
endif()
# The HIP sources compiled for an NVIDIA card go through the same compiler.
if(CMAKE_HIP_PLATFORM STREQUAL "nvidia" AND NOT CMAKE_HIP_FLAGS MATCHES "no-stack-coloring")
    string(APPEND CMAKE_HIP_FLAGS " -Xcicc --Xllc -Xcicc -no-stack-coloring")
endif()
