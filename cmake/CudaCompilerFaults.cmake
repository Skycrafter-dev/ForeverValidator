# Ways around faults of the CUDA compiler, for every CUDA file. Included right after enable_language(CUDA).
#
# nvcc 12.8's new optimizer (it makes the code of sm_100 and later, the RTX 50 series among them) puts two local arrays on
# the same place of the stack while both are in use: a loop that calls an inlined function with an array of its own, and reads
# another array between the calls, reads what the function left there. The Twin's check of its random numbers never ended.
# Without the sharing of stack places every array has its own; the code of earlier cards does not change.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8
        AND NOT CMAKE_CUDA_FLAGS MATCHES "no-stack-coloring")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcicc --Xllc -Xcicc -no-stack-coloring")
endif()
