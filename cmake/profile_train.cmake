# Trains a profile build: cmake --build <folder> --target forevervalidator-profile-train
# (or cmake -D... -P with the variables below; works the same on Windows).
#
#   TRAINER      the forevervalidator-profile-trainer of a build with
#                FOREVERVALIDATOR_PROFILE=GENERATE
#   KIND         CLANG or GNU
#   MERGE_TOOL   llvm-profdata of the same version as clang; not needed for GCC
#   PROFILE_DIR  where the profile goes
#   PACKS        the game's Packs folder
#   REPLAYS      folders or .Replay.Gbx files, ; between them
#   COUNT        replays taken from each folder, spread evenly (default 12)
#
# Loading and ticks are recorded apart and merged so that both count the same:
# a load runs a hundred times more code than the replay's ticks, and a compiler
# that sees only the sum takes much of the physics for rarely used.
# Each instruction set of the collision code is trained too, or the compiler
# would make the ones that this processor does not choose small and slow.

cmake_minimum_required(VERSION 3.21)
set(needed TRAINER KIND PROFILE_DIR PACKS REPLAYS)
if(KIND STREQUAL "CLANG")
    list(APPEND needed MERGE_TOOL)
endif()
foreach(name IN LISTS needed)
    if("${${name}}" STREQUAL "")
        message(FATAL_ERROR "profile_train.cmake: ${name} is not set. In a "
            "GENERATE build set FOREVERVALIDATOR_PROFILE_PACKS and "
            "FOREVERVALIDATOR_PROFILE_REPLAYS.")
    endif()
endforeach()
if("${COUNT}" STREQUAL "")
    set(COUNT 12)
endif()

set(chosen "")
set(few "")  # the first of each folder
foreach(source IN LISTS REPLAYS)
    if(IS_DIRECTORY "${source}")
        file(GLOB_RECURSE found LIST_DIRECTORIES FALSE
            "${source}/*.Replay.Gbx" "${source}/*.Replay.gbx")
        list(SORT found)
        list(LENGTH found size)
        if(size EQUAL 0)
            message(FATAL_ERROR "No .Replay.Gbx in ${source}")
        endif()
        set(last -1)
        foreach(number RANGE 1 ${COUNT})
            math(EXPR at "(${number} - 1) * ${size} / ${COUNT}")
            if(NOT at EQUAL last)
                list(GET found ${at} file)
                string(APPEND chosen "${file}\n")
                if(number EQUAL 1)
                    string(APPEND few "${file}\n")
                endif()
            endif()
            set(last ${at})
        endforeach()
    elseif(EXISTS "${source}")
        string(APPEND chosen "${source}\n")
        string(APPEND few "${source}\n")
    else()
        message(FATAL_ERROR "No such folder or replay: ${source}")
    endif()
endforeach()
set(raw "${PROFILE_DIR}/raw")
file(REMOVE_RECURSE "${raw}")
file(MAKE_DIRECTORY "${raw}")
file(WRITE "${raw}/ticks.txt" "${chosen}")
if(KIND STREQUAL "GNU")
    # gcov-tool, which could weigh the two, stops with an internal error on these
    # files (GCC 13), so GCC sees few loads instead. It adds to what is there.
    file(WRITE "${raw}/load.txt" "${few}")
    file(GLOB old "${PROFILE_DIR}/*.gcda")
    if(old)
        file(REMOVE ${old})
    endif()
else()
    file(WRITE "${raw}/load.txt" "${chosen}")
endif()

function(run_trainer phase instructions)
    message(STATUS "Training: ${phase}, FOREVERVALIDATOR_CPU=${instructions}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
            "FOREVERVALIDATOR_CPU=${instructions}"
            "LLVM_PROFILE_FILE=${raw}/${phase}/${instructions}/%m.profraw"
            "${TRAINER}" ${phase} "${PACKS}" "${raw}/${phase}.txt" 1
        RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "The training run failed (${result})")
    endif()
endfunction()

function(merge output)
    execute_process(COMMAND "${MERGE_TOOL}" merge ${ARGN} -o "${output}"
        RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${MERGE_TOOL} could not merge the profile: ${error}")
    endif()
endfunction()

run_trainer(load avx512)
foreach(instructions avx512 avx2 avx sse2)
    run_trainer(ticks ${instructions})
endforeach()

if(KIND STREQUAL "CLANG")
    # The two instruction sets in use today count more than the other two.
    merge("${raw}/load.profdata" "${raw}/load/avx512")
    merge("${raw}/ticks.profdata"
        "-weighted-input=8,${raw}/ticks/avx512"
        "-weighted-input=8,${raw}/ticks/avx2"
        "-weighted-input=1,${raw}/ticks/avx"
        "-weighted-input=1,${raw}/ticks/sse2")
    foreach(phase load ticks)
        execute_process(COMMAND "${MERGE_TOOL}" show -detailed-summary
                "${raw}/${phase}.profdata"
            RESULT_VARIABLE result OUTPUT_VARIABLE text ERROR_VARIABLE error)
        if(NOT result EQUAL 0 OR NOT text MATCHES "Total count: ([0-9]+)")
            message(FATAL_ERROR "No counts in the ${phase} profile: ${error}")
        endif()
        set(total_${phase} "${CMAKE_MATCH_1}")
    endforeach()
    if(total_ticks EQUAL 0)
        message(FATAL_ERROR "The training recorded no ticks")
    endif()
    # Whole-number weights that make both totals about the same.
    math(EXPR ticks_weight "(${total_load} + ${total_ticks} / 2) / ${total_ticks}")
    set(load_weight 1)
    if(ticks_weight LESS 1)
        set(ticks_weight 1)
    endif()
    # A set that this processor lacks never ran: without counts its code is
    # compiled as usual, with counts of zero it would be made small.
    # (packet_avx512's names hold 13packet_avx512 in Linux and MinGW builds and
    # packet_avx512@ in clang-cl's)
    set(leave_out "")
    set(names "")
    foreach(instructions avx512 avx2 avx)
        string(LENGTH "packet_${instructions}" packet)
        string(LENGTH "near_${instructions}" near)
        string(LENGTH "direct_lane_${instructions}" direct)
        set(ran FALSE)
        foreach(name "${packet}packet_${instructions}" "packet_${instructions}@")
            execute_process(COMMAND "${MERGE_TOOL}" show -counts
                    "-function=${name}" "${raw}/ticks.profdata"
                OUTPUT_VARIABLE text ERROR_QUIET)
            if(text MATCHES "Block counts: \\[[^\n]*[1-9]" OR
               text MATCHES "Function count: [1-9]")
                set(ran TRUE)
            endif()
        endforeach()
        if(NOT ran)
            list(APPEND leave_out ${instructions})
            list(APPEND names "${packet}packet_${instructions}"
                "${near}near_${instructions}"
                "${direct}direct_lane_${instructions}" "_${instructions}@")
        endif()
    endforeach()
    set(filter "")
    if(leave_out)
        list(JOIN names "|" names)
        message(WARNING "This processor does not run: ${leave_out}. That code is "
            "built without a profile. Train on a processor that has it if you can.")
        set(filter "-no-function=(${names})")
    endif()
    merge("${PROFILE_DIR}/forevervalidator.profdata" ${filter}
        "-weighted-input=${load_weight},${raw}/load.profdata"
        "-weighted-input=${ticks_weight},${raw}/ticks.profdata")
    message(STATUS "Ticks weigh ${ticks_weight} times")
else()
    file(GLOB new "${PROFILE_DIR}/*.gcda")
    if(NOT new)
        message(FATAL_ERROR "The training wrote no *.gcda into ${PROFILE_DIR}")
    endif()
endif()
# What programs of the GENERATE build wrote on their own would be taken instead.
file(GLOB stray "${PROFILE_DIR}/*.profraw")
if(stray)
    file(REMOVE ${stray})
endif()
file(REMOVE_RECURSE "${raw}")
message(STATUS "Trained: ${PROFILE_DIR}. Now configure with FOREVERVALIDATOR_PROFILE=USE and build.")
