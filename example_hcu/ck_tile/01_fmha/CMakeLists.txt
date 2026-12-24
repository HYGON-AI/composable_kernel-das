# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd.

set(Python3_EXECUTABLE "python3")

if(DEFINED SUPPORTED_GPU_TARGETS AND NOT "${SUPPORTED_GPU_TARGETS}" STREQUAL "")
  set(INST_TARGETS ${SUPPORTED_GPU_TARGETS})
elseif(DEFINED GPU_TARGETS AND NOT "${GPU_TARGETS}" STREQUAL "")
  set(INST_TARGETS ${GPU_TARGETS})
else()
  set(INST_TARGETS)
endif()
# Currently only gfx9, gfx11, and gfx12 archs are supported by FMHA
list(FILTER INST_TARGETS INCLUDE REGEX "gfx9|gfx1[12]")
if(NOT INST_TARGETS)
  message(WARNING "Skipping Tile Engine FMHA compilation: No supported GPU targets (gfx9, gfx11, gfx12) found in GPU target list.")
  return()
endif()

# validate user-specified fmha_fwd API list
set(FMHA_FWD_KNOWN_APIS "fwd;fwd_splitkv;fwd_appendkv;pagedkv_prefill")
set(FMHA_FWD_ENABLE_APIS "fwd" CACHE STRING
  "semicolon-separated list of APIs to generate (${FMHA_FWD_KNOWN_APIS}) & link, or \"all\".")
option(FMHA_ENABLE_ALL_APIS_FOR_TESTING "Enable all CK Tile FMHA FWD APIs when BUILD_TESTING is ON" OFF)
if(BUILD_TESTING AND FMHA_ENABLE_ALL_APIS_FOR_TESTING)
  # Build instances of all APIs for tests
  message(DEBUG "Enabling all FWD APIs of CK Tile FMHA for because testing is enabled")
  set(FMHA_FWD_ENABLE_APIS "all")
endif()
if(FMHA_FWD_ENABLE_APIS STREQUAL "all")
  set(FMHA_FWD_ENABLE_APIS ${FMHA_FWD_KNOWN_APIS})
endif()

foreach(api ${FMHA_FWD_ENABLE_APIS})
  if(NOT "${api}" IN_LIST FMHA_FWD_KNOWN_APIS)
    message(FATAL_ERROR "${api} isn't a known api: ${FMHA_FWD_KNOWN_APIS}.")
  endif()
endforeach()

# "fwd" is a must-have api for the fmha_fwd example, add it if not specified
if(NOT "fwd" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(PREPEND FMHA_FWD_ENABLE_APIS "fwd")
endif()

file(GLOB_RECURSE CODE_GEN_SCRIPTS CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_LIST_DIR}/generate.py
  ${CMAKE_CURRENT_LIST_DIR}/codegen/*.py
)
# re-run execute_process `generate.py --list_blobs` if any of the codegen scripts change
set_directory_properties(PROPERTIES CMAKE_CONFIGURE_DEPENDS "${CODE_GEN_SCRIPTS}")

list(JOIN INST_TARGETS , FMHA_TARGETS_ARG)

set(FMHA_FWD_RECEIPT "3" CACHE STRING "FMHA forward codegen integration receipt")
set(FMHA_BWD_RECEIPT "3" CACHE STRING "FMHA backward codegen integration receipt")
set(FMHA_MASK_IMPL "simplified" CACHE STRING "FMHA mask implementation for both directions")
set_property(CACHE FMHA_MASK_IMPL PROPERTY STRINGS simplified generic)
if(NOT FMHA_MASK_IMPL MATCHES "^(simplified|generic)$")
  message(FATAL_ERROR "FMHA_MASK_IMPL must be simplified or generic")
endif()
set(FMHA_FWD_OPT_DIM "64,128" CACHE STRING "Comma-separated FMHA forward head dimensions")
set(FMHA_BWD_OPT_DIM "64,128" CACHE STRING "Comma-separated FMHA backward head dimensions")
set(FMHA_FWD_KERNEL_FILTER "" CACHE STRING "Per-API FMHA forward codegen filters")
option(FMHA_BWD_FP32_DEBUG_DUMP "Build FP32 backward intermediate tensor dumps" OFF)
set(FMHA_BWD_KERNEL_FILTER "" CACHE STRING "FMHA backward dot@convert@dqdkdv codegen filters")

string(REPLACE ";" "," FMHA_FWD_APIS "${FMHA_FWD_ENABLE_APIS}")
set(FMHA_FWD_CODE_GEN_COMMON_ARGS
  ${CMAKE_CURRENT_LIST_DIR}/generate.py
  --targets ${FMHA_TARGETS_ARG}
  --api ${FMHA_FWD_APIS}
  --mask ${FMHA_MASK_IMPL}
  --receipt ${FMHA_FWD_RECEIPT}
  --optdim ${FMHA_FWD_OPT_DIM}
)
set(FMHA_BWD_CODE_GEN_COMMON_ARGS
  ${CMAKE_CURRENT_LIST_DIR}/generate.py
  --targets ${FMHA_TARGETS_ARG}
  --api bwd
  --mask ${FMHA_MASK_IMPL}
  --receipt ${FMHA_BWD_RECEIPT}
  --optdim ${FMHA_BWD_OPT_DIM}
)
if(NOT FMHA_BWD_KERNEL_FILTER STREQUAL "")
  list(APPEND FMHA_BWD_CODE_GEN_COMMON_ARGS --filter ${FMHA_BWD_KERNEL_FILTER})
endif()

# Reduce building time by disabling instances that are not currently used in the gtests
# TODO: Consider to use a special receipt for testing only, or even two receipts: a small subset of
# instances for quick CI runs and a larger subset for scheduled runs (the tests skip tests when
# there is no corresponding instance for parameters).
if(NOT FMHA_FWD_KERNEL_FILTER STREQUAL "")
  list(APPEND FMHA_FWD_CODE_GEN_COMMON_ARGS --filter ${FMHA_FWD_KERNEL_FILTER})
elseif(BUILD_TESTING AND NOT FMHA_FWD_RECEIPT MATCHES "^(800|801|802|810|812)$")
  # Filters are in the order of FMHA_FWD_KNOWN_APIS: fwd,fwd_splitkv_combine@fwd_splitkv,fwd_appendkv,pagedkv_prefill
  list(APPEND FMHA_FWD_CODE_GEN_COMMON_ARGS --filter *_nlogits*_nskip*_nsink*,*@*_nlogits*_nbias*_nsink*,*,*_nlogits*_nskip*_pagedkv*)
endif()

# generate a list of kernels, but not actually emit files at config sta
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${FMHA_FWD_CODE_GEN_COMMON_ARGS}
  --list_blobs ${CMAKE_CURRENT_BINARY_DIR}/fwd_blob_list.txt
  RESULT_VARIABLE ret
)
if(ret AND NOT ret EQUAL 0)
  message(FATAL_ERROR "CK Tile FMHA FAILED to generate a list of FWD kernels via Python.")
endif()

execute_process(
  COMMAND ${Python3_EXECUTABLE} ${FMHA_BWD_CODE_GEN_COMMON_ARGS}
  --list_blobs ${CMAKE_CURRENT_BINARY_DIR}/bwd_blob_list.txt
  RESULT_VARIABLE ret
)
if(ret AND NOT ret EQUAL 0)
  message(FATAL_ERROR "CK Tile FMHA FAILED to generate a list of BWD kernels via Python.")
endif()

# NOTE: for cmake, the FMHA_FWD_GEN_BLOBS/FMHA_BWD_GEN_BLOBS files must be in the same directory
#       as current cmake list, otherwise will not figure out the dependency properly
file(STRINGS ${CMAKE_CURRENT_BINARY_DIR}/fwd_blob_list.txt FMHA_FWD_GEN_BLOBS)
file(STRINGS ${CMAKE_CURRENT_BINARY_DIR}/bwd_blob_list.txt FMHA_BWD_GEN_BLOBS)

add_custom_command(
  OUTPUT ${FMHA_FWD_GEN_BLOBS}
  COMMAND ${Python3_EXECUTABLE} ${FMHA_FWD_CODE_GEN_COMMON_ARGS}
  --output_dir ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${CODE_GEN_SCRIPTS}
  COMMENT "Generate CK Tile FMHA FWD kernels"
  VERBATIM
)

add_custom_command(
  OUTPUT ${FMHA_BWD_GEN_BLOBS}
  COMMAND ${Python3_EXECUTABLE} ${FMHA_BWD_CODE_GEN_COMMON_ARGS}
  --output_dir ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${CODE_GEN_SCRIPTS}
  COMMENT "Generate CK Tile FMHA BWD kernels"
  VERBATIM
)

set(FMHA_FWD_INSTANCES "tile_fmha_fwd_instances")
set(FMHA_BWD_INSTANCES "tile_fmha_bwd_instances")

message(DEBUG "adding instances ${FMHA_FWD_INSTANCES}")
# to save build time, exclude the target from "all" target of "01_fmha" directory and its ancestors
add_library(${FMHA_FWD_INSTANCES} OBJECT EXCLUDE_FROM_ALL)
target_include_directories(${FMHA_FWD_INSTANCES} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_sources(${FMHA_FWD_INSTANCES} PRIVATE ${FMHA_FWD_GEN_BLOBS})

message(DEBUG "adding instances ${FMHA_BWD_INSTANCES}")
add_library(${FMHA_BWD_INSTANCES} OBJECT EXCLUDE_FROM_ALL)
target_include_directories(${FMHA_BWD_INSTANCES} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_sources(${FMHA_BWD_INSTANCES} PRIVATE ${FMHA_BWD_GEN_BLOBS})

set(FMHA_FWD_PRIVATE_COMPILE_OPTIONS)
set(FMHA_BWD_PRIVATE_COMPILE_OPTIONS)
set(FMHA_FWD_INTERFACE_COMPILE_OPTIONS)
set(FMHA_BWD_INTERFACE_COMPILE_OPTIONS)

# NOTE: we turn off undefined-func-template to let source compile without explicit declare function specializations
#       ... because they are auto-generated
list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -Wno-undefined-func-template)
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -Wno-undefined-func-template)

# Allow comparing floating points directly in order to check sentinel values
list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -Wno-float-equal)
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -Wno-float-equal)

# NOTE: this is dangerous since will change the whole kernel to flush denormals
#       WIP with compiler team for an exp2 intrinsic..., then remove this
if(NOT DEFINED FMHA_FWD_FAST_EXP2)
  set(FMHA_FWD_FAST_EXP2 ON)
endif()

if(FMHA_FWD_FAST_EXP2)
  list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_FAST_EXP2=1 -fgpu-flush-denormals-to-zero)
else()
  list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_FAST_EXP2=0)
endif()
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -fgpu-flush-denormals-to-zero)

# Extended forward kernels are included only when their APIs are requested.
if("fwd_splitkv" IN_LIST FMHA_FWD_ENABLE_APIS OR
   "fwd_appendkv" IN_LIST FMHA_FWD_ENABLE_APIS OR
   "pagedkv_prefill" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_FMHA_ENABLE_EXTENDED_FWD_HEADERS=1)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_ENABLE_EXTENDED_FWD_HEADERS=1)
endif()

# conditionally enable call to the fwd_splitkv API in fmha_fwd example and tests
if("fwd_splitkv" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_SPLITKV_API=1)
else()
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_SPLITKV_API=0)
endif()

# conditionally enable call to the fwd_appendkv API in fmha_fwd example and tests
if("fwd_appendkv" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_APPENDKV_API=1)
else()
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_APPENDKV_API=0)
endif()

# conditionally enable call to the pagedkv_prefill API in fmha_fwd example and tests
if("pagedkv_prefill" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_PAGEDKV_API=1)
else()
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_PAGEDKV_API=0)
endif()

# conditionally enable call to the batch_prefill API in fmha_fwd example and tests
if("batch_prefill" IN_LIST FMHA_FWD_ENABLE_APIS)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_BATCH_PREFILL_API=1)
else()
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_FWD_BATCH_PREFILL_API=0)
endif()

# conditionally specify the use of OCP_FP8
if(CK_USE_OCP_FP8)
  list(APPEND FMHA_FWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_USE_OCP_FP8)
  list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_USE_OCP_FP8)
endif()

set(FMHA_HAS_RDNA_TARGET OFF)
set(FMHA_HAS_NON_RDNA_TARGET OFF)
foreach(inst_target ${INST_TARGETS})
  if(inst_target MATCHES "^(gfx11|gfx12)")
    set(FMHA_HAS_RDNA_TARGET ON)
  else()
    set(FMHA_HAS_NON_RDNA_TARGET ON)
  endif()
endforeach()

if(FMHA_HAS_RDNA_TARGET)
  set(FMHA_FWD_RDNA_GEN_BLOBS)
  foreach(fwd_blob ${FMHA_FWD_GEN_BLOBS})
    if(fwd_blob MATCHES "_gfx1[12][^/]*\\.cpp$")
      list(APPEND FMHA_FWD_RDNA_GEN_BLOBS ${fwd_blob})
    endif()
  endforeach()

  if(FMHA_FWD_RDNA_GEN_BLOBS)
    set_property(SOURCE ${FMHA_FWD_RDNA_GEN_BLOBS}
      APPEND PROPERTY COMPILE_DEFINITIONS CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=5)
  endif()

  if(NOT FMHA_HAS_NON_RDNA_TARGET)
    list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=5)
  endif()
endif()

# use RTN_ASM on float to bfloat16 conversion by default, align with FA upstream
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=3)
list(APPEND FMHA_BWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=3)

# Enable host-side dropout reference validation (logical philox model shared with
# the device side; see utils.hpp and block_dropout.hpp). Needed by both the fwd
# example (fmha_fwd_runner.hpp) and bwd example (fmha_bwd_runner.hpp).
list(APPEND FMHA_FWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_ENABLE_DROPOUT_REF=1)
list(APPEND FMHA_BWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_ENABLE_DROPOUT_REF=1)

# BWD kernel/pipeline headers in ck_tile/ops/fmha.hpp are gated behind this macro
# (kept off during the FWD-only HCU port). Enable it for all BWD instances and the
# bwd example that consumes them.
list(APPEND FMHA_BWD_PRIVATE_COMPILE_OPTIONS -DCK_TILE_FMHA_ENABLE_BWD_HEADERS=1)
list(APPEND FMHA_BWD_INTERFACE_COMPILE_OPTIONS -DCK_TILE_FMHA_ENABLE_BWD_HEADERS=1)

if(FMHA_BWD_FP32_DEBUG_DUMP)
  target_compile_definitions(${FMHA_BWD_INSTANCES} PUBLIC CK_TILE_FMHA_BWD_FP32_DEBUG_DUMP=1)
endif()

target_compile_options(${FMHA_FWD_INSTANCES}
  PRIVATE ${FMHA_FWD_PRIVATE_COMPILE_OPTIONS}
  INTERFACE ${FMHA_FWD_INTERFACE_COMPILE_OPTIONS})
target_compile_options(${FMHA_BWD_INSTANCES} 
  PRIVATE ${FMHA_BWD_PRIVATE_COMPILE_OPTIONS}
  INTERFACE ${FMHA_BWD_INTERFACE_COMPILE_OPTIONS})

set(EXAMPLE_FMHA_FWD "tile_example_fmha_fwd")
set(EXAMPLE_FMHA_BWD "tile_example_fmha_bwd")

message(DEBUG "adding example ${EXAMPLE_FMHA_FWD}")
# not using add_example_executable() to add this target, since we don't want this to be included in
# "make all/install/check"
add_executable(${EXAMPLE_FMHA_FWD} EXCLUDE_FROM_ALL example_fmha_fwd.cpp)
target_link_libraries(${EXAMPLE_FMHA_FWD} ${FMHA_FWD_INSTANCES})
target_include_directories(${EXAMPLE_FMHA_FWD} PRIVATE ${CMAKE_CURRENT_LIST_DIR})

message(DEBUG "adding example ${EXAMPLE_FMHA_BWD}")
# not using add_example_executable() to add this target, since we don't want this to be included in
# "make all/install/check"
add_executable(${EXAMPLE_FMHA_BWD} EXCLUDE_FROM_ALL example_fmha_bwd.cpp)
target_link_libraries(${EXAMPLE_FMHA_BWD} ${FMHA_BWD_INSTANCES})
target_include_directories(${EXAMPLE_FMHA_BWD} PRIVATE ${CMAKE_CURRENT_LIST_DIR})

# TODO: we have to turn off this global prop, otherwise the progress bar generated
# by cmake will print too many files, execvp: /bin/sh: Argument list too long
# however, this property may affect global
# TODO: consider codegen a makefile by us
set_property(GLOBAL PROPERTY RULE_MESSAGES OFF)

# Same-input FP32 / TF32 comparison with Torch. Only the Python harness needs Torch.
if(("gfx936" IN_LIST INST_TARGETS OR "gfx938" IN_LIST INST_TARGETS)
   AND FMHA_FWD_RECEIPT MATCHES "^(800|802|810|812)$"
   AND FMHA_BWD_RECEIPT MATCHES "^(800|802|810|812)$")
  add_executable(tile_fmha_fp32_benchmark EXCLUDE_FROM_ALL benchmarks/benchmark_fp32.cpp)
  target_link_libraries(tile_fmha_fp32_benchmark PRIVATE
    ${FMHA_FWD_INSTANCES} ${FMHA_BWD_INSTANCES})
  target_include_directories(tile_fmha_fp32_benchmark PRIVATE ${CMAKE_CURRENT_LIST_DIR})
endif()

# Packed FP16 / BF16 attention with the same inputs as the Torch harness.
if(("gfx936" IN_LIST INST_TARGETS OR "gfx938" IN_LIST INST_TARGETS)
   AND FMHA_FWD_RECEIPT MATCHES "^(3|4|802)$"
   AND FMHA_BWD_RECEIPT MATCHES "^(3|4|802)$")
  add_executable(tile_fmha_fp16_bf16_benchmark EXCLUDE_FROM_ALL benchmarks/benchmark_fp16_bf16.cpp)
  target_compile_definitions(tile_fmha_fp16_bf16_benchmark PRIVATE
    CK_TILE_FMHA_FWD_RECEIPT=${FMHA_FWD_RECEIPT} CK_TILE_FMHA_BWD_RECEIPT=${FMHA_BWD_RECEIPT})
  target_link_libraries(tile_fmha_fp16_bf16_benchmark PRIVATE
    ${FMHA_FWD_INSTANCES} ${FMHA_BWD_INSTANCES})
  target_include_directories(tile_fmha_fp16_bf16_benchmark PRIVATE ${CMAKE_CURRENT_LIST_DIR})
endif()
