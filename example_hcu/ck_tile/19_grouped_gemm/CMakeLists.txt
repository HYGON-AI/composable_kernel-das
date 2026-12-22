# Copyright (c) 2026 Hygon Info Technologies Ltd.
# SPDX-License-Identifier: MIT

include_directories(${CMAKE_CURRENT_LIST_DIR})

set(TILE_EXAMPLE_GROUPED_GEMM "tile_example_grouped_gemm")
message("adding ${TILE_EXAMPLE_GROUPED_GEMM}")

# Keep the development executable deterministic. Shared implementation bodies
# and archived tuning probes must not be discovered as standalone TUs.
set(INSTANCE_SRCS
    instances/common/grouped_gemm_bf16.cpp
    instances/common/grouped_gemm_bf8.cpp
    instances/common/grouped_gemm_fp16.cpp
    instances/common/grouped_gemm_fp8.cpp
    instances/common/grouped_gemm_int4.cpp
    instances/common/grouped_gemm_int8.cpp
    # The generic FP16/BF16 dispatchers contain runtime-gated references to
    # these providers on every architecture, so both TUs are link providers
    # even when the compiled target is not gfx936.
    instances/common/grouped_gemm_gfx936_bf16.cpp
    instances/common/grouped_gemm_gfx936_fp16.cpp)


ck_add_arch_vgpr_compile_options()
add_compile_options("SHELL: -Rpass-analysis=kernel-resource-usage")

add_executable(${TILE_EXAMPLE_GROUPED_GEMM}
    grouped_gemm.cpp
    ${INSTANCE_SRCS}
)
target_include_directories(${TILE_EXAMPLE_GROUPED_GEMM} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
option(CK_TILE_GROUPED_GEMM_RESOURCE_REPORT "Print grouped_gemm kernel resource usage during compile" OFF)
option(CK_TILE_GROUPED_GEMM_P1_FAMILY_A_V3_128_GFX938_DISABLE
    "Disable the default gfx938 FP16 NN ragged-M Family-A V3 single-LDS route" OFF)
option(CK_TILE_GROUPED_GEMM_P1_FAMILY_A_V3_128_GFX936_DISABLE
    "Disable the default gfx936 FP16 NN ragged-M Family-A V3 single-LDS route" OFF)
option(CK_TILE_GROUPED_GEMM_P1_FAMILY_B_V6_M32_MLE8_GFX936_DISABLE
    "Disable the default gfx936 FP16 NN Family-B selector-effective-M<=8 V6 route" OFF)
option(CK_TILE_GROUPED_GEMM_P2_BF16_G8_V4_64_M01_4_GFX936_DISABLE
    "Disable the default gfx936 BF16 G8 fixed-M 1918..1921 V4 64x128 M01=4 route"
    OFF)
option(CK_TILE_GROUPED_GEMM_P2_BF16_G8_GFX936_FC2_NN_FAST_VMEM3_DISABLE
    "Disable the default gfx936 BF16 G8 common-M 2048..2221 FC2 NN fast-vmem3 route"
    OFF)
option(CK_TILE_GROUPED_GEMM_P2_BF16_G8_GFX938_V5_FC1_ROUTE_DISABLE
    "Disable the default gfx938 BF16 G8 fixed-M 1918..1921 NT N4096 K7168 V4 route"
    OFF)
option(CK_TILE_GROUPED_GEMM_P3_FP16_TN_M1024_K4096_ROUTE_DISABLE
    "Disable the default dual-architecture FP16 TN homogeneous M1024 N4096 K4096 selector exchange"
    OFF)

set(HCU_GROUPED_GEMM_DEFAULT_ROUTE_DISABLE_OPTIONS
    CK_TILE_GROUPED_GEMM_P1_FAMILY_A_V3_128_GFX938_DISABLE
    CK_TILE_GROUPED_GEMM_P1_FAMILY_A_V3_128_GFX936_DISABLE
    CK_TILE_GROUPED_GEMM_P1_FAMILY_B_V6_M32_MLE8_GFX936_DISABLE
    CK_TILE_GROUPED_GEMM_P2_BF16_G8_V4_64_M01_4_GFX936_DISABLE
    CK_TILE_GROUPED_GEMM_P2_BF16_G8_GFX936_FC2_NN_FAST_VMEM3_DISABLE
    CK_TILE_GROUPED_GEMM_P2_BF16_G8_GFX938_V5_FC1_ROUTE_DISABLE
    CK_TILE_GROUPED_GEMM_P3_FP16_TN_M1024_K4096_ROUTE_DISABLE)

function(ck_tile_hcu_grouped_gemm_apply_default_route_disables target_name)
    foreach(route_disable IN LISTS HCU_GROUPED_GEMM_DEFAULT_ROUTE_DISABLE_OPTIONS)
        if(${route_disable})
            target_compile_definitions(${target_name} PRIVATE ${route_disable})
        endif()
    endforeach()
endfunction()
if(CK_TILE_GROUPED_GEMM_RESOURCE_REPORT)
    target_compile_options(${TILE_EXAMPLE_GROUPED_GEMM} PRIVATE "-Rpass-analysis=kernel-resource-usage")
endif()

function(add_grouped_gemm_fast_target target_name fast_prec_define instance_src)
    add_executable(${target_name} EXCLUDE_FROM_ALL
        grouped_gemm.cpp
        instances/${instance_src}
    )
    target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    ck_add_arch_vgpr_compile_options()
    add_compile_options("SHELL: -Rpass-analysis=kernel-resource-usage")
    target_compile_definitions(${target_name}
        PRIVATE
            CK_TILE_GROUPED_GEMM_FAST_BUILD
            CK_TILE_GROUPED_GEMM_FAST_RC_ONLY
            ${fast_prec_define}
            ${ARGN})
    if(CK_TILE_GROUPED_GEMM_RESOURCE_REPORT)
        target_compile_options(${target_name} PRIVATE "-Rpass-analysis=kernel-resource-usage")
    endif()
endfunction()

add_grouped_gemm_fast_target(tile_example_grouped_gemm_fp16_fast CK_TILE_GROUPED_GEMM_FAST_FP16 common/grouped_gemm_fp16.cpp)
set(HCU_GROUPED_GEMM_GFX936_SELECTED_SOURCES)
set(HCU_GROUPED_GEMM_BW_TN_DEVICE_ARGS_SOURCES)
# Keep only the two promoted gfx936 BF16-NN instances in normal and production targets.
if(GPU_TARGETS MATCHES "gfx936" AND NOT GPU_TARGETS MATCHES "gfx938|gfx946")
    list(APPEND HCU_GROUPED_GEMM_GFX936_SELECTED_SOURCES
        instances/w16a16_nn/grouped_gemm_gfx936_bf16_nn_fixed_srd_lds8_boundary_lds0_vmem0.cpp
        instances/w16a16_nn/grouped_gemm_gfx936_bf16_nn_rr_fast_vmem3_early_final_barrier.cpp)
endif()

# The BF16 TN device-argument family is validated on both gfx936 and gfx938.
# Keep its providers in the selected CK library even though the old
# host-descriptor default only references the promoted logical-tail entry on gfx936.
if(GPU_TARGETS MATCHES "gfx936|gfx938")
    list(APPEND HCU_GROUPED_GEMM_BW_TN_DEVICE_ARGS_SOURCES
        instances/w16a16_nt/grouped_gemm_gfx936_bf16_tn_blas_transposed.cpp
        instances/w16a16_nt/grouped_gemm_gfx936_bf16_tn_blas_transposed_logical_k_tail.cpp)
endif()

if(HCU_GROUPED_GEMM_GFX936_SELECTED_SOURCES)
    target_sources(${TILE_EXAMPLE_GROUPED_GEMM}
        PRIVATE
            ${HCU_GROUPED_GEMM_GFX936_SELECTED_SOURCES}
            ${HCU_GROUPED_GEMM_BW_TN_DEVICE_ARGS_SOURCES})
    target_compile_definitions(${TILE_EXAMPLE_GROUPED_GEMM}
        PRIVATE CK_TILE_GROUPED_GEMM_ENABLE_GFX936_SELECTED)
endif()
if(GPU_TARGETS STREQUAL "gfx938" OR GPU_TARGETS STREQUAL "gfx946")
    add_grouped_gemm_fast_target(tile_example_grouped_gemm_fp8_fast CK_TILE_GROUPED_GEMM_FAST_FP8 common/grouped_gemm_fp8.cpp)
endif()
if(GPU_TARGETS STREQUAL "gfx938" OR GPU_TARGETS STREQUAL "gfx946")
    add_grouped_gemm_fast_target(tile_example_grouped_gemm_bf8_fast CK_TILE_GROUPED_GEMM_FAST_BF8 common/grouped_gemm_bf8.cpp)
endif()
add_grouped_gemm_fast_target(tile_example_grouped_gemm_int4_fast CK_TILE_GROUPED_GEMM_FAST_INT4 common/grouped_gemm_int4.cpp)

if(GPU_TARGETS MATCHES "gfx938|gfx946")
    set(HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS)
    if(GPU_TARGETS MATCHES "gfx938")
        list(APPEND HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS
             CK_TILE_HCU_QUANT_GEMM_GFX938=1)
    endif()
    if(GPU_TARGETS MATCHES "gfx946")
        list(APPEND HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS
             CK_TILE_HCU_QUANT_GEMM_GFX946=1)
    endif()

    add_executable(tile_example_grouped_gemm_quant_tensor EXCLUDE_FROM_ALL
        quant_grouped_gemm_tensor.cpp)
    target_compile_definitions(tile_example_grouped_gemm_quant_tensor
        PRIVATE ${HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS})

    add_executable(tile_example_grouped_gemm_quant_rowcol EXCLUDE_FROM_ALL
        quant_grouped_gemm_rowcol.cpp)
    target_compile_definitions(tile_example_grouped_gemm_quant_rowcol
        PRIVATE ${HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS})

    add_executable(tile_example_grouped_gemm_quant_blockwise EXCLUDE_FROM_ALL
        quant_grouped_gemm_blockwise.cpp)
    target_compile_definitions(tile_example_grouped_gemm_quant_blockwise
        PRIVATE ${HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS})

    add_custom_target(tile_example_grouped_gemm_quant_smoke
        COMMAND $<TARGET_FILE:tile_example_grouped_gemm_quant_tensor>
        COMMAND $<TARGET_FILE:tile_example_grouped_gemm_quant_rowcol>
        COMMAND $<TARGET_FILE:tile_example_grouped_gemm_quant_blockwise>
        DEPENDS
            tile_example_grouped_gemm_quant_tensor
            tile_example_grouped_gemm_quant_rowcol
            tile_example_grouped_gemm_quant_blockwise
        COMMENT "Running HCU ck_tile FP8/BF8 quant grouped GEMM smoke tests"
        VERBATIM)

    foreach(quant_mode tensor rowcol blockwise)
        add_test(NAME tile_example_grouped_gemm_quant_${quant_mode}_smoke
            COMMAND $<TARGET_FILE:tile_example_grouped_gemm_quant_${quant_mode}>)
        set_tests_properties(tile_example_grouped_gemm_quant_${quant_mode}_smoke
            PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;quant;smoke")
    endforeach()
endif()

# gfx938/gfx946 quant grouped-GEMM instances and the versioned device-args C ABI
# are CK-owned. Keep their heavy gemm_quant.hpp closure isolated from the
# existing non-quant provider archive.
if(GPU_TARGETS MATCHES "gfx938|gfx946")
    set(HCU_QUANT_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_MANIFEST
        ${CMAKE_CURRENT_LIST_DIR}/manifests/grouped_gemm_quant_device_args_provider_sources.txt)
    file(STRINGS ${HCU_QUANT_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_MANIFEST}
        HCU_QUANT_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_SOURCES
        REGEX "^[^#].+")
    set_source_files_properties(${HCU_QUANT_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_SOURCES}
        PROPERTIES LANGUAGE CXX)

    add_library(ck_tile_hcu_quant_grouped_gemm_device_args_providers STATIC EXCLUDE_FROM_ALL
        ${HCU_QUANT_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_SOURCES})
    target_include_directories(ck_tile_hcu_quant_grouped_gemm_device_args_providers
        PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    target_compile_definitions(ck_tile_hcu_quant_grouped_gemm_device_args_providers
        PRIVATE ${HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS})
    target_compile_options(ck_tile_hcu_quant_grouped_gemm_device_args_providers
        PRIVATE "-Wno-unused-template" "-Wno-unneeded-internal-declaration")
    set_target_properties(ck_tile_hcu_quant_grouped_gemm_device_args_providers
        PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(ck_tile_hcu_quant_grouped_gemm_device_args_providers
        PRIVATE
            "-fno-offload-uniform-block"
            "SHELL: -mllvm --lsr-drop-solution=1"
            "SHELL: -mllvm -enable-post-misched=0"
            "SHELL: -mllvm -amdgpu-early-inline-all=true"
            "-fno-gpu-rdc")

    add_library(ck_tile_hcu_quant_grouped_gemm STATIC EXCLUDE_FROM_ALL
        grouped_gemm_quant_device_args.cpp)
    target_include_directories(ck_tile_hcu_quant_grouped_gemm
        PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    target_compile_definitions(ck_tile_hcu_quant_grouped_gemm
        PRIVATE ${HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS})
    set_target_properties(ck_tile_hcu_quant_grouped_gemm
        PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(ck_tile_hcu_quant_grouped_gemm
        PRIVATE
            "-fno-offload-uniform-block"
            "SHELL: -mllvm --lsr-drop-solution=1"
            "SHELL: -mllvm -enable-post-misched=0"
            "SHELL: -mllvm -amdgpu-early-inline-all=true"
            "-fno-gpu-rdc")
    target_link_libraries(ck_tile_hcu_quant_grouped_gemm
        PUBLIC ck_tile_hcu_quant_grouped_gemm_device_args_providers)

    add_executable(tile_example_grouped_gemm_quant_device_args_smoke EXCLUDE_FROM_ALL
        tests/grouped_gemm_quant_device_args_smoke.cpp)
    target_compile_definitions(tile_example_grouped_gemm_quant_device_args_smoke
        PRIVATE ${HCU_QUANT_GROUPED_GEMM_ARCH_DEFINITIONS})
    target_link_libraries(tile_example_grouped_gemm_quant_device_args_smoke
        PRIVATE ck_tile_hcu_quant_grouped_gemm)
    add_test(NAME tile_example_grouped_gemm_quant_device_args_smoke
        COMMAND $<TARGET_FILE:tile_example_grouped_gemm_quant_device_args_smoke>)
    set_tests_properties(tile_example_grouped_gemm_quant_device_args_smoke
        PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;quant;device_args;smoke")
endif()

add_library(ck_tile_hcu_grouped_gemm_bf16 STATIC EXCLUDE_FROM_ALL
    grouped_gemm.cpp
    grouped_gemm_device_args.cpp
    instances/common/grouped_gemm_fp16.cpp
    instances/common/grouped_gemm_fp16_registry_nn.cpp
    instances/common/grouped_gemm_fp16_registry_nt.cpp
    instances/common/grouped_gemm_fp16_registry_tn.cpp
    instances/common/grouped_gemm_bf16.cpp
    instances/common/grouped_gemm_bf16_registry_nn.cpp
    instances/common/grouped_gemm_bf16_registry_nt.cpp
    instances/common/grouped_gemm_bf16_registry_tn.cpp
    instances/common/grouped_gemm_gfx936_fp16.cpp
    instances/common/grouped_gemm_gfx936_bf16.cpp
    ${HCU_GROUPED_GEMM_BW_TN_DEVICE_ARGS_SOURCES}
    ${HCU_GROUPED_GEMM_GFX936_SELECTED_SOURCES}
)
set(HCU_GROUPED_GEMM_RDC_BUILD OFF)
if(CMAKE_CXX_FLAGS MATCHES "(^| )-fgpu-rdc( |$)")
    set(HCU_GROUPED_GEMM_RDC_BUILD ON)
endif()

# Match the HCU production code-generation contract used by the existing
# grouped-GEMM consumer.  These options are target-local: they affect only the
# public grouped-GEMM archives and do not change CK-wide compilation policy.
# Keep RDC an explicit opt-in because the validated non-RDC provider objects
# avoid the register spill observed at the integration boundary.
function(ck_tile_hcu_grouped_gemm_apply_codegen target_name)
    target_compile_options(${target_name}
        PRIVATE
            "-fno-offload-uniform-block"
            "SHELL: -mllvm --lsr-drop-solution=1"
            "SHELL: -mllvm -enable-post-misched=0"
            "SHELL: -mllvm -amdgpu-early-inline-all=true")
    if(NOT HCU_GROUPED_GEMM_RDC_BUILD)
        target_compile_options(${target_name} PRIVATE "-fno-gpu-rdc")
    endif()
endfunction()

# Compile the exact CK-owned provider manifest as its own archive. Consumers
# such as Primus compile these same sources, whose DEVICE_ARGS_ONLY and
# REGISTRY_ONLY wrappers keep the new device-args closure independent from the
# retained host-descriptor ABI translation units below.
set(HCU_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_MANIFEST
    ${CMAKE_CURRENT_LIST_DIR}/manifests/grouped_gemm_device_args_provider_sources.txt)
file(STRINGS ${HCU_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_MANIFEST}
    HCU_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_SOURCES
    REGEX "^[^#].+")
set_source_files_properties(${HCU_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_SOURCES}
    PROPERTIES LANGUAGE CXX)
add_library(ck_tile_hcu_grouped_gemm_device_args_providers STATIC EXCLUDE_FROM_ALL
    ${HCU_GROUPED_GEMM_DEVICE_ARGS_PROVIDER_SOURCES})
target_include_directories(ck_tile_hcu_grouped_gemm_device_args_providers
    PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_compile_definitions(ck_tile_hcu_grouped_gemm_device_args_providers
    PRIVATE
        CK_TILE_GROUPED_GEMM_FAST_BUILD
        CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY)
if(GPU_TARGETS MATCHES "gfx936")
    target_compile_definitions(ck_tile_hcu_grouped_gemm_device_args_providers
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX936)
endif()
if(GPU_TARGETS MATCHES "gfx938")
    target_compile_definitions(ck_tile_hcu_grouped_gemm_device_args_providers
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX938)
endif()
target_compile_options(ck_tile_hcu_grouped_gemm_device_args_providers
    PRIVATE "-Wno-unused-template" "-Wno-unneeded-internal-declaration")
set_target_properties(ck_tile_hcu_grouped_gemm_device_args_providers
    PROPERTIES POSITION_INDEPENDENT_CODE ON)
ck_tile_hcu_grouped_gemm_apply_codegen(ck_tile_hcu_grouped_gemm_device_args_providers)
set_source_files_properties(
    ${HCU_GROUPED_GEMM_BW_TN_DEVICE_ARGS_SOURCES}
    ${HCU_GROUPED_GEMM_GFX936_SELECTED_SOURCES}
    PROPERTIES
        COMPILE_OPTIONS "-Wno-unused-template;-Wno-unneeded-internal-declaration")
# ---------------------------------------------------------------------------
# v7 BF16 NN / TN kernels as precompiled CK instances.
#
# These two translation units are the instance entries (see their headers): the
# whole kernel body lives in ck_tile headers (gemm_pipeline_v7_uniform.hpp +
# grouped_gemm_v7_uniform_epilogue.hpp, instantiated through GroupedGemmKernel by
# grouped_gemm_v7_uniform_launch.hpp). They are NOT part of
# manifests/grouped_gemm_device_args_provider_sources.txt on purpose: the v7 pipelines
# were tuned under an explicit codegen contract -- the flags below (in
# particular the VGPR budget that a wrapping tile loop or a generic-pointer
# kargs read would break) -- and a consumer that compiles the manifest itself
# would silently drop that contract. The archive carries the flags with it, and
# any consumer of the manifest that wants these instances must extend its own
# compile options to match.
if(GPU_TARGETS MATCHES "gfx936")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_LIST_DIR}/manifests/grouped_gemm_v7_v8_device_args_provider_sources.txt)
    file(STRINGS
        ${CMAKE_CURRENT_LIST_DIR}/manifests/grouped_gemm_v7_v8_device_args_provider_sources.txt
        HCU_GROUPED_GEMM_V7_V8_DEVICE_ARGS_SOURCES REGEX "^[^#].+")
    add_library(ck_tile_hcu_grouped_gemm_v7_v8_bf16 STATIC EXCLUDE_FROM_ALL
        ${HCU_GROUPED_GEMM_V7_V8_DEVICE_ARGS_SOURCES})
    target_include_directories(ck_tile_hcu_grouped_gemm_v7_v8_bf16
        PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    # No -D__gfx936__ here: the device pass defines the arch macro itself for
    # --offload-arch=gfx936, and a fat binary building this target for gfx938
    # as well must see gfx938, not a forced gfx936. The pipeline's
    # CACHE_SWIZZLE descriptor bit (word1 bit 30) keys off
    # `__gfx936__ || __gfx938__`, so it stays live either way.
    target_compile_options(ck_tile_hcu_grouped_gemm_v7_v8_bf16
        PRIVATE
            "SHELL: -mllvm -support-768-vgprs=true"
            "SHELL: -mllvm -disable-machine-sink"
            "SHELL: -mllvm -disable-code-sink"
            "SHELL: -mllvm -amdgpu-enable-rewrite-partial-reg-uses=false"
            "SHELL: -mllvm -allow-gvn-convergent-call=true"
            "SHELL: -mllvm -disallow-uniform-vmed3-combine=true"
            "SHELL: -mllvm -hcu-pre-emit-load-store-opt=false"
            "SHELL: -mllvm -amdgpu-early-inline-all=true"
            "SHELL: -mllvm -amdgpu-function-calls=false"
            "-fno-finite-math-only"
            "-Wno-unused-result")
    # -mcode-object-version=5 and --gpu-max-threads-per-block=256 from the
    # reference harness are deliberately NOT copied: the first is a module ABI
    # choice this build already makes globally, and the second states 256
    # threads while these kernels launch 512.
    set_target_properties(ck_tile_hcu_grouped_gemm_v7_v8_bf16
        PROPERTIES POSITION_INDEPENDENT_CODE ON)

    include(manifests/grouped_gemm_gfx936_bf16_nt_providers.cmake)
    add_library(ck_tile_hcu_grouped_gemm_small_m_bf16 STATIC EXCLUDE_FROM_ALL
        ${HCU_GROUPED_GEMM_SMALL_M_SOURCES})
    target_include_directories(ck_tile_hcu_grouped_gemm_small_m_bf16
        PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    set_target_properties(ck_tile_hcu_grouped_gemm_small_m_bf16
        PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(ck_tile_hcu_grouped_gemm_small_m_bf16 PRIVATE
        ${HCU_GROUPED_GEMM_BF16_NT_CODEGEN})

    add_library(ck_tile_hcu_grouped_gemm_prefill_wasp STATIC EXCLUDE_FROM_ALL
        ${HCU_GROUPED_GEMM_PREFILL_SOURCES})
    target_include_directories(ck_tile_hcu_grouped_gemm_prefill_wasp
        PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    set_target_properties(ck_tile_hcu_grouped_gemm_prefill_wasp
        PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(ck_tile_hcu_grouped_gemm_prefill_wasp PRIVATE
        ${HCU_GROUPED_GEMM_BF16_NT_CODEGEN})

    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_LIST_DIR}/manifests/grouped_gemm_decode_device_args_provider_sources.txt)
    file(STRINGS ${CMAKE_CURRENT_LIST_DIR}/manifests/grouped_gemm_decode_device_args_provider_sources.txt
        HCU_GROUPED_GEMM_DECODE_SOURCES REGEX "^[^#].+")
    add_library(ck_tile_hcu_grouped_gemm_decode_bf16 STATIC EXCLUDE_FROM_ALL
        ${HCU_GROUPED_GEMM_DECODE_SOURCES})
    set_target_properties(ck_tile_hcu_grouped_gemm_decode_bf16
        PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(ck_tile_hcu_grouped_gemm_decode_bf16 PRIVATE
        "SHELL: -mllvm -support-768-vgprs=true" "-Rpass-analysis=kernel-resource-usage")
    ck_tile_hcu_grouped_gemm_apply_codegen(ck_tile_hcu_grouped_gemm_decode_bf16)
    target_link_libraries(ck_tile_hcu_grouped_gemm_bf16 PUBLIC ck_tile_hcu_grouped_gemm_decode_bf16)
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16 PRIVATE
        CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_DECODE_BF16)
endif()

target_include_directories(ck_tile_hcu_grouped_gemm_bf16 PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
    PRIVATE
        CK_TILE_EXAMPLE_NO_MAIN
        CK_TILE_GROUPED_GEMM_FAST_BUILD
        CK_TILE_GROUPED_GEMM_FAST_RC_ONLY
        CK_TILE_GROUPED_GEMM_FAST_FP16
        CK_TILE_GROUPED_GEMM_FAST_BF16
        CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY)
if(HCU_GROUPED_GEMM_RDC_BUILD)
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_RDC_BUILD)
endif()
ck_tile_hcu_grouped_gemm_apply_default_route_disables(ck_tile_hcu_grouped_gemm_bf16)
if(GPU_TARGETS MATCHES "gfx936")
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX936)
    # Device-args providers always compile the gfx936 BF16-NN promoted
    # kernels. Open the matching C ABI dispatch even in gfx936;gfx938 fat
    # binaries so selector InstanceId 1001/1002 is not left undispatchable.
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_GFX936_PROMOTED)
endif()
if(GPU_TARGETS MATCHES "gfx938")
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_REGISTRY_GFX938)
endif()
if(HCU_GROUPED_GEMM_GFX936_SELECTED_SOURCES)
    # Keep gfx936-only host-descriptor declarations and link providers paired.
    # In particular, a gfx938-only build has an empty selected source list and
    # must not make grouped_gemm.cpp reference the gfx936 selected entry points.
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE CK_TILE_GROUPED_GEMM_ENABLE_GFX936_SELECTED)
endif()
if(HCU_GROUPED_GEMM_BW_TN_DEVICE_ARGS_SOURCES)
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_BW_TN)
endif()
set_target_properties(ck_tile_hcu_grouped_gemm_bf16 PROPERTIES POSITION_INDEPENDENT_CODE ON)
ck_tile_hcu_grouped_gemm_apply_codegen(ck_tile_hcu_grouped_gemm_bf16)
target_link_libraries(ck_tile_hcu_grouped_gemm_bf16
    PUBLIC ck_tile_hcu_grouped_gemm_device_args_providers)
if(TARGET ck_tile_hcu_grouped_gemm_v7_v8_bf16)
    # Pair the dispatch (grouped_gemm_device_args.cpp) and the selector route
    # with the entries this archive actually provides: an arch build without
    # them must not name InstanceId 5000/5001, exactly like the promoted-NN
    # instances above.
    target_link_libraries(ck_tile_hcu_grouped_gemm_bf16
        PUBLIC ck_tile_hcu_grouped_gemm_v7_v8_bf16)
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_V7_V8_BF16)
endif()
if(TARGET ck_tile_hcu_grouped_gemm_small_m_bf16)
    target_link_libraries(ck_tile_hcu_grouped_gemm_bf16
        PUBLIC ck_tile_hcu_grouped_gemm_small_m_bf16)
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE ${HCU_GROUPED_GEMM_SMALL_M_DEFINITION})
endif()
if(TARGET ck_tile_hcu_grouped_gemm_prefill_wasp)
    target_link_libraries(ck_tile_hcu_grouped_gemm_bf16
        PUBLIC ck_tile_hcu_grouped_gemm_prefill_wasp)
    target_compile_definitions(ck_tile_hcu_grouped_gemm_bf16
        PRIVATE ${HCU_GROUPED_GEMM_PREFILL_DEFINITION})
endif()

# Unified INT8 NN/NT row/column scale device-args v2 integration.
add_library(ck_tile_hcu_grouped_gemm_int8 STATIC EXCLUDE_FROM_ALL
    grouped_gemm_w8a8_int8_device_args.cpp
)
set_target_properties(ck_tile_hcu_grouped_gemm_int8 PROPERTIES POSITION_INDEPENDENT_CODE ON)
ck_tile_hcu_grouped_gemm_apply_codegen(ck_tile_hcu_grouped_gemm_int8)
if(GPU_TARGETS MATCHES "gfx936")
    set(HCU_GROUPED_GEMM_W8A8_INT8_NN_PROVIDER_MANIFEST
        ${CMAKE_CURRENT_LIST_DIR}/manifests/grouped_gemm_w8a8_int8_nn_device_args_provider_sources.txt)
    file(STRINGS ${HCU_GROUPED_GEMM_W8A8_INT8_NN_PROVIDER_MANIFEST}
        HCU_GROUPED_GEMM_W8A8_INT8_NN_PROVIDER_SOURCES REGEX "^[^#].+")
    add_library(ck_tile_hcu_grouped_gemm_w8a8_int8_nn STATIC EXCLUDE_FROM_ALL
        ${HCU_GROUPED_GEMM_W8A8_INT8_NN_PROVIDER_SOURCES})
    set_target_properties(ck_tile_hcu_grouped_gemm_w8a8_int8_nn
        PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(NOT HCU_GROUPED_GEMM_RDC_BUILD)
        target_compile_options(ck_tile_hcu_grouped_gemm_w8a8_int8_nn PRIVATE "-fno-gpu-rdc")
    endif()
    target_link_libraries(ck_tile_hcu_grouped_gemm_int8
        PUBLIC ck_tile_hcu_grouped_gemm_w8a8_int8_nn)
    target_compile_definitions(ck_tile_hcu_grouped_gemm_int8
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_INT8_NN=1)
endif()

if(GPU_TARGETS MATCHES "gfx936")
    set(HCU_GROUPED_GEMM_W8A8_INT8_NT_PROVIDER_MANIFEST
        ${CMAKE_CURRENT_LIST_DIR}/manifests/grouped_gemm_w8a8_int8_nt_device_args_provider_sources.txt)
    file(STRINGS ${HCU_GROUPED_GEMM_W8A8_INT8_NT_PROVIDER_MANIFEST}
        HCU_GROUPED_GEMM_W8A8_INT8_NT_PROVIDER_SOURCES REGEX "^[^#].+")
    set_source_files_properties(${HCU_GROUPED_GEMM_W8A8_INT8_NT_PROVIDER_SOURCES}
        PROPERTIES LANGUAGE CXX)
    add_library(ck_tile_hcu_grouped_gemm_w8a8_int8_nt STATIC EXCLUDE_FROM_ALL
        ${HCU_GROUPED_GEMM_W8A8_INT8_NT_PROVIDER_SOURCES})
    target_include_directories(ck_tile_hcu_grouped_gemm_w8a8_int8_nt
        PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    target_compile_definitions(ck_tile_hcu_grouped_gemm_w8a8_int8_nt
        PRIVATE CK_ENABLE_INT8 CK_EXPERIMENTAL_BIT_INT_EXTENSION)
    target_compile_options(ck_tile_hcu_grouped_gemm_w8a8_int8_nt
        PRIVATE
            -Wno-global-constructors
            -Wno-switch-enum
            -Wno-undefined-reinterpret-cast
            -Wno-sign-compare
            -Wno-unused-parameter
            "SHELL: -mllvm -support-768-vgprs=true")
    ck_tile_hcu_grouped_gemm_apply_codegen(ck_tile_hcu_grouped_gemm_w8a8_int8_nt)
    set_target_properties(ck_tile_hcu_grouped_gemm_w8a8_int8_nt
        PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(ck_tile_hcu_grouped_gemm_int8
        PUBLIC ck_tile_hcu_grouped_gemm_w8a8_int8_nt)
    target_compile_definitions(ck_tile_hcu_grouped_gemm_int8
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_HAS_W8A8_INT8_NT=1)
endif()

add_library(ck_tile_hcu_grouped_gemm INTERFACE)
target_link_libraries(ck_tile_hcu_grouped_gemm
    INTERFACE
        ck_tile_hcu_grouped_gemm_bf16
        ck_tile_hcu_grouped_gemm_int8)

# Minimal consumer-independent library used by the public C ABI matrix. It
# deliberately excludes all default-off Phase316/317 candidate TUs so generic
# NT/NN/TN fallback coverage cannot accidentally resolve an experiment symbol.
add_library(ck_tile_hcu_grouped_gemm_generic STATIC EXCLUDE_FROM_ALL
    grouped_gemm.cpp
    instances/common/grouped_gemm_fp16.cpp
    instances/common/grouped_gemm_bf16.cpp
    instances/common/grouped_gemm_gfx936_fp16.cpp
    instances/common/grouped_gemm_gfx936_bf16.cpp
)
target_include_directories(ck_tile_hcu_grouped_gemm_generic PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_compile_definitions(ck_tile_hcu_grouped_gemm_generic
    PRIVATE
        CK_TILE_EXAMPLE_NO_MAIN
        CK_TILE_GROUPED_GEMM_FAST_BUILD
        CK_TILE_GROUPED_GEMM_FAST_RC_ONLY
        CK_TILE_GROUPED_GEMM_FAST_FP16
        CK_TILE_GROUPED_GEMM_FAST_BF16)
set_target_properties(ck_tile_hcu_grouped_gemm_generic
    PROPERTIES POSITION_INDEPENDENT_CODE ON)
ck_tile_hcu_grouped_gemm_apply_codegen(ck_tile_hcu_grouped_gemm_generic)

add_executable(tile_example_grouped_gemm_c_api_smoke EXCLUDE_FROM_ALL
    tests/grouped_gemm_c_api_smoke.cpp
)
target_link_libraries(tile_example_grouped_gemm_c_api_smoke
    PRIVATE ck_tile_hcu_grouped_gemm_generic)

# Production-selector variant of the exact same 60-case public C ABI matrix.
# On gfx936 it links the promoted selected instances; on gfx938 the selected
# source list is empty and the architecture-specific generic portfolio stays
# unchanged.
add_executable(tile_example_grouped_gemm_c_api_selected_smoke EXCLUDE_FROM_ALL
    tests/grouped_gemm_c_api_smoke.cpp
)
target_link_libraries(tile_example_grouped_gemm_c_api_selected_smoke
    PRIVATE ck_tile_hcu_grouped_gemm)

# This smoke validates the gfx936-only host-descriptor selected path and its
# same-ELF rollback. Other architectures have no selected path to exercise.
if(GPU_TARGETS MATCHES "gfx936")
    add_executable(tile_example_grouped_gemm_c_api_tn_logical_k_tail_smoke EXCLUDE_FROM_ALL
        tests/grouped_gemm_c_api_tn_logical_k_tail_smoke.cpp
    )
    target_link_libraries(tile_example_grouped_gemm_c_api_tn_logical_k_tail_smoke
        PRIVATE ck_tile_hcu_grouped_gemm)
endif()

# Unified correctness + performance driver for the v7/v8 BF16 NN/TN instances
# and the WASP BF16 NT pipeline. --layout selects the corresponding kernel
# family: NN -> v7, TN -> v8, NT -> WASP.
if(TARGET ck_tile_hcu_grouped_gemm_v7_v8_bf16)
    add_executable(tile_example_grouped_gemm_fused_test EXCLUDE_FROM_ALL
        tests/grouped_gemm_fused_test.cpp)
    target_include_directories(tile_example_grouped_gemm_fused_test
        PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    target_compile_definitions(tile_example_grouped_gemm_fused_test
        PRIVATE CK_TILE_GROUPED_GEMM_FAST_BUILD)
    target_link_libraries(tile_example_grouped_gemm_fused_test
        PRIVATE ck_tile_hcu_grouped_gemm)
    # Optional hipBLASLt correctness/performance references for both backends.
    set(HIPBLASLT_INSTALL "/root/workspace/hipblaslt-install-0820/hipblaslt-install"
        CACHE PATH "hipBLASLt install root for grouped-GEMM fused tests")
    if(EXISTS "${HIPBLASLT_INSTALL}/include/hipblaslt/hipblaslt.h" AND
       EXISTS "${HIPBLASLT_INSTALL}/lib/libhipblaslt.so")
        target_include_directories(tile_example_grouped_gemm_fused_test
            SYSTEM PRIVATE ${HIPBLASLT_INSTALL}/include)
        target_link_libraries(tile_example_grouped_gemm_fused_test
            PRIVATE ${HIPBLASLT_INSTALL}/lib/libhipblaslt.so)
        set_target_properties(tile_example_grouped_gemm_fused_test
            PROPERTIES BUILD_RPATH "${HIPBLASLT_INSTALL}/lib"
                       INSTALL_RPATH "${HIPBLASLT_INSTALL}/lib")
        target_compile_definitions(tile_example_grouped_gemm_fused_test
            PRIVATE
                CK_TILE_V7_TEST_HAS_HIPBLASLT
                CK_TILE_GROUPED_GEMM_WASP_HAS_HIPBLASLT)
    endif()
    add_test(NAME tile_example_grouped_gemm_fused_test
        COMMAND $<TARGET_FILE:tile_example_grouped_gemm_fused_test>
                --layout=NN --m=512 --n=512 --k=256
                --groups=4 --iters=5 --warmup=2)
    set_tests_properties(tile_example_grouped_gemm_fused_test
        PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;v7;correctness;perf")

    # Explicit diagnostic instrumentation options for the WASP backend.
    option(CK_TILE_GROUPED_GEMM_WASP_EPI_CYCLE_COUNT
        "Instrument per-consumer Wasp epilogue cycles in the fused test" OFF)
    if(CK_TILE_GROUPED_GEMM_WASP_EPI_CYCLE_COUNT)
        target_compile_definitions(tile_example_grouped_gemm_fused_test
            PRIVATE CK_TILE_GROUPED_GEMM_WASP_EPI_CYCLE_COUNT)
    endif()
    option(CK_TILE_GROUPED_GEMM_WASP_VMEM_WAIT_COUNT
        "Instrument one steady-state Wasp producer/consumer VMEM wait per wave" OFF)
    if(CK_TILE_GROUPED_GEMM_WASP_VMEM_WAIT_COUNT)
        target_compile_definitions(tile_example_grouped_gemm_fused_test
            PRIVATE CK_TILE_GROUPED_GEMM_WASP_VMEM_WAIT_COUNT)
    endif()
    option(CK_TILE_GROUPED_GEMM_WASP_REVERSE_CTA_ORDER
        "Diagnostic: reverse Wasp CTA-to-tile mapping without changing tile work" OFF)
    if(CK_TILE_GROUPED_GEMM_WASP_REVERSE_CTA_ORDER)
        target_compile_definitions(tile_example_grouped_gemm_fused_test
            PRIVATE CK_TILE_GROUPED_GEMM_WASP_REVERSE_CTA_ORDER)
    endif()
endif()
# Host-only Phase-1 selector/contract test. This target deliberately does not
# link a grouped-GEMM provider, so adding it cannot alter a device launch.
add_executable(tile_example_grouped_gemm_selector_test EXCLUDE_FROM_ALL
    tests/grouped_gemm_selector_test.cpp
)
add_test(NAME tile_example_grouped_gemm_selector_test
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_selector_test>)
set_tests_properties(tile_example_grouped_gemm_selector_test
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;selector")

# Host-only quant contract/selector test. It covers the reported gfx938
# group-count-sensitive cases without linking or launching a device provider.
add_executable(tile_example_grouped_gemm_quant_selector_test EXCLUDE_FROM_ALL
    tests/grouped_gemm_quant_selector_test.cpp)
add_test(NAME tile_example_grouped_gemm_quant_selector_test
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_quant_selector_test>)
set_tests_properties(tile_example_grouped_gemm_quant_selector_test
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;quant;selector")

add_custom_target(tile_example_grouped_gemm_quant_device_args_c_header_smoke
    COMMAND ${CMAKE_C_COMPILER}
            -std=c11
            -Wall
            -Wextra
            -Werror
            -I${PROJECT_SOURCE_DIR}/include
            -c
            ${CMAKE_CURRENT_LIST_DIR}/tests/grouped_gemm_quant_device_args_c_header_smoke.c
            -o
            ${CMAKE_CURRENT_BINARY_DIR}/grouped_gemm_quant_device_args_c_header_smoke.o
    COMMENT "Compiling quant grouped-GEMM device-args public header as C11"
    VERBATIM)

# Compile the installed device-args header as strict C11, independently of
# every C++ implementation header and the directory-level HIP compile flags.
add_custom_target(tile_example_grouped_gemm_device_args_c_header_smoke
    COMMAND ${CMAKE_C_COMPILER}
            -std=c11
            -Wall
            -Wextra
            -Werror
            -I${PROJECT_SOURCE_DIR}/include
            -fsyntax-only
            ${CMAKE_CURRENT_LIST_DIR}/tests/grouped_gemm_device_args_c_header_smoke.c
    COMMENT "Compiling grouped-GEMM device-args v1 header as pure C11"
    VERBATIM)

add_executable(tile_example_grouped_gemm_device_args_query_test EXCLUDE_FROM_ALL
    tests/grouped_gemm_device_args_query_test.cpp)
ck_tile_hcu_grouped_gemm_apply_default_route_disables(
    tile_example_grouped_gemm_device_args_query_test)
target_link_libraries(tile_example_grouped_gemm_device_args_query_test
    PRIVATE ck_tile_hcu_grouped_gemm)
if(TARGET ck_tile_hcu_grouped_gemm_decode_bf16)
    target_compile_definitions(tile_example_grouped_gemm_device_args_query_test
        PRIVATE CK_TILE_TEST_BF16_NN_DECODE_PROVIDERS)
endif()
if(HCU_GROUPED_GEMM_RDC_BUILD)
    target_compile_definitions(tile_example_grouped_gemm_device_args_query_test
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_RDC_BUILD)
endif()
add_test(NAME tile_example_grouped_gemm_device_args_query_test
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_device_args_query_test>)
set_tests_properties(tile_example_grouped_gemm_device_args_query_test
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;device_args;selector")

add_executable(tile_example_grouped_gemm_device_args_smoke EXCLUDE_FROM_ALL
    tests/grouped_gemm_device_args_smoke.cpp)
target_link_libraries(tile_example_grouped_gemm_device_args_smoke
    PRIVATE ck_tile_hcu_grouped_gemm)
if(HCU_GROUPED_GEMM_RDC_BUILD)
    target_compile_definitions(tile_example_grouped_gemm_device_args_smoke
        PRIVATE CK_TILE_GROUPED_GEMM_DEVICE_ARGS_RDC_BUILD)
endif()
add_test(NAME tile_example_grouped_gemm_device_args_smoke
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_device_args_smoke>)
set_tests_properties(tile_example_grouped_gemm_device_args_smoke
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;device_args;correctness;smoke")

add_executable(tile_example_grouped_gemm_fp32_accumulate_test EXCLUDE_FROM_ALL
    tests/grouped_gemm_fp32_accumulate_test.cpp)
target_link_libraries(tile_example_grouped_gemm_fp32_accumulate_test
    PRIVATE ck_tile_hcu_grouped_gemm)
add_test(NAME tile_example_grouped_gemm_fp32_accumulate_test
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_fp32_accumulate_test>)
set_tests_properties(tile_example_grouped_gemm_fp32_accumulate_test
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;device_args;correctness")

# 可参数化的生产调用示例：复用 Primus 使用的 versioned device-args ABI，
# 运行时只选择 CK 已经预编译的 stable InstanceId。普通模式用 dlopen 加载 BLAS；
# FP32 对照可选链接 hipBLASLt GroupedGemm，两者均只用于 benchmark。
# 单独编译 gfx936 和 gfx938 共用的 beta=0 对照，只链接到 benchmark。
add_library(ck_tile_hcu_grouped_gemm_fp32_write_control OBJECT EXCLUDE_FROM_ALL
    instances/grouped_gemm_fp32_overwrite_control.cpp)
target_include_directories(ck_tile_hcu_grouped_gemm_fp32_write_control
    PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_compile_options(ck_tile_hcu_grouped_gemm_fp32_write_control
    PRIVATE "-Wno-unused-template" "-Wno-unneeded-internal-declaration")
ck_tile_hcu_grouped_gemm_apply_codegen(ck_tile_hcu_grouped_gemm_fp32_write_control)

add_executable(tile_example_grouped_gemm_device_args_benchmark EXCLUDE_FROM_ALL
    benchmarks/grouped_gemm_device_args_benchmark.cpp
    $<TARGET_OBJECTS:ck_tile_hcu_grouped_gemm_fp32_write_control>)
target_link_libraries(tile_example_grouped_gemm_device_args_benchmark
    PRIVATE ck_tile_hcu_grouped_gemm ${CMAKE_DL_LIBS})
option(CK_GROUPED_GEMM_BENCHMARK_FP32_HIPBLASLT
    "Enable the native hipBLASLt Grouped GEMM FP32 comparison in the device-args benchmark" OFF)
if(CK_GROUPED_GEMM_BENCHMARK_FP32_HIPBLASLT)
    find_package(hipblaslt REQUIRED CONFIG)
    target_compile_definitions(tile_example_grouped_gemm_device_args_benchmark
        PRIVATE CK_GROUPED_GEMM_BENCHMARK_FP32_HIPBLASLT)
    target_link_libraries(tile_example_grouped_gemm_device_args_benchmark PRIVATE roc::hipblaslt)
endif()

# 若需要让编译期头文件也严格跟随 Primus 的 hipBLASLt 安装，可在配置时设置
# -DCK_GROUPED_GEMM_HIPBLASLT_ROOT=...；未设置时继续使用工具链自带头文件。
set(CK_GROUPED_GEMM_HIPBLASLT_ROOT "" CACHE PATH
    "hipBLASLt install root used only by the grouped GEMM benchmark example")
if(NOT CK_GROUPED_GEMM_HIPBLASLT_ROOT AND DEFINED ENV{HIPBLASLT_ROOT})
    set(CK_GROUPED_GEMM_HIPBLASLT_ROOT "$ENV{HIPBLASLT_ROOT}")
endif()
if(CK_GROUPED_GEMM_HIPBLASLT_ROOT)
    target_include_directories(tile_example_grouped_gemm_device_args_benchmark SYSTEM
        PRIVATE "${CK_GROUPED_GEMM_HIPBLASLT_ROOT}/include")
endif()

add_executable(tile_example_grouped_gemm_w8a8_int8_nt_selector_test EXCLUDE_FROM_ALL
    tests/grouped_gemm_w8a8_int8_nt_selector_test.cpp)
add_test(NAME tile_example_grouped_gemm_w8a8_int8_nt_selector_test
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_w8a8_int8_nt_selector_test>)
set_tests_properties(tile_example_grouped_gemm_w8a8_int8_nt_selector_test
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;w8a8_int8_nt;selector")

add_executable(tile_example_grouped_gemm_benchmark EXCLUDE_FROM_ALL
    benchmarks/grouped_gemm_benchmark.cpp)
target_link_libraries(tile_example_grouped_gemm_benchmark
    PRIVATE ck_tile_hcu_grouped_gemm ${CMAKE_DL_LIBS})
if(CK_GROUPED_GEMM_HIPBLASLT_ROOT)
    target_include_directories(tile_example_grouped_gemm_benchmark SYSTEM
        PRIVATE "${CK_GROUPED_GEMM_HIPBLASLT_ROOT}/include")
endif()

add_executable(tile_example_grouped_gemm_bf16_fast EXCLUDE_FROM_ALL
    benchmarks/grouped_gemm_benchmark.cpp)
target_compile_definitions(tile_example_grouped_gemm_bf16_fast
    PRIVATE CK_TILE_GROUPED_GEMM_BENCH_BF16_ONLY)
target_link_libraries(tile_example_grouped_gemm_bf16_fast
    PRIVATE ck_tile_hcu_grouped_gemm_bf16 ${CMAKE_DL_LIBS})

add_executable(tile_example_grouped_gemm_int8_fast EXCLUDE_FROM_ALL
    benchmarks/grouped_gemm_benchmark.cpp)
target_compile_definitions(tile_example_grouped_gemm_int8_fast
    PRIVATE CK_TILE_GROUPED_GEMM_BENCH_INT8_ONLY)
target_link_libraries(tile_example_grouped_gemm_int8_fast
    PRIVATE ck_tile_hcu_grouped_gemm_int8 ${CMAKE_DL_LIBS})

add_executable(tile_example_grouped_gemm_wasp_traversal_test EXCLUDE_FROM_ALL
    tests/grouped_gemm_wasp_traversal_test.cpp)
add_test(NAME tile_example_grouped_gemm_wasp_traversal_test
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_wasp_traversal_test>)
set_tests_properties(tile_example_grouped_gemm_wasp_traversal_test
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;wasp")
if(TARGET ck_tile_hcu_grouped_gemm_small_m_bf16)
    add_executable(tile_example_grouped_gemm_small_m_test EXCLUDE_FROM_ALL
        tests/grouped_gemm_small_m_test.cpp)
    target_compile_options(tile_example_grouped_gemm_small_m_test PRIVATE ${HCU_GROUPED_GEMM_BF16_NT_CODEGEN})
    add_test(NAME tile_example_grouped_gemm_small_m_test
        COMMAND $<TARGET_FILE:tile_example_grouped_gemm_small_m_test>)
    set_tests_properties(tile_example_grouped_gemm_small_m_test
        PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;small_m;correctness")
    add_executable(tile_example_grouped_gemm_small_m_capi_test EXCLUDE_FROM_ALL
        tests/grouped_gemm_small_m_capi_test.cpp)
    target_link_libraries(tile_example_grouped_gemm_small_m_capi_test
        PRIVATE ck_tile_hcu_grouped_gemm)
    add_test(NAME tile_example_grouped_gemm_small_m_capi_test
        COMMAND $<TARGET_FILE:tile_example_grouped_gemm_small_m_capi_test>)
    set_tests_properties(tile_example_grouped_gemm_small_m_capi_test
        PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;small_m;device_args;correctness")
endif()

# CTest 仅覆盖 CK device-args 小 shape；系统 BLAS 路径和性能矩阵由用户显式运行，
# 避免常规 correctness 测试依赖某个特定 BLAS 安装位置。
add_test(NAME tile_example_grouped_gemm_device_args_benchmark_smoke
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_device_args_benchmark>
            --m=128 --n=128 --k=128 --groups=2
            --dtype=fp16 --layout=NT --backend=ck
            --time=0 --correctness-repeats=1)
set_tests_properties(tile_example_grouped_gemm_device_args_benchmark_smoke
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;device_args;example;smoke")

if(GPU_TARGETS MATCHES "gfx936")
    foreach(layout IN ITEMS NN NT)
        foreach(output_dtype IN ITEMS bf16 fp16)
            set(test_name tile_example_grouped_gemm_device_args_int8_${layout}_${output_dtype})
            add_test(NAME ${test_name}
                COMMAND $<TARGET_FILE:tile_example_grouped_gemm_device_args_benchmark>
                        --dtype=int8 --layout=${layout} --output-dtype=${output_dtype}
                        --scale=rowcol --backend=ck --m=32 --n=256 --k=512 --groups=4
                        --time=0 --correctness-repeats=1)
            set_tests_properties(${test_name} PROPERTIES
                LABELS "hcu;ck_tile;grouped_gemm;device_args;int8;example;smoke")
        endforeach()
    endforeach()
endif()

# 通用 ragged frontend smoke：不包含任何 consumer workload 名称。NT/NN 将
# group lengths 解释为 M，TN 将其解释为 K；capacity 与 logical lengths 分离。
add_test(NAME tile_example_grouped_gemm_device_args_benchmark_ragged_m_smoke
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_device_args_benchmark>
            --m=129 --n=129 --k=129
            --group-lengths=65,0,129 --variable-capacity=256
            --allow-empty-groups=1
            --dtype=bf16 --layout=NN --backend=ck
            --time=0 --correctness-repeats=1)
set_tests_properties(tile_example_grouped_gemm_device_args_benchmark_ragged_m_smoke
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;device_args;ragged;example;smoke")

add_test(NAME tile_example_grouped_gemm_device_args_benchmark_ragged_k_smoke
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_device_args_benchmark>
            --m=128 --n=128 --k=129
            --group-lengths=65,0,129 --variable-capacity=256
            --allow-empty-groups=1
            --dtype=bf16 --layout=TN --backend=ck
            --time=0 --correctness-repeats=1)
set_tests_properties(tile_example_grouped_gemm_device_args_benchmark_ragged_k_smoke
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;device_args;ragged;example;smoke")

foreach(k IN ITEMS 64 128 192 384 448)
    add_test(NAME tile_example_grouped_gemm_device_args_fp16_tn_k${k}
        COMMAND $<TARGET_FILE:tile_example_grouped_gemm_device_args_benchmark>
                --m=128 --n=256 --k=${k} --groups=8
                --dtype=fp16 --layout=TN --backend=ck --time=0 --correctness-repeats=1)
    set_tests_properties(tile_example_grouped_gemm_device_args_fp16_tn_k${k}
        PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;device_args;example;smoke")
endforeach()

add_test(NAME tile_example_grouped_gemm_device_args_fp16_tn_mixed_k
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_device_args_benchmark>
            --m=128 --n=256 --k=384 --groups=8
            --group-lengths=64,128,192,384,320,256,0,64 --variable-capacity=3072
            --allow-empty-groups=1 --dtype=fp16 --layout=TN --backend=ck
            --time=0 --correctness-repeats=1)
set_tests_properties(tile_example_grouped_gemm_device_args_fp16_tn_mixed_k
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;device_args;ragged;example;smoke")

set(GROUPED_GEMM_FAST_FIXED_SHAPE_ARGS
    -group_count=2
    -Ms=128,256
    -Ns=128,128
    -Ks=128,128
    -stride_As=128,128
    -stride_Bs=128,128
    -stride_Cs=128,128
    -validate=1
    -warmup=1
    -repeat=1
)

set(GROUPED_GEMM_FAST_NT_VARIABLE_K_SHAPE_ARGS
    -group_count=3
    -Ms=128,256,192
    -Ns=128,128,256
    -Ks=128,192,256
    -stride_As=128,192,256
    -stride_Bs=128,192,256
    -stride_Cs=128,128,256
    -validate=1
    -warmup=1
    -repeat=1
)

set(GROUPED_GEMM_FAST_NN_VARIABLE_K_SHAPE_ARGS
    ${GROUPED_GEMM_FAST_NT_VARIABLE_K_SHAPE_ARGS}
)
list(REMOVE_ITEM GROUPED_GEMM_FAST_NN_VARIABLE_K_SHAPE_ARGS -stride_Bs=128,192,256)
list(APPEND GROUPED_GEMM_FAST_NN_VARIABLE_K_SHAPE_ARGS -stride_Bs=128,128,256)

# TN 布局的对齐 variable-K 测试参数：A 为 ColumnMajor，B/C 为 RowMajor。
# ColumnMajor A 的 leading stride 是 M，所以 stride_As 与各组 Ms 相同。
set(GROUPED_GEMM_FAST_TN_VARIABLE_K_SHAPE_ARGS
    -group_count=3
    -Ms=128,256,192
    -Ns=128,128,256
    -Ks=128,192,256
    -stride_As=128,256,192
    -stride_Bs=128,128,256
    -stride_Cs=128,128,256
    -validate=1
    -warmup=1
    -repeat=1
)

# 全维 padding 测试故意选用 M/N/K 都不满足 tile 对齐的 shape，用于验证
# kPadM=true、kPadN=true、kPadK=true 时的边界 load/store 正确性。
set(GROUPED_GEMM_FAST_PADDED_COMMON_SHAPE_ARGS
    -group_count=3
    -Ms=65,129,191
    -Ns=129,130,257
    -Ks=129,193,255
    -stride_Cs=129,130,257
    -validate=1
    -warmup=1
    -repeat=1
)

# 按 NT、NN、TN 的物理布局分别设置 A/B 的 leading stride；调用方仍只分配
# 逻辑尺寸的 A/B/C buffer，不需要为 padded shape 额外申请显存。
set(GROUPED_GEMM_FAST_PADDED_NT_SHAPE_ARGS
    ${GROUPED_GEMM_FAST_PADDED_COMMON_SHAPE_ARGS}
    -stride_As=129,193,255
    -stride_Bs=129,193,255
)
set(GROUPED_GEMM_FAST_PADDED_NN_SHAPE_ARGS
    ${GROUPED_GEMM_FAST_PADDED_COMMON_SHAPE_ARGS}
    -stride_As=129,193,255
    -stride_Bs=129,130,257
)
set(GROUPED_GEMM_FAST_PADDED_TN_SHAPE_ARGS
    ${GROUPED_GEMM_FAST_PADDED_COMMON_SHAPE_ARGS}
    -stride_As=65,129,191
    -stride_Bs=129,130,257
)

add_test(NAME tile_example_grouped_gemm_fp16_fast_smoke
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_fp16_fast>
            -prec=fp16
            -a_layout=R -b_layout=C
            ${GROUPED_GEMM_FAST_FIXED_SHAPE_ARGS}
)
set_tests_properties(tile_example_grouped_gemm_fp16_fast_smoke
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;smoke"
)

# 将一个 example 命令注册成独立 CTest，便于通过 ctest -R 精确执行。
# a_layout/b_layout 使用 R/C 表示 RowMajor/ColumnMajor。
function(add_grouped_gemm_fast_smoke_test test_name target_name precision a_layout b_layout shape_args)
    add_test(NAME ${test_name}
        COMMAND $<TARGET_FILE:${target_name}>
                -prec=${precision}
                -a_layout=${a_layout}
                -b_layout=${b_layout}
                ${${shape_args}}
    )
    set_tests_properties(${test_name}
        PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;smoke"
    )
endfunction()

add_grouped_gemm_fast_smoke_test(tile_example_grouped_gemm_fp16_nn_fast_smoke
    tile_example_grouped_gemm_fp16_fast fp16 R R GROUPED_GEMM_FAST_FIXED_SHAPE_ARGS)
add_grouped_gemm_fast_smoke_test(tile_example_grouped_gemm_fp16_nt_variable_k_fast_smoke
    tile_example_grouped_gemm_fp16_fast fp16 R C GROUPED_GEMM_FAST_NT_VARIABLE_K_SHAPE_ARGS)
add_grouped_gemm_fast_smoke_test(tile_example_grouped_gemm_fp16_nn_variable_k_fast_smoke
    tile_example_grouped_gemm_fp16_fast fp16 R R GROUPED_GEMM_FAST_NN_VARIABLE_K_SHAPE_ARGS)
add_grouped_gemm_fast_smoke_test(tile_example_grouped_gemm_fp16_tn_variable_k_fast_smoke
    tile_example_grouped_gemm_fp16_fast fp16 C R GROUPED_GEMM_FAST_TN_VARIABLE_K_SHAPE_ARGS)
add_grouped_gemm_fast_smoke_test(tile_example_grouped_gemm_fp16_nt_padded_fast_smoke
    tile_example_grouped_gemm_fp16_fast fp16 R C GROUPED_GEMM_FAST_PADDED_NT_SHAPE_ARGS)
add_grouped_gemm_fast_smoke_test(tile_example_grouped_gemm_fp16_nn_padded_fast_smoke
    tile_example_grouped_gemm_fp16_fast fp16 R R GROUPED_GEMM_FAST_PADDED_NN_SHAPE_ARGS)
add_grouped_gemm_fast_smoke_test(tile_example_grouped_gemm_fp16_tn_padded_fast_smoke
    tile_example_grouped_gemm_fp16_fast fp16 C R GROUPED_GEMM_FAST_PADDED_TN_SHAPE_ARGS)

# 新版 BF16 / INT8 独立 fast 目标 CTest smoke：直接验证最新最优实例的正确性与性能路径。
function(add_grouped_gemm_bench_smoke_test test_name target_name)
    add_test(NAME ${test_name}
        COMMAND $<TARGET_FILE:${target_name}> ${ARGN}
    )
    set_tests_properties(${test_name}
        PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;smoke;fast"
    )
endfunction()

add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_bf16_nn_decode_fast_smoke
    tile_example_grouped_gemm_bf16_fast
    --dtype=bf16 --layout=NN --groups=64 --m=1 --n=2048 --k=512 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_bf16_nn_tail256_fast_smoke
    tile_example_grouped_gemm_bf16_fast
    --dtype=bf16 --layout=NN --groups=64 --m=256 --n=1024 --k=2048 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_bf16_nn_prefill_fast_smoke
    tile_example_grouped_gemm_bf16_fast
    --dtype=bf16 --layout=NN --groups=8 --m=2048 --n=4096 --k=7168 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_bf16_nn_unaligned_fast_smoke
    tile_example_grouped_gemm_bf16_fast
    --dtype=bf16 --layout=NN --groups=196 --m=1 --n=1232 --k=1536 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_bf16_nt_small_m_fast_smoke
    tile_example_grouped_gemm_bf16_fast
    --dtype=bf16 --layout=NT --groups=64 --m=1 --n=2048 --k=512 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_bf16_nt_wasp_prefill_fast_smoke
    tile_example_grouped_gemm_bf16_fast
    --dtype=bf16 --layout=NT --groups=8 --m=2048 --n=2048 --k=512 --validate=1 --time=0)

add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_int8_nn_bf16_fast_smoke
    tile_example_grouped_gemm_int8_fast
    --dtype=int8 --output-dtype=bf16 --scale=rowcol --layout=NN --groups=64 --m=1 --n=2048 --k=512 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_int8_nn_fp16_fast_smoke
    tile_example_grouped_gemm_int8_fast
    --dtype=int8 --output-dtype=fp16 --scale=rowcol --layout=NN --groups=32 --m=64 --n=2048 --k=2048 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_int8_nn_unaligned_fast_smoke
    tile_example_grouped_gemm_int8_fast
    --dtype=int8 --output-dtype=bf16 --scale=rowcol --layout=NN --groups=196 --m=1 --n=1232 --k=1536 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_int8_nt_bf16_fast_smoke
    tile_example_grouped_gemm_int8_fast
    --dtype=int8 --output-dtype=bf16 --scale=rowcol --layout=NT --groups=64 --m=256 --n=1024 --k=2048 --validate=1 --time=0)
add_grouped_gemm_bench_smoke_test(tile_example_grouped_gemm_int8_nt_fp16_fast_smoke
    tile_example_grouped_gemm_int8_fast
    --dtype=int8 --output-dtype=fp16 --scale=rowcol --layout=NT --groups=8 --m=2048 --n=2048 --k=2048 --validate=1 --time=0)

# C ABI smoke 绕过 example CLI，直接验证公开 grouped GEMM C 接口的 layout/padding。
add_test(NAME tile_example_grouped_gemm_c_api_layout_padding_smoke
    COMMAND $<TARGET_FILE:tile_example_grouped_gemm_c_api_smoke>
)
set_tests_properties(tile_example_grouped_gemm_c_api_layout_padding_smoke
    PROPERTIES LABELS "hcu;ck_tile;grouped_gemm;c_api;smoke"
)
