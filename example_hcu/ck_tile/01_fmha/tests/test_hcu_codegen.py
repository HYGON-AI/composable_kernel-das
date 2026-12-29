# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""HCU architecture and launch-contract regression for extended FMHA codegen.

Run python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_codegen.py from the repository root.
These tests check generated source contracts. Numerical checks run separately.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path

# Load the example's generator even when invoked outside the source tree.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codegen.arch import get_factories_for_targets, get_hcu_arch_tag
from codegen.ops import (
    fmha_bwd,
    fmha_fwd,
    fmha_fwd_appendkv,
    fmha_fwd_splitkv,
    fmha_pagedkv_prefill,
)


class HcuCodegenTest(unittest.TestCase):
    modules = (
        fmha_fwd,
        fmha_bwd,
        fmha_fwd_appendkv,
        fmha_fwd_splitkv,
        fmha_pagedkv_prefill,
    )

    def test_paged_dispatch_allows_multiple_v_tiles(self):
        for target in ('gfx936', 'gfx938'):
            pool, kernels = fmha_pagedkv_prefill.get_fwd_blobs(
                [target], '', 4, [64, 128], 'simplified')
            self.assertTrue(kernels)
            self.assertIn('t.hdim_q <= 64 && t.hdim_v <= 64', pool.api)
            self.assertIn('t.hdim_q <= 128 && t.hdim_v <= 128', pool.api)

    def test_torch_receipt_emits_splitkv_for_both_dtypes(self):
        for target in ('gfx936', 'gfx938'):
            kernels = fmha_fwd_splitkv.get_fwd_splitkv_blobs(
                [target], '', 4, 'simplified', [64, 128])
            self.assertEqual({k.F_dtype for k in kernels}, {'fp16', 'bf16'})
            self.assertEqual({k.F_hdim for k in kernels}, {64, 128})
            self.assertTrue(all(k.F_pipeline.F_logits == 'f' for k in kernels))

    def test_torch_fwd_matches_wrapper_lse_and_mask_contract(self):
        for target in ('gfx936', 'gfx938'):
            _, kernels = fmha_fwd.get_fwd_blobs(
                [target], '', 4, [64, 128], 'simplified')
            contracts = {(k.F_pipeline.F_mask, k.F_pipeline.F_lse)
                         for k in kernels}
            self.assertTrue({('s_no', 't'), ('s_mask', 't')} <= contracts)

    def test_bwd_allows_mask_padding_and_dropout_combos(self):
        # BWD 支持 causal mask、任意 seqlen（spad1d）、head_dim<=128（dpad/dvpad
        # 档位 0/8/1 与 FWD 对齐）、非零 dropout（load 型，掩码来自 randval 缓冲）。
        for target in ('gfx936', 'gfx938'):
            pool, _, kernels, _ = fmha_bwd.get_bwd_blobs([target], '', 3, 'simplified', [64, 128])
            self.assertTrue(kernels)
            masks = {k.F_mask for k in kernels}
            dropouts = {k.F_dropout for k in kernels}
            pads = {(k.F_dpad, k.F_dvpad) for k in kernels}
            self.assertTrue({'s_no', 's_mask'} <= masks)
            self.assertTrue({'no', 'dropout_ld', 'dropout_ld_storerandval'} <= dropouts)
            self.assertTrue({(0, 0), (8, 8), (1, 1)} <= pads)

            api = pool.api
            # head_dim 任意值（%1 档）与 %8 档分派存在
            self.assertIn('t.hdim_q % 1 == 0', api)
            self.assertIn('t.hdim_q % 8 == 0', api)
            # seqlen_q 非 64 对齐（1D kernel padding 档）分派存在
            self.assertIn('true /*t.seqlen_q % 64 != 0*/', api)
            # causal mask 分派（simplified: 非 no_mask 即走 s_mask kernel）
            self.assertIn('t.mask_type != mask_enum::no_mask', api)
            # load 型 dropout 分派（含 storerandval 校验档）
            self.assertIn('ck_tile::BlockDropoutBwdLoadRandval<false>', api)
            self.assertIn('ck_tile::BlockDropoutBwdLoadRandval<true>', api)

    def test_integration_receipts_replay_without_load_candidates(self):
        torch_filter = '*psdv*@*psd*@*_pd1dv1*_ntrload*'
        for target in ('gfx936', 'gfx938'):
            for receipt in (2, 4, 300, 600, 700):
                with self.subTest(target=target, receipt=receipt):
                    pool, _, kernels, _ = fmha_bwd.get_bwd_blobs(
                        [target], torch_filter if receipt == 4 else '',
                        receipt, 'simplified', [64, 128])
                    expected_dtypes = {'fp16', 'bf16'}
                    if receipt == 4:
                        expected_dtypes.add('bf16_fp32kv')
                    self.assertEqual({k.F_dtype for k in kernels}, expected_dtypes)
                    self.assertEqual({k.F_hdim for k in kernels}, {64, 128})
                    policies = {k.F_dropout for k in kernels}
                    self.assertTrue({'no', 'dropout_rp'} <= policies)
                    self.assertFalse(any(name.startswith('dropout_ld') for name in policies))
                    self.assertIn('ck_tile::BlockDropoutBwdReplayHcu<false>', pool.api)
                    if receipt == 600:
                        self.assertIn('dropout_rp_storerandval', policies)

    def test_hcu_varlen_backward(self):
        expected = {(dtype, d) for dtype in ('fp16', 'bf16') for d in (64, 128)}
        for target in ('gfx936', 'gfx938'):
            for receipt in (3, 4, 400, 802):
                with self.subTest(target=target, receipt=receipt):
                    pool, dots, kernels, converts = fmha_bwd.get_bwd_blobs(
                        [target], '', receipt, 'simplified', [64, 128])
                    self.assertIn('t.is_group_mode == true', pool.api)
                    for family in (dots, kernels, converts):
                        group = [k for k in family if k.F_mode == 'group' and k.F_dtype != 'fp32']
                        self.assertEqual({(k.F_dtype, k.F_hdim) for k in group}, expected)
                    if receipt == 400:
                        self.assertTrue(all(k.F_mode == 'group' for k in kernels))
                        self.assertEqual({k.F_dropout for k in kernels}, {'no', 'dropout_rp'})
                    else:
                        self.assertTrue(any(k.F_mode == 'batch' for k in kernels))
        _, _, gfx946, _ = fmha_bwd.get_bwd_blobs(['gfx946'], '', 3, 'simplified', [64, 128])
        self.assertEqual({k.F_mode for k in gfx946}, {'batch'})

    def test_torch_varlen_forward_backward_pairing(self):
        # The wrapper uses padded group kernels and replays the FWD seed/offset.
        bwd_filter = '*group*psdv*@*group*psd*@*group*_pd1dv1*_ntrload*'
        dims = [64, 128]
        dtypes = ('fp16', 'bf16')
        for target in ('gfx936', 'gfx938'):
            for impl, masks in (('simplified', ('s_no', 's_mask')),
                                ('generic', ('no', 'causal', 'generic'))):
                with self.subTest(target=target, mask=impl):
                    fwd, forward = fmha_fwd.get_fwd_blobs(
                        [target], '*group*_lse_*', 4, dims, impl)
                    bwd, dots, backward, converts = fmha_bwd.get_bwd_blobs(
                        [target], bwd_filter, 4, impl, dims)
                    expected = list(product(dtypes, dims, masks, (False, True)))
                    self.assertCountEqual(
                        [(k.F_dtype, k.F_hdim, k.F_pipeline.F_mask, k.F_pipeline.F_dropout == 't')
                         for k in forward], expected)
                    self.assertCountEqual(
                        [(k.F_dtype, k.F_hdim, k.F_mask, k.F_dropout == 'dropout_rp')
                         for k in backward], expected)
                    for kernels in (dots, converts):
                        self.assertCountEqual([(k.F_dtype, k.F_hdim) for k in kernels],
                                              product(dtypes, dims))
                    self.assertEqual(fwd.render('fmha_fwd_v2').count(
                        'return ck_tile::fmha_half::dispatch_forward<'), len(expected))
                    self.assertEqual({k.F_dropout for k in backward}, {'no', 'dropout_rp'})
                    api = bwd.api
                    self.assertIn('t.has_dropout == true && t.is_store_randval == false', api)
                    self.assertIn('ck_tile::BlockDropoutBwdReplayHcu<false>', api)
                    self.assertNotIn('BlockDropoutBwdLoadRandval', api)

    def test_hcu_mask_coverage_by_receipt(self):
        # Check actual compute kernels. An API-only build still compiles.
        dims = (64, 128)
        modes = ('batch', 'group')
        dtypes = ('fp16', 'bf16')
        implementations = {'simplified': ('s_no', 's_mask'),
                           'generic': ('no', 'causal', 'generic')}
        # Aiter uses different receipts for forward and backward.
        pairs = [(r, r, modes) for r in (2, 3, 4, 600, 700, 802)]
        pairs.extend([(100, 300, ('batch',)), (200, 400, ('group',))])
        for target, impl, (fwd, bwd, supported) in product(
                ('gfx936', 'gfx938'), implementations, pairs):
            with self.subTest(target=target, impl=impl, fwd=fwd, bwd=bwd):
                _, forward = fmha_fwd.get_fwd_blobs(
                    [target], '*_psskddv_*_lse_ndropout*', fwd, list(dims), impl)
                _, dots, backward, converts = fmha_bwd.get_bwd_blobs(
                    [target], '*psdv*@*psd*@*_pd1dv1*_ndropout*_ntrload*',
                    bwd, impl, list(dims))
                expected = set(product(dtypes, supported, dims, implementations[impl]))
                for kernels in (dots, converts):
                    self.assertEqual({(k.F_dtype, k.F_mode, k.F_hdim) for k in kernels
                                      if k.F_dtype in dtypes}, set(product(dtypes, supported, dims)))
                for kernels in (forward, backward):
                    actual = set()
                    for k in kernels:
                        if k.F_dtype not in dtypes:
                            continue
                        mask = k.F_pipeline.F_mask if kernels is forward else k.F_mask
                        actual.add((k.F_dtype, k.F_mode, k.F_hdim, mask))
                        if mask == 'causal':
                            # t:1,0 and b:1,0 select the causal API trait in both
                            # modes. The pipeline must enforce the left edge too.
                            source = k.render() if kernels is forward else k.template
                            self.assertIn('= FmhaMasks::CausalMask;', source)
                            self.assertIn('FmhaMasks::GenericMask,', source)
                    self.assertEqual(actual, expected)

    def test_extended_forward_window_masks(self):
        # t: and b: can set a finite left edge. Keep the causal API tag
        # and use a two-sided mask in both extended HCU pipelines.
        for target, impl in product(('gfx936', 'gfx938'), ('generic', 'simplified')):
            split = fmha_fwd_splitkv.get_fwd_splitkv_blobs(
                [target], '*_batch*_psskddv_*_nsink', 600, impl, [64])
            _, paged = fmha_pagedkv_prefill.get_fwd_blobs(
                [target], '*_pssk_*_nskip_*_nsink', 600, [64], impl)
            for family, kernels in (('split', split), ('paged', paged)):
                with self.subTest(target=target, mask=impl, family=family):
                    masks = ('no', 'causal', 'generic') if impl == 'generic' else ('s_no', 's_mask')
                    self.assertEqual({(k.F_dtype, k.F_pipeline.F_mask) for k in kernels},
                                     set(product(('fp16', 'bf16'), masks)))
                    for k in kernels:
                        source = k.template
                        pipeline_mask = f'fmha_mask_{k.F_idx}'
                        if k.F_pipeline.F_mask == 'causal':
                            self.assertIn('= FmhaMasks::CausalMask;', source)
                            pipeline_mask = 'FmhaMasks::GenericMask'
                        self.assertIn(f'fmha_variant_{k.F_idx},\n    {pipeline_mask},', source)

    def test_minimal_fp32_receipt_keeps_unmasked_kernels(self):
        for target in ('gfx936', 'gfx938'):
            for impl, mask in (('simplified', 's_no'), ('generic', 'no')):
                with self.subTest(target=target, impl=impl):
                    _, fwd = fmha_fwd.get_fwd_blobs([target], '', 801, [128], impl)
                    _, _, bwd, _ = fmha_bwd.get_bwd_blobs([target], '', 801, impl, [128])
                    self.assertEqual({k.F_pipeline.F_mask for k in fwd}, {mask})
                    self.assertEqual({k.F_mask for k in bwd}, {mask})

    def test_generic_architectures_retain_replay_policies(self):
        for target in ('gfx942', 'gfx950', 'gfx1100', 'gfx1201', 'gfx1250'):
            with self.subTest(target=target):
                pool, _, kernels, _ = fmha_bwd.get_bwd_blobs(
                    [target], '', 4, 'simplified', [64, 128])
                self.assertEqual({k.F_dropout for k in kernels}, {'no', 'dropout_wg16'})
                self.assertNotIn('BlockDropoutBwdLoadRandval', pool.api)
                self.assertNotIn('BlockDropoutBwdReplayHcu', pool.api)

    def test_gfx936_fp32_forward_head_dimensions_and_aligned_keys(self):
        dims = {(32, 32), (48, 48), (64, 64), (96, 128),
                (128, 128), (192, 192), (256, 256)}
        _, kernels = fmha_fwd.get_fwd_blobs(
            ["gfx936"], "*fp32_batch*nbias_nmask_lse_ndropout*", 802,
            [q for q, _ in dims], "simplified"
        )
        self.assertEqual({(k.F_hdim, k.F_hdim_v) for k in kernels}, dims)
        for k in kernels:
            self.assertGreaterEqual(k.F_tile.F_bk0max, k.F_hdim)
            self.assertEqual(k.F_tile.F_bk0max % k.F_tile.F_bk0, 0)
            self.assertIn(k.F_tile.F_bk0max, (32, 64, 96, 128, 256))
        # Sk=64 used to miss dispatch because only the unaligned predicate
        # was emitted for the padded kernel in receipt 802.
        for q, v in dims:
            self.assertTrue(any(k.api_trait().skcheck == "true" for k in kernels
                                if (k.F_hdim, k.F_hdim_v) == (q, v)))

    def test_gfx936_fp32_forward_lse_is_optional(self):
        _, kernels = fmha_fwd.get_fwd_blobs(
            ["gfx936"], "*fp32*", 802, [64, 128], "simplified"
        )
        self.assertEqual({kernel.F_pipeline.F_lse for kernel in kernels}, {"t", "f"})
        self.assertEqual({k.F_pipeline.F_dropout for k in kernels}, {"t", "f"})
        self.assertEqual({k.F_pipeline.F_sink for k in kernels}, {"t", "f"})

    def test_gfx936_fp32_short_k_tiles_have_non_overlapping_dispatch_bounds(self):
        pool, _, kernels, _ = fmha_bwd.get_bwd_blobs(
            ["gfx936"], "*fp32*@*fp32*@*fp32*b16x*", 802, "simplified", [64, 128]
        )
        limits = {(kernel.F_tile.F_bn0, kernel.F_tile.max_seq_k) for kernel in kernels}
        self.assertEqual(limits, {(32, 64), (64, 0)})
        self.assertIn("t.seqlen_k <= 64", pool.api)

    def test_fp32_training_contract_and_unique_sources(self):
        for target in ("gfx936", "gfx938"):
            with self.subTest(target=target):
                self.check_fp32_training_contract(target)

    def check_fp32_training_contract(self, target):
        # Cover the joint training features, not only each flag in isolation.
        # A duplicated conversion source caused Ninja to reject the full build.
        for mask_impl, mask in (("simplified", "s_mask"), ("generic", "generic")):
            pool, dots, bwd, converts = fmha_bwd.get_bwd_blobs(
                [target], "", 800, mask_impl, [-1])
            _, fwd = fmha_fwd.get_fwd_blobs([target], "", 800, [-1], mask_impl)
            for family in (fwd, dots, bwd, converts):
                self.assertEqual(len(family), len({k.filename for k in family}))
                self.assertEqual({k.F_dtype for k in family}, {"fp32"})
            api = pool.api
            self.assertLess(api.index("t.hdim_q <= 32"), api.index("t.hdim_q <= 64"))
            self.assertLess(api.index("t.hdim_q <= 64"), api.index("t.hdim_q <= 128"))
            self.assertEqual({k.F_hdim for k in bwd if k.F_mode == "group"
                              and k.F_bias == "bias" and k.F_dbias == "t"
                              and k.F_deterministic == "t" and k.F_dpad == 1
                              and k.F_mask == mask and k.F_dropout == "dropout_rp"},
                             {32, 64, 128})
            self.assertEqual({k.F_hdim for k in fwd if k.F_mode == "group"
                              and k.F_pipeline.F_bias == "bias" and k.F_pipeline.F_lse == "t"
                              and k.F_pipeline.F_dropout == "t" and k.F_pipeline.F_sink == "t"
                              and k.F_pipeline.F_mask == mask}, {32, 48, 64, 96, 128, 192, 256})

    def test_hcu_tf32_training_receipts(self):
        for target in ('gfx936', 'gfx938'):
            for mask in ('simplified', 'generic'):
                with self.subTest(target=target, mask=mask):
                    self.check_training_receipts(target, mask)

    def check_training_receipts(self, target, mask):
        def generate(receipt, modes):
            fpool, fwd = fmha_fwd.get_fwd_blobs([target], '', receipt, [-1], mask)
            bpool, dot, bwd, convert = fmha_bwd.get_bwd_blobs([target], '', receipt, mask, [-1])
            kernels = fwd + dot + bwd + convert
            sources = {k.filename: k for k in kernels}
            self.assertEqual(len(sources), len(kernels), 'duplicate generated source')
            for family in (fwd, dot, bwd, convert):
                self.assertEqual({k.F_dtype for k in family}, modes)
            # Check both the standalone backward dispatch and its workspace launcher.
            fapi, bapi = fpool.render('fmha_fwd_v2'), bpool.api
            for mode in ('fp32', 'tf32'):
                selector = f't.data_type.compare("{mode}") == 0'
                self.assertEqual(fapi.count(selector), int(mode in modes))
                self.assertEqual(bapi.count(selector), 2 * int(mode in modes))
                self.assertEqual('FmhaFwd' + mode.title() in fapi, mode in modes)
                self.assertEqual('FmhaBwd' + mode.title() in bapi, mode in modes)
            return sources

        fp32 = generate(800, {'fp32'})
        tf32 = generate(810, {'tf32'})
        combined = generate(812, {'fp32', 'tf32'})
        # Compare full tile and pipeline descriptors, including joint feature
        # combinations, rather than only checking per-feature coverage.
        self.assertEqual(len(tf32), len(fp32))
        for name, kernel in fp32.items():
            self.assertEqual(tf32[name.replace('_fp32_', '_tf32_')],
                             replace(kernel, F_dtype='tf32'))
        self.assertEqual(combined, {**fp32, **tf32})

    def test_tf32_receipts_exclude_unverified_targets(self):
        targets = ['gfx946', 'gfx942', 'gfx950']
        for receipt in (810, 812):
            with self.subTest(receipt=receipt):
                _, fwd = fmha_fwd.get_fwd_blobs(targets, '', receipt, [-1], 'simplified')
                _, dot, bwd, convert = fmha_bwd.get_bwd_blobs(
                    targets, '', receipt, 'simplified', [-1])
                self.assertFalse(fwd or dot or bwd or convert)

    @unittest.skipUnless(shutil.which('cpp'), 'requires a C preprocessor')
    def test_tf32_dispatch_in_multi_target_build(self):
        targets = ['gfx936', 'gfx938', 'gfx946']
        fwd, _ = fmha_fwd.get_fwd_blobs(targets, '', 812, [64], 'simplified')
        bwd, *_ = fmha_bwd.get_bwd_blobs(targets, '', 812, 'simplified', [64])
        # Preprocess just the dispatch, without requiring HIP headers or a GPU.
        source = fwd.render('fmha_fwd_v2') + bwd.api
        source = '\n'.join(line for line in source.splitlines() if not line.startswith('#include'))

        def preprocess(*flags):
            return subprocess.run(['cpp', '-P', '-x', 'c++', *flags, '-'], input=source,
                                  text=True, check=True, stdout=subprocess.PIPE).stdout

        host = preprocess()
        for target in targets:
            with self.subTest(target=target):
                device = preprocess('-D__HIP_DEVICE_COMPILE__', f'-D__{target}__')
                for op in ('Fwd', 'Bwd'):
                    self.assertIn(f'Fmha{op}Tf32', host)
                    self.assertEqual(f'Fmha{op}Tf32' in device, target != 'gfx946')

    def test_online_forward_is_limited_to_hcu_fp32_training(self):
        for target in ("gfx936", "gfx938"):
            pool, _ = fmha_fwd.get_fwd_blobs([target], "", 800, [-1], "simplified")
            api = pool.render("fmha_fwd_v2")
            # One dispatch per supported head dimension and mask variant.
            self.assertEqual(api.count("return ck_tile::fmha_fp32::forward<"), 4)
            self.assertIn("return fmha_fwd_<", api)
            low, _ = fmha_fwd.get_fwd_blobs([target], "", 3, [64, 128], "simplified")
            self.assertNotIn("fmha_fp32::forward", low.render("fmha_fwd_v2"))

    def test_online_forward_passes_precision_and_fallback_to_library(self):
        modes = {"fp32": "false", "tf32": "true", "fp16": "false", "bf16": "true"}
        for target in ("gfx936", "gfx938"):
            arch = get_hcu_arch_tag(target)
            seen = set()
            for receipt, mask in ((812, "simplified"), (4, "generic")):
                _, kernels = fmha_fwd.get_fwd_blobs([target], "", receipt, [64, 128], mask)
                for kernel in kernels:
                    trait = kernel.api_trait()
                    if trait.use_online_fp32() or trait.use_packed_half():
                        seen.add(trait.dtype)
                        self.assertEqual(
                            trait.launch_call(),
                            f"{trait.launcher}<trait_, {arch}, {modes[trait.dtype]}>"
                            f"(s, a, fmha_fwd_<trait_, {arch}>)",
                        )
            self.assertEqual(seen, set(modes))

    def test_half_online_forward_dispatch_is_limited_to_group_lse(self):
        for target in ("gfx936", "gfx938"):
            for receipt, mask in ((3, "simplified"), (4, "generic"), (802, "simplified")):
                with self.subTest(target=target, receipt=receipt, mask=mask):
                    pool, kernels = fmha_fwd.get_fwd_blobs(
                        [target], "", receipt, [64, 128], mask
                    )
                    api = pool.render("fmha_fwd_v2")
                    masks = ("no", "causal", "generic") if mask == "generic" else ("s_no", "s_mask")
                    dropout = ("f", "t") if receipt == 4 else ("f",)
                    expected = list(product((64, 128), ("fp16", "bf16"), masks, dropout))
                    self.assertEqual(api.count("return ck_tile::fmha_half::dispatch_forward<"),
                                     len(expected))
                    self.assertIn("return fmha_fwd_<", api)
                    selected = [k.api_trait() for k in kernels if k.api_trait().use_packed_half()]
                    self.assertCountEqual(
                        [(int(t.hdim), t.dtype, t.mask, t.dropout) for t in selected], expected)
                    for field, value in (("mode", "batch"), ("vlayout", "col"),
                                         ("lse", "f"), ("bias", "alibi"),
                                         ("sink", "t"), ("logits", "t"), ("skip", "t"),
                                         ("qscale", "pertensor"), ("hdim", 32)):
                        self.assertEqual(replace(selected[0], **{field: value}).launcher,
                                         "fmha_fwd_")
        other, _ = fmha_fwd.get_fwd_blobs(["gfx946"], "", 3, [64, 128], "simplified")
        self.assertNotIn("fmha_half::", other.render("fmha_fwd_v2"))

    def test_gfx936_fp32_bwd_includes_official_d32_tile(self):
        _, _, kernels, _ = fmha_bwd.get_bwd_blobs(
            ["gfx936"], "*fp32*@*fp32*@*fp32*b32*", 802, "simplified", [32]
        )
        self.assertTrue(kernels)
        self.assertEqual({kernel.F_hdim for kernel in kernels}, {32})
        self.assertEqual(
            {(kernel.F_tile.F_bm0, kernel.F_tile.F_bn0, kernel.F_tile.F_bk0,
              kernel.F_tile.F_bk1, kernel.F_tile.F_bk2, kernel.F_tile.F_bk3,
              kernel.F_tile.F_bk4, kernel.F_tile.F_bhdq, kernel.F_tile.F_bhdv)
             for kernel in kernels},
            {(32, 128, 32, 32, 32, 32, 64, 32, 32)},
        )

    def test_fp32_kv_gradients_are_an_explicit_hcu_torch_variant(self):
        for target in ('gfx936', 'gfx938', 'gfx946', 'gfx942', 'gfx1100'):
            for receipt in (3, 4, 600):
                with self.subTest(target=target, receipt=receipt):
                    pool, _, kernels, _ = fmha_bwd.get_bwd_blobs(
                        [target], '*psdv*@*psd*@*_pd1dv1*_ntrload*',
                        receipt, 'simplified', [64, 128])
                    variants = [k for k in kernels if k.F_dtype == 'bf16_fp32kv']
                    expected = receipt == 4 and target in ('gfx936', 'gfx938')
                    self.assertEqual(bool(variants), expected)
                    if expected:
                        self.assertEqual(len(variants), 8)
                        self.assertIn('t.data_type.compare("bf16_fp32kv") == 0', pool.api)
                        self.assertTrue(all('FmhaBwdBf16Fp32KV' in k.template for k in variants))
                        self.assertTrue(any(k.F_dtype == 'bf16' for k in kernels))

    def test_gfx946_does_not_inherit_unverified_replay_mapping(self):
        _, _, kernels, _ = fmha_bwd.get_bwd_blobs(
            ['gfx946'], '', 3, 'simplified', [64, 128])
        self.assertEqual({k.F_dropout for k in kernels},
                         {'no', 'dropout_ld', 'dropout_ld_storerandval'})
        _, _, kernels, _ = fmha_bwd.get_bwd_blobs(
            ['gfx946'], '', 4, 'simplified', [64, 128])
        self.assertEqual({k.F_dropout for k in kernels}, {'no'})

    def test_hcu_fp32_receipt_802_dispatch_and_scope(self):
        for target in ("gfx936", "gfx938", "gfx946"):
            with self.subTest(target=target):
                _, fwd = fmha_fwd.get_fwd_blobs(
                    [target], "*fp32*", 802, [64, 128], "simplified")
                _, _, bwd, _ = fmha_bwd.get_bwd_blobs(
                    [target], "*fp32*@*fp32*@*fp32*", 802, "simplified", [64, 128])
                if target != "gfx946":
                    self.assertEqual({k.F_dtype for k in fwd}, {"fp32"})
                    self.assertEqual({k.F_hdim for k in fwd}, {64, 128})
                    self.assertEqual(
                        {(k.F_pipeline.F_mask, k.F_pipeline.F_lse) for k in fwd if k.F_pipeline.F_bias == "no"},
                        {("s_no", "t"), ("s_no", "f"), ("s_mask", "t"), ("s_mask", "f")},
                    )
                    self.assertIn("alibi", {k.F_pipeline.F_bias for k in fwd})
                    self.assertEqual({k.F_pipeline.F_dropout for k in fwd}, {"t", "f"})
                    self.assertTrue(all(k.F_pipeline.F_mask in ("s_no", "s_mask") for k in fwd))
                    self.assertEqual({k.F_dtype for k in bwd}, {"fp32"})
                    self.assertEqual({k.F_hdim for k in bwd}, {64, 128})
                    self.assertEqual({k.F_mask for k in bwd}, {"s_no", "s_mask"})
                    self.assertEqual({k.F_bias for k in bwd}, {"no", "alibi", "bias"})
                    self.assertEqual({k.F_dropout for k in bwd},
                                     {"no", "dropout_rp", "dropout_rp_storerandval"})
                else:
                    self.assertFalse(fwd)
                    self.assertFalse(bwd)

        for target in ("gfx936", "gfx938"):
            # Receipt 3 remains low-precision only; receipt 802 retains its low-precision path.
            _, default_fp32 = fmha_fwd.get_fwd_blobs(
                [target], "*fp32*", 3, [64], "simplified")
            _, _, default_bwd_fp32, _ = fmha_bwd.get_bwd_blobs(
                [target], "*fp32*@*fp32*@*fp32*", 3, "simplified", [64])
            self.assertFalse(default_fp32)
            self.assertFalse(default_bwd_fp32)
            _, fwd_fp16 = fmha_fwd.get_fwd_blobs(
                [target], "*fp16*", 802, [64], "simplified")
            _, _, bwd_fp16, _ = fmha_bwd.get_bwd_blobs(
                [target], "*fp16*@*fp16*@*fp16*", 802, "simplified", [64])
            self.assertTrue(fwd_fp16)
            self.assertTrue(bwd_fp16)
            self.assertEqual({k.F_dtype for k in fwd_fp16}, {"fp16"})
            self.assertEqual({k.F_dtype for k in bwd_fp16}, {"fp16"})

    def test_hcu_fwd_skpad_and_dropout_pipelines(self):
        # FWD 支持任意 seqlen_k（skpad 档）与非零 dropout（逻辑 philox）。
        for target in ('gfx936', 'gfx938'):
            _, kernels = fmha_fwd.get_fwd_blobs([target], '', 3, [64, 128], 'simplified')
            combos = {(k.F_pipeline.F_skpad, k.F_pipeline.F_dropout) for k in kernels}
            self.assertTrue({('f', 'f'), ('t', 'f'), ('f', 't'), ('t', 't')} <= combos)

    def test_fwd_api_dispatch_skpad_and_dropout(self):
        for target in ('gfx936', 'gfx938'):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                fmha_fwd.write_blobs([target], out, '', 3, [64, 128], 'simplified')
                api = (out / 'fmha_fwd_api.cpp').read_text()
                self.assertIn('#include "ck_tile/ops/fmha/kernel/fmha_fwd_half_online.hpp"', api)
                # Validate before either fast dispatch or fallback. A direct
                # specialization call does not pass through the public API.
                self.assertLess(api.index('validate_fmha_dropout_args(args,'),
                                api.index('fmha_fwd_v3(traits, args, config)'))
                instance = next(out.glob('fmha_fwd_d64_fp16_*_dropout_*.cpp')).read_text()
                self.assertLess(instance.index('validate_fmha_dropout_args(a,'),
                                instance.index('::launch_kernel('))
                # seqlen_k % 64 快速档与非对齐回退档
                self.assertIn('a.seqlen_k % 64 == 0', api)
                self.assertIn('a.cu_seqlen_k_ptr != nullptr', api)
                # dropout 开/关互补档
                self.assertIn('t.has_dropout == true', api)
                self.assertIn('t.has_dropout == false', api)

    def test_bwd_padding_dispatch_order_prefers_fast_paths(self):
        # 严格对齐档在前（先 %64、再 %8、最后 %1），保证快路径优先命中。
        pool, _, _, _ = fmha_bwd.get_bwd_blobs(['gfx936'], '', 3, 'simplified', [64, 128])
        api = pool.api
        self.assertLess(api.index('t.hdim_q % 64 == 0'), api.index('t.hdim_q % 8 == 0'))
        self.assertLess(api.index('t.hdim_q % 8 == 0'), api.index('t.hdim_q % 1 == 0'))

    def test_target_features_and_generic_fallback(self):
        for module in self.modules:
            for target in ('gfx936', 'gfx938'):
                for suffix in ('', ':sramecc+:xnack-'):
                    with self.subTest(module=module.__name__, target=target + suffix):
                        arch = module.get_factory(target + suffix).arch
                        self.assertEqual(arch.name, target)
                        self.assertEqual(arch.tag, get_hcu_arch_tag(target))
                        self.assertEqual(arch.preprocessor_check, f'defined(__{target}__)')
            self.assertEqual(module.get_factory('gfx942').arch.name, 'gfx9')
            self.assertEqual(module.get_factory('gfx1100').arch.name, 'gfx11')
            factories = get_factories_for_targets(
                ['gfx9', 'gfx936', 'gfx938', 'gfx936:xnack-'], module.get_factory)
            self.assertEqual([f.arch.name for f in factories], ['gfx936', 'gfx938', 'gfx9'])

    def test_generated_specializations_and_launches(self):
        for target in ('gfx936', 'gfx938'):
            _, forward = fmha_fwd.get_fwd_blobs([target], '', 4, [64], 'simplified')
            _, backward_dot, backward, backward_convert = fmha_bwd.get_bwd_blobs(
                [target], '', 4, 'simplified', [64])
            # Receipt 2 includes main split-KV kernels as well as the combine pass.
            _, append = fmha_fwd_appendkv.get_fwd_appendkv_blobs([target], '', 2, 'simplified', [64])
            split = fmha_fwd_splitkv.get_fwd_splitkv_blobs([target], '', 2, 'simplified', [64])
            combine = fmha_fwd_splitkv.get_fwd_splitkv_combine_blobs([target], '', 2, [64])
            _, paged = fmha_pagedkv_prefill.get_fwd_blobs([target], '', 2, [128], 'simplified')
            for family, kernels in (
                ('forward', forward), ('backward', backward),
                ('backward_dot', backward_dot), ('backward_convert', backward_convert),
                ('append', append), ('split', split), ('combine', combine), ('paged', paged),
            ):
                with self.subTest(target=target, family=family):
                    self.assertTrue(kernels)
                    for kernel in kernels:
                        source = kernel.render() if family == 'forward' else kernel.template
                        self.assertNotIn('ck_tile::gfx9_t', source)
                        self.assertIn(f'defined(__{target}__)', source)
                        self.assertIn(f', {get_hcu_arch_tag(target)}>', source)
                        launches = [line for line in source.splitlines()
                                    if 'ck_tile::make_kernel<' in line]
                        self.assertTrue(launches)
                        for launch in launches:
                            self.assertIn(
                                'make_kernel<CK_TILE_MAX_THREAD_PER_BLOCK, '
                                f'kBlockPerCu, {get_hcu_arch_tag(target)}>', launch)
                        self.assertTrue(kernel.filename.endswith(f'_{target}.cpp'))


if __name__ == '__main__':
    unittest.main()
