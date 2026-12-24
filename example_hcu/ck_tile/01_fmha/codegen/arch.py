# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd.

from dataclasses import dataclass, field
from typing import Any, List, Callable


# These targets share the validated 16x16x8 FP32 MMAC layout.
HCU_FP32_TARGETS = ("gfx936", "gfx938")
HCU_FLOAT_MODES = ("fp32", "tf32")


def training_choices(factories, receipt, dtypes):
    """TF32 shares receipt 800 storage/tiles but has a distinct math mode."""
    if receipt in (810, 812):
        modes = ("tf32",) if receipt == 810 else HCU_FLOAT_MODES
        return 800, [(f, "fp32", m) for f in factories if f.arch.name in HCU_FP32_TARGETS
                     for m in modes]
    return receipt, [(f, t, t) for f in factories for t in dtypes(f)]


def get_hcu_arch_tag(name: str) -> str:
    return (
        "std::integral_constant<ck_tile::hcu_target_enum, "
        f"ck_tile::hcu_target_enum::{name}>"
    )


@dataclass(frozen=True)
class ArchTrait:
    name: str
    preprocessor_check: str = field(default=None)
    device_name_check: str = field(default=None)
    tag: str = field(default=None)
    filename_suffix: str = field(default=None)

    def __post_init__(self):
        if self.preprocessor_check is None:
            object.__setattr__(self, "preprocessor_check", f"defined(__{self.name}__)")
        if self.device_name_check is None:
            object.__setattr__(
                self,
                "device_name_check",
                f'device_name.compare(0, {len(self.name)}, "{self.name}") == 0',
            )
        if self.tag is None:
            object.__setattr__(self, "tag", f"ck_tile::{self.name}_t")
        if self.filename_suffix is None:
            object.__setattr__(self, "filename_suffix", f"_{self.name}")

    def needs_window_mask(self, dtype: str, mask: str) -> bool:
        # Both Batch and Group use the causal trait for t: and b: alignment.
        # The run arguments can specify a finite left edge in either mode.
        return (self.name in ("gfx936", "gfx938") and mask == "causal"
                and dtype in ("fp16", "bf16", "bf16_fp32kv"))

    def guard_tf32_dispatch(self, dtype: str, body: str) -> str:
        # A runtime device-name check cannot prevent a different device pass
        # from instantiating inline TF32 kernels in a multi-target build.
        if dtype != "tf32":
            return body
        return f"#if !defined(__HIP_DEVICE_COMPILE__) || ({self.preprocessor_check})\n{body}#endif\n"


def get_factories_for_targets(
    targets: List[str], get_factory: Callable[[str], Any]
) -> List[Any]:
    factories = dict()
    for target in targets:
        factory = get_factory(target)
        factories[factory.arch.name] = factory
    # Place more specific architectures first
    factories = sorted(
        list(factories.values()), key=lambda f: len(f.arch.name), reverse=True
    )
    return factories
