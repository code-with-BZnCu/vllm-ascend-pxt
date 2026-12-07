# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared contiguous NPU planes for MiniMax-M3 KV/index and BF16 DSpark."""

from dataclasses import dataclass, field, replace
from typing import ClassVar

import torch
from vllm import envs
from vllm.config import set_current_vllm_config
from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.attention.backend import AttentionType
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_HAS_LAYER_CONFIGS = hasattr(kvi, "KVCacheLayerConfig")
if _HAS_LAYER_CONFIGS:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup as _GroupBase
else:
    from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec as _GroupBase

_KERNEL_BLOCK_SIZE = 128
_TARGET_GROUPS = 15


@dataclass
class MiniMaxHMAGroup(_GroupBase):
    """A group explicitly admitted to the MiniMax shared backing."""

    draft_prefix_only: bool = field(default=False, compare=False)
    resident_context: ClassVar[bool] = False


def _make_group(specs, layer_configs, *, is_draft=False):
    if layer_configs is not None:
        layers = {name: replace(layer_configs[name], spec=spec) for name, spec in specs.items()}
        first = next(iter(layers.values()))
        if any(
            layer.manager_config != first.manager_config or layer.spec.dcp_sharded != first.spec.dcp_sharded
            for layer in layers.values()
        ):
            return None
        return MiniMaxHMAGroup.from_layers(layers, draft_prefix_only=is_draft)

    spec = next(iter(specs.values())) if is_draft else UniformTypeKVCacheSpecs.from_specs(specs)
    return MiniMaxHMAGroup(list(specs), spec, is_eagle_group=is_draft) if spec is not None else None


def _fits_planes(spec, count, plane_bytes):
    page_bytes = count * plane_bytes
    return (
        spec.real_page_size_bytes == page_bytes
        and spec.page_size_padded in (None, page_bytes)
        and spec.num_states == spec.block_size
        and spec.num_head_slots is None
        and spec.state_content_bytes is None
        and (count == 1 or spec.head_size == spec.head_size_v)
    )


def groups_for(config, layer_cache):
    """Plan MiniMax VL DSpark from the KV specs registered by its layers."""
    if (
        config.scheduler_config.disable_hybrid_kv_cache_manager
        or getattr(config.speculative_config, "method", None) != "dspark"
    ):
        return None

    # The shared pool currently owns all layers and the complete token history
    # locally. Transfer, stage projection, and offload have their own block mappings.
    parallel = config.parallel_config
    if (
        config.kv_transfer_config is not None
        or (
            parallel.pipeline_parallel_size,
            parallel.prefill_context_parallel_size,
            parallel.decode_context_parallel_size,
        )
        != (1, 1, 1)
        or config.attention_config.hisparse_config is not None
        or KVPPConfig.from_vllm_config(config).size > 1
    ):
        return None

    layer_configs = layer_cache if _HAS_LAYER_CONFIGS else None
    indexed, target, draft = {}, {}, {}
    for name, layout in layer_cache.items():
        spec = layout.spec if _HAS_LAYER_CONFIGS else layout
        is_draft = layout.is_draft if _HAS_LAYER_CONFIGS else getattr(spec, "is_draft", False)
        if is_draft:
            sliding = (
                issubclass(layout.manager_cls, SlidingWindowManager)
                if _HAS_LAYER_CONFIGS
                else isinstance(spec, SlidingWindowSpec)
            )
            if not sliding:
                return None
            draft[name] = spec
            continue
        if _HAS_LAYER_CONFIGS and layout.manager_cls is not FullAttentionManager:
            return None
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not spec.scale_dim:
            indexed[extract_layer_index(name)] = (name, spec)
        elif type(spec) is FullAttentionSpec or (_HAS_LAYER_CONFIGS and type(spec) is kvi.AttentionSpec):
            target[extract_layer_index(name)] = (name, spec)
        else:
            return None

    # Every non-draft cache must belong to exactly one KV/indexer pair.
    if not target or not draft or target.keys() != indexed.keys() or 2 * len(target) + len(draft) != len(layer_cache):
        return None
    sample = next(iter(draft.values()))
    plane_bytes = sample.real_page_size_bytes // 2
    if (
        sample.dtype != torch.bfloat16
        or sample.block_size != _KERNEL_BLOCK_SIZE
        or not _fits_planes(sample, 2, plane_bytes)
        or any(spec != sample for spec in draft.values())
    ):
        return None
    target_dtype = next(iter(target.values()))[1].dtype
    if target_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return None
    # One BF16 or two FP8 target kernel blocks occupy one draft plane.
    # Equal plane widths keep different block IDs disjoint in the slab.
    target_block_size = _KERNEL_BLOCK_SIZE * (2 if target_dtype == torch.float8_e4m3fn else 1)
    normalized = {}
    for idx in sorted(target):
        (kv_name, kv_spec), (index_name, index_spec) = target[idx], indexed[idx]
        for name, spec, components in ((kv_name, kv_spec, 2), (index_name, index_spec, 1)):
            if spec.dtype != target_dtype or spec.block_size != _KERNEL_BLOCK_SIZE:
                return None
            spec = replace(spec, block_size=target_block_size)
            if not _fits_planes(spec, components, plane_bytes):
                return None
            normalized[name] = spec
    groups = []
    order = list(normalized)
    target_group_count = min(len(target), _TARGET_GROUPS)
    pairs_per_group, extra_pairs = divmod(len(target), target_group_count)
    start = 0
    for group_idx in range(target_group_count):
        end = start + 2 * (pairs_per_group + (group_idx < extra_pairs))
        names = order[start:end]
        group = _make_group({name: normalized[name] for name in names}, layer_configs)
        if group is None:
            return None
        groups.append(group)
        start = end
    # Keep the draft's upstream spec and manager policy.
    draft_group = _make_group(draft, layer_configs, is_draft=True)
    if draft_group is None:
        return None
    groups.append(draft_group)
    logger.info_once(
        "MiniMax DSpark HMA: %d target groups of %d KV/index pairs at most, target logical block %d; "
        "one %d-layer draft group, logical block %d; plane=%d B",
        len(groups) - 1,
        pairs_per_group + bool(extra_pairs),
        target_block_size,
        len(draft),
        sample.block_size,
        plane_bytes,
    )
    return groups


def is_shared(groups):
    return bool(groups) and all(isinstance(group, MiniMaxHMAGroup) for group in groups)


def bind_draft_attention_backend(config, kv_cache_config, draft_layer_names):
    """Select the VL draft backend when the worker has its final cache layout."""
    if (
        config.model_config.hf_config.model_type != "minimax_m3_vl"
        or config.speculative_config.method != "dspark"
        or not draft_layer_names
    ):
        return

    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend

    context = config.compilation_config.static_forward_context
    layers = [context[name] for name in sorted(draft_layer_names & context.keys())]
    groups = kv_cache_config.kv_cache_groups
    use_cann = (
        is_shared(groups)
        and set(groups[-1].layer_names) == set(draft_layer_names)
        and len(layers) == len(draft_layer_names)
        and get_current_hardware_profile().supports(HardwareCapability.DEVICE_LENGTH_FLASH_ATTN)
        and not envs.VLLM_BATCH_INVARIANT
        and not getattr(config.speculative_config, "enable_adaptive_verification", False)
        and all(
            layer.get_attn_backend() in (AscendAttentionBackend, AscendFlashAttentionBackend)
            and layer.head_size == 128
            and layer.dtype in (torch.float16, torch.bfloat16)
            and layer.kv_cache_dtype in ("auto", "float16", "bfloat16")
            and layer.attn_type == AttentionType.DECODER
            and not layer.use_mm_prefix
            and getattr(layer.impl.vllm_config.model_config, "rswa_window", None) is None
            for layer in layers
        )
    )
    selected = AscendFlashAttentionBackend if use_cann else AscendAttentionBackend
    for layer in layers:
        current = layer.get_attn_backend()
        if (
            layer.head_size != 128
            or current is selected
            or current not in (AscendAttentionBackend, AscendFlashAttentionBackend)
        ):
            continue
        impl = layer.impl
        # The VL draft's 128-wide, unpadded K/V layout is identical for these
        # two backends. Bind the implementation before building metadata.
        with set_current_vllm_config(impl.vllm_config):
            layer.impl = selected.get_impl_cls()(
                impl.num_heads,
                impl.head_size,
                impl.scale,
                impl.num_kv_heads,
                impl.alibi_slopes,
                impl.sliding_window,
                layer.kv_cache_dtype,
                None,
                impl.attn_type,
                impl.kv_sharing_target_layer_name,
                sinks=impl.sinks,
            )
        layer.attn_backend = selected
    if use_cann:
        logger.info_once("MiniMax DSpark HMA: bound CANN FlashAttention to the planned draft group")


def page_bytes(groups):
    return max(sum(spec.page_size_bytes for spec in get_group_layer_layouts(group).values()) for group in groups)


def materialize(config, groups, num_blocks):
    width = page_bytes(groups)
    size = width * num_blocks
    tensors = []
    for group in groups:
        offset = 0
        for name, spec in get_group_layer_layouts(group).items():
            stride = spec.page_size_bytes
            tensors.append(
                KVCacheTensor(
                    size=size, layers=[name], offset=offset, layer_stride=stride * num_blocks, block_stride=stride
                )
            )
            offset += stride * num_blocks
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
    )


def allocate(config, allocate_tensor):
    # All groups overlay identical [plane, global block ID, byte] storage.
    # For each bank, a given ID resolves to the same offset across groups.
    # KM allocates IDs exclusively. No different IDs can alias.
    specs = {name: spec for group in config.kv_cache_groups for name, spec in get_group_layer_layouts(group).items()}
    size = config.kv_cache_tensors[0].size
    backing = allocate_tensor(size)
    raw = {}
    for desc in config.kv_cache_tensors:
        (name,) = desc.layers
        count = 1 if isinstance(specs[name], AscendSFAIndexerCacheSpec) else 2
        plane_size = desc.layer_stride // count
        raw[name] = tuple(backing.narrow(0, desc.offset + i * plane_size, plane_size) for i in range(count))
    logger.info_once(
        "MiniMax DSpark HMA backing: %d bytes, %d shared IDs, %d bytes/ID, %d layer views",
        size,
        config.num_blocks,
        size // max(config.num_blocks, 1),
        len(raw),
    )
    return raw
