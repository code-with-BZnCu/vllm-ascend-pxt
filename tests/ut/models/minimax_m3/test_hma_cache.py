# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pickle
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.config import CacheConfig
from vllm.utils.hashing import sha256
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.attention import selector as attention_selector
from vllm.v1.attention.backend import AttentionType
from vllm.v1.core import single_type_kv_cache_manager as managers
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import _project_kv_cache_groups_to_worker
from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config, get_request_block_hasher, init_none_hash
from vllm.v1.request import Request

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.device.hardware_profile import AttentionBackendFamily
from vllm_ascend.models.minimax_m3 import hma_cache
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.worker.v2 import attn_utils

_HAS_LAYER_CONFIGS = hasattr(kvi, "KVCacheLayerConfig")


@pytest.fixture
def config():
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="minimax_m3_vl"),
        hf_text_config=SimpleNamespace(model_type="minimax_m3_vl_text"),
        supports_kv_cache_grouping=False,
    )
    cache = CacheConfig(block_size=128, cache_dtype="fp8")
    cache.kv_cache_layout = "LBNHC"
    return SimpleNamespace(
        model_config=model,
        speculative_config=SimpleNamespace(method="dspark", target_model_config=model),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=cache,
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_transfer_config=None,
        additional_config={},
    )


@pytest.fixture
def builder(config):
    builder_cls = resolve_obj_by_qualname(NPUPlatform.get_kv_cache_config_builder_cls(config))
    assert builder_cls is AscendKVCacheConfigBuilder
    return builder_cls()


@pytest.fixture
def specs():
    shape = dict(block_size=128, num_kv_heads=1, head_size=128)
    target = FullAttentionSpec(**shape, dtype=torch.float8_e4m3fn)
    indexer = AscendSFAIndexerCacheSpec(**shape, dtype=torch.float8_e4m3fn)
    draft_flags = {} if _HAS_LAYER_CONFIGS else {"is_draft": True}
    draft = SlidingWindowSpec(**shape, dtype=torch.bfloat16, sliding_window=4096, **draft_flags)
    layouts = {
        **{f"model.layers.{layer}.attn": target for layer in range(60)},
        **{f"model.layers.{layer}.indexer": indexer for layer in range(60)},
        **{f"draft.layers.{layer}.attn": draft for layer in range(5)},
    }
    if not _HAS_LAYER_CONFIGS:
        return layouts

    manager = getattr(managers, "DFlashSlidingWindowManager", managers.SlidingWindowManager)
    draft_config = replace(manager.layer_config(draft, sliding_window=4096), is_draft=True)
    return {
        name: draft_config if spec is draft else managers.FullAttentionManager.layer_config(spec)
        for name, spec in layouts.items()
    }


def _replace_layout(layer, **changes):
    if _HAS_LAYER_CONFIGS:
        return replace(layer, spec=replace(layer.spec, **changes))
    return replace(layer, **changes)


@pytest.fixture(params=[("fp8", torch.float8_e4m3fn, 256), ("bfloat16", torch.bfloat16, 128)])
def shared_layout(request, config, specs):
    cache_dtype, dtype, target_block_size = request.param
    config.cache_config.cache_dtype = cache_dtype
    for name in specs:
        if name.startswith("model."):
            specs[name] = _replace_layout(specs[name], dtype=dtype)
    return specs, target_block_size


@pytest.mark.parametrize("layers", [("attn",), ("indexer",), ("attn", "indexer")])
def test_mixed_precision_falls_back(config, builder, specs, layers):
    for suffix in layers:
        layer = f"model.layers.0.{suffix}"
        specs[layer] = _replace_layout(specs[layer], dtype=torch.bfloat16)
    groups = builder.get_kv_cache_groups(config, specs.copy(), resolve_dcp_interleave=False)
    config.model_config.hf_config.model_type = "minimax_m3"
    fallback = builder.get_kv_cache_groups(config, specs, resolve_dcp_interleave=False)
    assert not hma_cache.is_shared(groups)
    assert groups == fallback
    assert set(specs) == {name for group in groups for name in group.layer_names}


def test_incomplete_layout_falls_back(config, specs):
    del specs["model.layers.0.indexer"]
    assert hma_cache.groups_for(config, specs) is None


def test_two_local_kv_heads_fall_back(config, specs):
    config.parallel_config.tensor_parallel_size = 2
    for name, layer in specs.items():
        if not name.endswith(".indexer"):
            specs[name] = _replace_layout(layer, num_kv_heads=2)
    assert hma_cache.groups_for(config, specs) is None


def test_target_padding_prevents_block_resize(config, specs):
    name = "model.layers.0.attn"
    specs[name] = _replace_layout(specs[name], page_size_padded=32 * 1024)
    assert hma_cache.groups_for(config, specs) is None


@pytest.mark.parametrize(
    ("section", "name", "value"),
    [
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("scheduler_config", "disable_hybrid_kv_cache_manager", True),
        ("speculative_config", "method", "dflash"),
        ("attention_config", "hisparse_config", object()),
        (None, "kv_transfer_config", object()),
        (None, "additional_config", {"enable_kvpp": True}),
    ],
)
def test_layout_is_disabled_when_not_eligible(config, specs, section, name, value):
    setattr(getattr(config, section) if section else config, name, value)
    assert hma_cache.groups_for(config, specs) is None


def test_layout_uses_registered_dtype_and_window(config, specs):
    config.cache_config.cache_dtype = "fp8_e4m3"
    config.cache_config.kv_cache_dtype_skip_layers = ["unused"]
    for name in specs:
        if not name.startswith("draft."):
            continue
        layer = specs[name]
        if _HAS_LAYER_CONFIGS:
            updated = layer.manager_cls.layer_config(layer.spec, sliding_window=2048)
            specs[name] = replace(updated, is_draft=True)
        else:
            specs[name] = replace(layer, sliding_window=2048)
    groups = hma_cache.groups_for(config, specs)
    assert hma_cache.is_shared(groups)
    draft = specs["draft.layers.0.attn"]
    if _HAS_LAYER_CONFIGS:
        assert groups[-1].manager_config == draft.manager_config
    else:
        assert groups[-1].kv_cache_spec is draft


@pytest.mark.parametrize(
    ("pairs", "draft_layers", "target_group_sizes", "page_kib"),
    [(61, 4, [10] + [8] * 14, 480), (1, 5, [2], 320)],
)
def test_layout_sizes_groups_and_pool_from_specs(config, specs, pairs, draft_layers, target_group_sizes, page_kib):
    layouts = {
        f"model.layers.{i}.{kind}": specs[f"model.layers.0.{kind}"]
        for i in range(pairs)
        for kind in ("attn", "indexer")
    }
    layouts.update({f"draft.layers.{i}.attn": specs[f"draft.layers.{i}.attn"] for i in range(draft_layers)})
    groups = hma_cache.groups_for(config, layouts)
    assert hma_cache.is_shared(groups)
    assert [len(group.layer_names) for group in groups] == [*target_group_sizes, draft_layers]
    assert hma_cache.page_bytes(groups) == page_kib * 1024


@pytest.mark.parametrize("hma_first", [True, False])
@pytest.mark.parametrize("cached_cann", [True, False])
def test_final_draft_backend_uses_planned_layout_on_selector_cache_hit(
    config, builder, specs, monkeypatch, hma_first, cached_cann
):
    valid_groups = builder.get_kv_cache_groups(config, specs.copy(), resolve_dcp_interleave=False)
    specs["model.layers.0.attn"] = _replace_layout(specs["model.layers.0.attn"], dtype=torch.bfloat16)
    fallback_groups = builder.get_kv_cache_groups(config, specs, resolve_dcp_interleave=False)
    assert hma_cache.is_shared(valid_groups)
    assert not hma_cache.is_shared(fallback_groups)

    draft_names = set(valid_groups[-1].layer_names)
    draft_config = copy(config)
    draft_config.cache_config = CacheConfig(block_size=128, cache_dtype="bfloat16")
    config.speculative_config.draft_model_config = SimpleNamespace(architectures=["DSparkMiniMaxDraftModel"])
    hardware = SimpleNamespace(supports=lambda _: True, attention_backend_family=AttentionBackendFamily.STANDARD)
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: draft_config)
    monkeypatch.setattr("vllm.compilation.backends.model_tag", "dspark_head")
    monkeypatch.setattr("vllm.platforms.current_platform", NPUPlatform)
    monkeypatch.setattr("vllm_ascend.platform.get_current_hardware_profile", lambda: hardware)
    monkeypatch.setattr("vllm_ascend.platform._validate_fa3_backend", lambda *_: False)
    monkeypatch.setattr("vllm_ascend.platform._validate_flash_attn_npu_3", lambda *_: False)
    monkeypatch.setattr(hma_cache, "get_current_hardware_profile", lambda: hardware)
    monkeypatch.setattr(hma_cache, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(hma_cache.envs, "VLLM_BATCH_INVARIANT", False)

    def implementation(*args, sinks=None):
        return SimpleNamespace(
            vllm_config=draft_config,
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=4096,
            attn_type=AttentionType.DECODER,
            kv_sharing_target_layer_name=None,
            sinks=sinks,
        )

    for backend in (AscendAttentionBackend, AscendFlashAttentionBackend):
        monkeypatch.setattr(backend, "get_impl_cls", staticmethod(lambda: implementation))
    selector = attention_selector.AttentionSelectorConfig(
        head_size=128,
        block_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="bfloat16",
        has_sliding_window=True,
    )
    select = attention_selector._cached_get_attn_backend
    select.cache_clear()
    try:
        if cached_cann:
            config.model_config.hf_text_config.model_type = "minimax_m3_text"
            assert select(None, selector) is AscendFlashAttentionBackend
            config.model_config.hf_text_config.model_type = "minimax_m3_vl_text"
        expected = (AscendFlashAttentionBackend, AscendAttentionBackend)
        cases = list(zip((valid_groups, fallback_groups), expected, strict=True))
        for groups, backend in cases if hma_first else reversed(cases):
            initial = select(None, selector)
            assert initial is (AscendFlashAttentionBackend if cached_cann else AscendAttentionBackend)
            layer = SimpleNamespace(
                attn_backend=initial,
                head_size=128,
                dtype=torch.bfloat16,
                kv_cache_dtype="bfloat16",
                attn_type=AttentionType.DECODER,
                use_mm_prefix=False,
                impl=implementation(),
            )
            layer.get_attn_backend = lambda layer=layer: layer.attn_backend
            config.compilation_config = SimpleNamespace(static_forward_context=dict.fromkeys(draft_names, layer))
            resolved = SimpleNamespace(kv_cache_groups=groups)
            hma_cache.bind_draft_attention_backend(config, resolved, draft_names)
            assert layer.attn_backend is backend
        assert select.cache_info().hits >= 1 and select.cache_info().currsize == 1
    finally:
        select.cache_clear()


@pytest.mark.parametrize("tp_size", [4, 8])
def test_shared_slabs_alias_matching_ids_only(config, builder, shared_layout, monkeypatch, tp_size):
    specs, target_block_size = shared_layout
    config.parallel_config.tensor_parallel_size = tp_size
    groups = builder.get_kv_cache_groups(config, specs, resolve_dcp_interleave=False)
    assert [next(iter(get_group_layer_layouts(group).values())).block_size for group in groups] == [
        target_block_size
    ] * 15 + [128]
    draft = specs["draft.layers.0.attn"]
    if _HAS_LAYER_CONFIGS:
        assert groups[-1].manager_config is draft.manager_config
        ordinary_group = kvi.KVCacheGroup.from_layers({name: specs[name] for name in groups[-1].layer_names})
        draft = draft.spec
    else:
        ordinary_group = KVCacheGroupSpec(groups[-1].layer_names, groups[-1].kv_cache_spec)
    assert get_group_layer_layouts(groups[-1])["draft.layers.0.attn"] is draft
    assert not hma_cache.is_shared([*groups[:-1], ordinary_group])
    assert builder._get_pool_bytes_per_block(config, groups) == 384 * 1024

    groups = _project_kv_cache_groups_to_worker(groups, specs)
    layout = builder.get_kv_cache_config_from_groups(config, groups, 3)
    layout = pickle.loads(pickle.dumps(layout))
    assert hma_cache.is_shared(layout.kv_cache_groups)
    assert len(layout.kv_cache_tensors) == len(specs)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    views = attn_utils._allocate_kv_cache(layout, shared_layers={}, device=torch.device("cpu"))
    for group in (groups[0], groups[1], groups[-1]):
        assert len(views[group.layer_names[0]]) == 2
    assert len(views["model.layers.0.indexer"]) == 1
    target = views[groups[0].layer_names[0]][0].reshape(3, -1)
    other = views[groups[1].layer_names[0]][0].reshape(3, -1)
    draft = views[groups[-1].layer_names[0]][0].reshape(3, -1)
    target[1].fill_(42)
    assert torch.all(other[1] == 42) and torch.all(draft[1] == 42)
    assert torch.count_nonzero(draft[0]) == torch.count_nonzero(draft[2]) == 0
    assert torch.count_nonzero(views[groups[0].layer_names[0]][1]) == 0


def test_prefix_cache_reuses_blocks_across_group_sizes(config, builder, shared_layout, monkeypatch):
    from vllm.v1.core import kv_cache_utils

    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", None, raising=False)
    monkeypatch.setattr(kv_cache_utils, "_NONE_HASH_SEED", None, raising=False)
    init_none_hash(sha256)
    specs, target_block_size = shared_layout
    groups = builder.get_kv_cache_groups(config, specs, resolve_dcp_interleave=False)
    layout = builder.get_kv_cache_config_from_groups(config, groups, 1024)
    manager_options = {} if _HAS_LAYER_CONFIGS else {"use_eagle": True}
    manager = KVCacheManager(
        generate_scheduler_kv_cache_config([layout]),
        max_model_len=8192,
        scheduler_block_size=target_block_size,
        hash_block_size=128,
        **manager_options,
    )
    tokens = list(range(6144))
    request_args = dict(
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=get_request_block_hasher(128, sha256),
    )
    cold = Request("cold", **request_args)
    assert manager.allocate_slots(cold, len(tokens)) is not None
    manager.free(cold)

    hits, matched, *_ = manager.get_computed_blocks(Request("warm", **request_args))
    assert 4096 <= matched < len(tokens)
    assert len(hits.blocks) == 16
    ids = [block.block_id for group in hits.blocks for block in group if not block.is_null]
    assert len(ids) == len(set(ids))
