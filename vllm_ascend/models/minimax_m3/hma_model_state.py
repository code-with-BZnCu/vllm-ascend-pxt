# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import nullcontext

from vllm.logger import logger

from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.models.minimax_m3.hma_cache import is_shared
from vllm_ascend.models.minimax_m3.msa_m3 import reuse_minimax_m3_group_metadata
from vllm_ascend.worker.v2.model_states.default import AscendModelState


class MiniMaxHMAModelState(AscendModelState):
    """Use exact device lengths for the supported MiniMax DSpark backends."""

    _skip_spec_cpu_length_sync = False

    def initialize_spec_cpu_length_sync(self, runner) -> None:
        self._skip_spec_cpu_length_sync = False
        if not is_shared(runner.kv_cache_config.kv_cache_groups):
            return

        target_groups = runner.attn_groups[:-1]
        target_backends = {group.backend.get_name() for groups in target_groups for group in groups}
        draft_groups = [group for groups in runner.speculator.attn_groups for group in groups]
        if (
            not draft_groups
            or any(group.backend is not AscendFlashAttentionBackend for group in draft_groups)
            or target_backends != {"ASCEND_MINIMAX_M3_SPARSE", "ASCEND_MINIMAX_M3_SPARSE_INDEXER"}
            or runner.sync_spec_pp_cpu_counts
            or runner.ascend_config.sparse_kv_offload_config.enabled
            or runner.speculative_config.enable_adaptive_verification
        ):
            return

        self._skip_spec_cpu_length_sync = True
        logger.info_once("MiniMax DSpark HMA: using device-only speculative sequence lengths")
        draft_layer_names = runner.speculator.draft_attn_layer_names
        if runner.attn_groups[-1] and all(
            group.backend is AscendFlashAttentionBackend
            and group.layer_names
            and draft_layer_names.issuperset(group.layer_names)
            for group in runner.attn_groups[-1]
        ):
            # The speculator builds metadata for its own draft group.
            runner.attn_groups = [*target_groups, []]
            logger.info_once("MiniMax DSpark HMA: leaving draft schedules to the speculator")

    def can_skip_spec_cpu_length_sync(self) -> bool:
        return self._skip_spec_cpu_length_sync

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        share = is_shared(kv_cache_config.kv_cache_groups) and model_specific_attn_metadata is None
        with reuse_minimax_m3_group_metadata() if share else nullcontext():
            return super().prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
