"""ROCm Inkling2 prefill sequence parallelism of the residual stream.

Rank r owns rows [r * S, (r + 1) * S) of the step's Tpad = W * S rows (T padded up to a multiple of W). Between
the collectives each rank keeps a window of S + HALO rows: HALO rows before its block (rank 0: after it), so the
causal short convolution of its block sees three rows of history. The attention and MoE outputs are reduced with
a row-block reduce-scatter (QuickReduce INT4) into the window instead of an all-reduce; the attention input is
computed on the block and all-gathered in FP8 (per-128-channel scales), the MoE input is routed and MX-quantized on the block and its
packed rows are all-gathered exactly. Conv states are updated by the rank owning each sequence's last row and
synchronized across ranks once at the end of the forward (decode runs replicated).

It applies on gfx950 with the experts of every layer on AITER's fused MoE, EP over the attention TP ranks (TP > 1),
to plain extend steps of MIN_TOKENS up to the chunked-prefill size (``wanted`` and ``applies``). It changes the
numerics: one INT4 quantization per sum instead of two per all-reduce, and the attention input passes
through FP8.
"""

import os
from contextlib import contextmanager

import msgspec
import torch

from sglang.kernels.ops.communication import quick_rs_ag_hip
from sglang.kernels.ops.communication.quick_rs_ag_hip import INT4, RAW, QuickRsAg
from sglang.kernels.ops.quantization import inkling2_fp8_rows
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_schedule
from sglang.srt.utils import is_gfx95_supported, is_hip

# Short-convolution width - 1: the rows of history a window carries before its block.
HALO = 3
# Shorter extend steps keep the all-reduces: the gathers and the conv-state sync cost more than they save there.
# With GrandMoE's fused IPC halo (zero NCCL / zero gather_rows), SP wins down to 2048 tokens.
MIN_TOKENS = 8192
GRAND_MOE_SP_MIN_TOKENS = 2048


def _fused_sconv_enabled() -> bool:
    return (
        os.environ.get("SGLANG_INKLING2_FUSED_SCONV", "0").strip() == "1"
        or os.environ.get("SGLANG_INKLING2_SP_FUSED_MLP_SCONV", "0").strip() == "1"
    )


_fused_mlp_sconv_enabled = _fused_sconv_enabled


def _get_sp_short_conv_mod():
    try:
        from aiter.ops.flydsl import sp_short_conv as mod
    except ImportError:
        return None
    return mod


def _min_tokens() -> int:
    env_val = os.environ.get("SGLANG_INKLING2_SP_MIN_TOKENS")
    if env_val is not None:
        return int(env_val)
    if (
        envs.SGLANG_AITER_GRAND_MOE.get()
        and int(envs.SGLANG_AITER_GRAND_MOE_MIN_TOKENS.get())
        <= GRAND_MOE_SP_MIN_TOKENS
    ):
        return GRAND_MOE_SP_MIN_TOKENS
    return MIN_TOKENS
# The q / k / v gather of a global layer (3 bf16 rows per token) is the largest call on the layers' instance.
_GATHER_ROW_BYTES = 3 * 2


class _Comms:
    """The layers' collectives alternate AG RS AG RS on one QuickRsAg, as it requires; the final hidden gather
    (one extra AG per step) goes through PyNccl, which has no alternation rule."""

    def __init__(self, max_tokens: int, hidden: int):
        group = get_parallel().attn_tp_group
        self.world, self.rank = group.world_size, group.rank_in_group
        # PyNccl: exact collectives that CUDA graphs can capture (a torch.distributed collective inside a captured
        # prefill graph trips the NCCL watchdog's event queries: hipErrorCapturedEvent).
        self.pynccl = group.require_pynccl_comm("Inkling2 prefill SP")
        self.layers = QuickRsAg(
            group.cpu_group, max_tokens * hidden * _GATHER_ROW_BYTES, INT4
        )
        self.max_tokens = max_tokens
        self.sp_halo_ctx = None
        if _fused_mlp_sconv_enabled():
            mod = _get_sp_short_conv_mod()
            if mod is not None:
                self.sp_halo_ctx = mod.get_or_create_sp_halo_ctx(
                    group.device_group, model_dim=hidden, halo_rows=HALO
                )


_COMMS: _Comms | None = None
_ACTIVE: "SpStep | None" = None
_ACTIVE_NON_SP: "NonSpSconvStep | None" = None


def _max_tokens(hidden: int, world: int) -> int:
    """The largest step SP serves: the chunked-prefill size, within QuickRsAg's 1 GiB per call, a multiple of
    the world size (the padded step fills the buffer); 0 without chunked prefill."""
    chunk = get_schedule().chunked_prefill_size or 0
    if chunk <= 0:
        return 0
    cap = quick_rs_ag_hip._MAX_BYTES // (hidden * _GATHER_ROW_BYTES)
    return min(chunk, cap) // world * world


def wanted(hidden: int, conv_width: int, aiter_experts: bool) -> bool:
    """Whether a model of this shape runs prefill SP on this rank's setup: gfx950, every layer's experts on
    AITER's fused MoE (it takes the pre-quantized packed input), EP over the attention TP ranks of a world quick
    RS/AG serves with a PyNccl communicator, width-4 short convolutions, and chunked prefill of at least MIN_TOKENS. Every rank decides the
    same."""
    if not (
        is_hip() and is_gfx95_supported() and aiter_experts and conv_width == HALO + 1
    ):
        return False
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    parallel = get_parallel()
    world = parallel.attn_tp_size
    return (
        world > 1
        and parallel.moe_tp_size == 1
        and parallel.moe_ep_size == world
        and quick_rs_ag_hip.supported(world)
        and parallel.attn_tp_group.get_available_pynccl_comm() is not None
        and inkling2_moe_aiter.takes_quantized_input()
        and _max_tokens(hidden, world) >= _min_tokens()
    )


def init(hidden: int) -> None:
    """At model init, before the KV pool is sized: allocate the communication buffers."""
    global _COMMS
    if _COMMS is None:
        world = get_parallel().attn_tp_size
        _COMMS = _Comms(_max_tokens(hidden, world), hidden)


def active() -> "SpStep | None":
    return _ACTIVE


def active_non_sp() -> "NonSpSconvStep | None":
    return _ACTIVE_NON_SP


class SpStep(msgspec.Struct):
    """One SP forward: the row layout, the window's conv metadata and the conv-state staging."""

    comms: _Comms
    tokens: int
    shard: int
    offset: int  # first window row in the padded step
    block_start: int  # the block's first row within the window
    conv: dict  # SconvExtendMetadata for the window
    query_start_loc: torch.Tensor  # window-clamped, int32
    slots: (
        torch.Tensor
    )  # conv-state slots written this step (sequences, then track snapshots), int64
    owned: torch.Tensor  # slots whose source rows this rank owns, bool
    track_rows: torch.Tensor | None  # window rows of the track snapshots
    staged: list = []  # the conv caches this step wrote, in order
    staged_next: list = []  # optional separate next_state [M, 3, D] per staged cache
    num_fused_layers: int = 0
    next_state_pool: torch.Tensor | None = None
    next_state_idx: int = 0
    pending_fused_sconv: bool = False

    def can_use_fused_local_sconv(self, conv_module) -> bool:
        """Whether the standalone 1-launch fused sconv kernel applies locally (ctx=None,
        zero IPC) when the window's halo rows are already populated (e.g. SP attn_sconv)."""
        if not (
            _fused_sconv_enabled()
            and self.shard >= HALO
            and getattr(conv_module, "extend_residual", False)
            and not getattr(conv_module, "is_dynamic", False)
            and conv_module.kernel_size[0] == HALO + 1
            and _get_sp_short_conv_mod() is not None
        ):
            return False
        cache = conv_module._sconv_cache()
        return (
            cache.dtype == torch.bfloat16
            and cache.stride(2) == 1
            and (cache.stride(0) * 2) % 16 == 0
            and (cache.stride(1) * 2) % 16 == 0
        )

    def can_use_fused_mlp_sconv(self, conv_module) -> bool:
        """Whether the standalone 1-launch fused post-MoE sconv kernel applies.
        Never gates on track_rows is None: captured prefill graphs always populate
        inert track_rows and the kernel handles runtime-masked track_mask inline."""
        return (
            getattr(self.comms, "sp_halo_ctx", None) is not None
            and self.can_use_fused_local_sconv(conv_module)
        )

    def set_pending_fused_sconv(self, enabled: bool = True) -> None:
        self.pending_fused_sconv = enabled

    def consume_pending_fused_sconv(self) -> bool:
        enabled = self.pending_fused_sconv
        self.pending_fused_sconv = False
        return enabled

    def alloc_next_state(self, cache: torch.Tensor) -> torch.Tensor:
        """Return a contiguous (M, HALO, D) staging view for a fused sconv layer."""
        m = int(self.slots.shape[0])
        shape_tail = tuple(cache.shape[1:])
        if self.num_fused_layers > 0:
            if (
                self.next_state_pool is None
                or self.next_state_pool.dtype != cache.dtype
                or tuple(self.next_state_pool.shape[2:]) != shape_tail
            ):
                self.next_state_pool = cache.new_empty(
                    (self.num_fused_layers, m, *shape_tail)
                )
                self.next_state_idx = 0
            if self.next_state_idx < self.next_state_pool.shape[0]:
                view = self.next_state_pool[self.next_state_idx]
                self.next_state_idx += 1
                return view
        return cache.new_empty((m, *shape_tail))

    @property
    def padded(self) -> int:
        return self.shard * self.comms.world

    @property
    def window_rows(self) -> int:
        return self.shard + HALO

    def block(self, window: torch.Tensor) -> torch.Tensor:
        return window[self.block_start : self.block_start + self.shard]

    def window(self, full: torch.Tensor) -> torch.Tensor:
        """This rank's window of a (T, ...) tensor every rank holds."""
        if full.shape[0] != self.padded:
            full = torch.nn.functional.pad(full, (0, 0, 0, self.padded - full.shape[0]))
        return full[self.offset : self.offset + self.window_rows].contiguous()

    def gather(self, block: torch.Tensor) -> torch.Tensor:
        """Exact all-gather of this rank's block rows ((S, H) or stacked (n, S, H)) -> (T, H) / (n, T, H)."""
        full = self.comms.layers.all_gather(block.contiguous(), level=RAW)
        return full[..., : self.tokens, :]

    def gather_hidden(self, block: torch.Tensor) -> torch.Tensor:
        """The step's final hidden rows from every rank's (S, H) block -> (T, H), exactly. Not on the layers'
        QuickRsAg: one more all-gather per step would break its RS / AG alternation from the next step on."""
        full = block.new_empty((self.padded, *block.shape[1:]))
        with self.comms.pynccl.change_state(enable=True):
            self.comms.pynccl.all_gather(full, block.contiguous())
        return full[: self.tokens]

    def window_from_block(self, block: torch.Tensor) -> torch.Tensor:
        """(S, H) block owned by this rank -> (S + HALO, H) window via PyNccl all-gather."""
        full = block.new_empty((self.padded, *block.shape[1:]))
        with self.comms.pynccl.change_state(enable=True):
            self.comms.pynccl.all_gather(full, block.contiguous())
        return self.window(full)

    def gather_attention_input(self, block: torch.Tensor) -> torch.Tensor:
        """gather() of the attention input through FP8 e4m3 rows with per-128-channel scales where the packed format
        takes it (bf16, hidden a multiple of 512): quantized here, the packed bytes all-gathered exactly, the step's
        rows dequantized to bf16 (n, T, H) / (T, H)."""
        hidden = block.shape[-1]
        if block.dtype != torch.bfloat16 or not inkling2_fp8_rows.fits(hidden):
            return self.gather(block)
        packed = self.comms.layers.all_gather(
            inkling2_fp8_rows.quantize_rows(block.contiguous()), level=RAW
        )
        return inkling2_fp8_rows.dequantize_rows(packed, hidden)[..., : self.tokens, :]

    def gather_rows(self, *parts: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Exact all-gather of up to 4 per-row tensors of this rank's block (each (S, ...), any dtype, a multiple
        of 16 bytes) in one call, straight from and into the parts -> (T, ...) each."""
        full = self.comms.layers.all_gather_parts(*(p.contiguous() for p in parts))
        return tuple(f[: self.tokens] for f in full)

    def reduce_scatter(self, partial_sums: torch.Tensor) -> torch.Tensor:
        """(T, H) per-rank partial sums -> this rank's window of the sum (INT4: one quantization per sum)."""
        if partial_sums.dtype != torch.bfloat16:
            partial_sums = partial_sums.to(torch.bfloat16)
        if partial_sums.shape[0] != self.padded:
            partial_sums = torch.nn.functional.pad(
                partial_sums, (0, 0, 0, self.padded - partial_sums.shape[0])
            )
        return self.comms.layers.reduce_scatter(
            partial_sums.contiguous(), halo_rows=HALO
        )

    def stage_conv_state(
        self, cache: torch.Tensor, next_state: torch.Tensor | None = None
    ) -> None:
        """Register a conv cache for end-of-step sync. When next_state is given
        (shape [len(slots), HALO, D]), sync reads owned states from next_state
        (leaving cache immutable during conv) and commits synced states into cache."""
        while len(self.staged_next) < len(self.staged):
            self.staged_next.append(None)
        self.staged.append(cache)
        self.staged_next.append(next_state)

    def sync_conv_states(self) -> None:
        """Every rank's caches get every owner's states: one exact sum (one owner + zeros) over all modules. The
        caches are grouped into strided views of their conv-state pools, so each group takes one gather of the
        slots (or direct view of staged next_states) and one write back instead of several kernels per module."""
        if not self.staged:
            return
        slots = self.slots.clamp(min=0)
        live = self.slots >= 0
        # index_select, not a 0-d tensor index: that reads the index on the host, which graph capture forbids.
        first = torch.argmax(live.to(torch.int32)).view(1)
        # Dead entries (padding sequences, untracked snapshots) rewrite the first live entry with its own value:
        # an index_put with duplicate indices is only deterministic when the duplicates carry equal values.
        index = torch.where(live, self.slots, self.slots.index_select(0, first))
        next_states = list(self.staged_next)
        if len(next_states) < len(self.staged):
            next_states.extend([None] * (len(self.staged) - len(next_states)))
        paired = _paired_pool_views(self.staged, next_states)
        src_blocks = [
            ns_pool if ns_pool is not None else cache_pool[:, slots]
            for cache_pool, ns_pool in paired
        ]
        rows = torch.cat(src_blocks) if len(src_blocks) > 1 else src_blocks[0]
        extra = (1,) * (rows.dim() - 2)
        # Exact zeros from non-owners, whatever their slot holds, so the sum is the owner's value.
        zero = torch.zeros((), dtype=rows.dtype, device=rows.device)
        rows = torch.where(self.owned.view(1, -1, *extra), rows, zero)
        with self.comms.pynccl.change_state(enable=True):
            self.comms.pynccl.all_reduce(rows)
        rows = torch.where(live.view(1, -1, *extra), rows, rows.index_select(1, first))
        start = 0
        for cache_pool, _ in paired:
            cache_pool[:, index] = rows[start : start + cache_pool.shape[0]]
            start += cache_pool.shape[0]


def _paired_pool_views(
    caches: list[torch.Tensor], next_states: list[torch.Tensor | None]
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """Like _pool_views, preserving pairing between each cache view and its
    optional immutable next_state staging view."""
    groups: dict = {}
    for cache, ns in zip(caches, next_states, strict=True):
        key = (
            cache.untyped_storage().data_ptr(),
            tuple(cache.shape),
            cache.stride(),
            cache.dtype,
            ns is not None,
        )
        groups.setdefault(key, []).append((cache, ns))
    paired: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    for run in groups.values():
        c_run = [c for c, _ in run]
        ns_run = [ns for _, ns in run]
        has_ns = ns_run[0] is not None
        offsets = [cache.storage_offset() for cache in c_run]
        stride = offsets[1] - offsets[0] if len(c_run) > 1 else 0
        if (
            len(c_run) > 1
            and stride > 0
            and all(b - a == stride for a, b in zip(offsets, offsets[1:]))
        ):
            head = c_run[0]
            c_view = head.as_strided(
                (len(c_run), *head.shape),
                (stride, *head.stride()),
                head.storage_offset(),
            )
            if has_ns:
                ns_views = _pool_views(ns_run)
                ns_view = (
                    ns_views[0] if len(ns_views) == 1 else torch.cat(ns_views, dim=0)
                )
            else:
                ns_view = None
            paired.append((c_view, ns_view))
        else:
            for c, ns in run:
                paired.append((c.unsqueeze(0), ns.unsqueeze(0) if ns is not None else None))
    return paired


def _pool_views(caches: list[torch.Tensor]) -> list[torch.Tensor]:
    """Strided (L, slots, ...) views covering the caches: caches sharing storage, shape, strides and dtype (one
    conv-state pool stream; the staging order interleaves the streams) whose storage offsets, in staging order,
    step by one fixed positive stride (the pool's layer stride) form one view; any other cache is a view of its
    own. Rows are gathered from and written back through the same views, so the grouping changes no value."""
    groups: dict = {}
    for cache in caches:
        key = (
            cache.untyped_storage().data_ptr(),
            tuple(cache.shape),
            cache.stride(),
            cache.dtype,
        )
        groups.setdefault(key, []).append(cache)
    views = []
    for run in groups.values():
        offsets = [cache.storage_offset() for cache in run]
        stride = offsets[1] - offsets[0] if len(run) > 1 else 0
        if (
            len(run) > 1
            and stride > 0
            and all(b - a == stride for a, b in zip(offsets, offsets[1:]))
        ):
            head = run[0]
            views.append(
                head.as_strided(
                    (len(run), *head.shape),
                    (stride, *head.stride()),
                    head.storage_offset(),
                )
            )
        else:
            views.extend(cache.unsqueeze(0) for cache in run)
    return views


def _owner_mask(last_rows: torch.Tensor, shard: int, rank: int) -> torch.Tensor:
    return (last_rows // shard) == rank


def _build_step(comms, tokens, meta, track_dst, track_mask, *, num_fused_layers: int = 0):
    world, rank = comms.world, comms.rank
    shard = -(-tokens // world)
    offset = 0 if rank == 0 else rank * shard - HALO
    block_start = 0 if rank == 0 else HALO
    rows = shard + HALO
    pre = meta.precomputed
    si = pre["si"]
    if (
        si.shape[0] < shard * world
    ):  # eager steps of T % W != 0 tokens: the padding rows extend the last sequence
        si = torch.cat([si, si[-1:].expand(shard * world - si.shape[0])])
    conv = dict(
        safe_idx=pre["safe_idx"],
        cache_mask=pre["cache_mask"],
        cu=(pre["cu"] - offset).clamp(0, rows),
        si=si[offset : offset + rows],
    )
    qsl = meta.query_start_loc.long()
    seq_lens = qsl[1:] - qsl[:-1]
    # A sequence's state comes from its last row; zero-length (slot-padding) sequences keep their state.
    seq_owned = _owner_mask(qsl[1:] - 1, shard, rank) & (seq_lens > 0)
    slots = meta.cache_indices.long().clone()
    slots = torch.where(seq_lens > 0, slots, torch.full_like(slots, -1))
    owned = seq_owned
    track_rows = None
    if meta.track_conv_indices is not None:
        last = meta.track_conv_indices[:, -1].long()
        track_owned = _owner_mask(last, shard, rank) & track_mask
        dst = torch.where(
            track_mask, track_dst.long(), torch.full_like(track_dst.long(), -1)
        )
        slots, owned = torch.cat([slots, dst]), torch.cat([owned, track_owned])
        track_rows = (meta.track_conv_indices.long() - offset).clamp(0, rows - 1)
    return SpStep(
        comms=comms,
        tokens=tokens,
        shard=shard,
        offset=offset,
        block_start=block_start,
        conv=conv,
        query_start_loc=(qsl - offset).clamp(0, rows).to(torch.int32),
        slots=slots,
        owned=owned,
        track_rows=track_rows,
        staged=[],
        staged_next=[],
        num_fused_layers=num_fused_layers,
    )


def applies(forward_batch, tokens: int) -> bool:
    # Plain extend only: no mixed decode rows, no speculative verify / draft or dLLM steps.
    return (
        _COMMS is not None
        and forward_batch.forward_mode == ForwardMode.EXTEND
        and _min_tokens() <= tokens <= _COMMS.max_tokens
    )


@contextmanager
def step(forward_batch, tokens: int, conv_meta, *, num_fused_layers: int = 0):
    """Run the body as one SP forward; conv states are synchronized when it ends."""
    global _ACTIVE
    _ACTIVE = _build_step(
        _COMMS,
        tokens,
        conv_meta,
        conv_meta.track_cache_indices,
        forward_batch.mamba_track_mask,
        num_fused_layers=num_fused_layers,
    )
    try:
        yield _ACTIVE
        _ACTIVE.sync_conv_states()
    finally:
        _ACTIVE = None


class NonSpSconvStep(msgspec.Struct):
    """One non-SP prefill/extend step using sp_fused_sconv(ctx=None) with batched
    end-of-step conv-state commit (keeps sconv_cache strictly read-only during conv)."""

    slots: torch.Tensor
    owned: torch.Tensor
    track_rows: torch.Tensor | None
    track_mask: torch.Tensor | None
    staged: list = []
    staged_next: list = []
    num_fused_layers: int = 0
    next_state_pool: torch.Tensor | None = None
    next_state_idx: int = 0

    def can_use(self, conv_module, hidden_states, attention, partial) -> bool:
        if not (
            getattr(conv_module, "extend_residual", False)
            and not getattr(conv_module, "is_dynamic", False)
            and conv_module.kernel_size[0] == HALO + 1
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and hidden_states.shape[-1] % 8 == 0
        ):
            return False
        if attention is not None and (
            attention.dtype != torch.bfloat16 or not attention.is_contiguous()
        ):
            return False
        if partial is not None and (
            partial.dtype not in (torch.bfloat16, torch.float32)
            or not partial.is_contiguous()
        ):
            return False
        cache = conv_module._sconv_cache()
        return (
            cache.dtype == torch.bfloat16
            and cache.stride(2) == 1
            and (cache.stride(0) * 2) % 16 == 0
            and (cache.stride(1) * 2) % 16 == 0
        )

    def alloc_next_state(self, cache: torch.Tensor) -> torch.Tensor:
        m = int(self.slots.shape[0])
        shape_tail = tuple(cache.shape[1:])
        if self.num_fused_layers > 0:
            if (
                self.next_state_pool is None
                or self.next_state_pool.dtype != cache.dtype
                or tuple(self.next_state_pool.shape[2:]) != shape_tail
            ):
                self.next_state_pool = cache.new_empty(
                    (self.num_fused_layers, m, *shape_tail)
                )
                self.next_state_idx = 0
            if self.next_state_idx < self.next_state_pool.shape[0]:
                view = self.next_state_pool[self.next_state_idx]
                self.next_state_idx += 1
                return view
        return cache.new_empty((m, *shape_tail))

    def stage(self, cache: torch.Tensor, next_state: torch.Tensor) -> None:
        self.staged.append(cache)
        self.staged_next.append(next_state)

    def commit_conv_states(self) -> None:
        """Commit staged next_state slots back into each conv-state pool in one
        vectorized scatter per pool (CUDAGraph-safe, no host sync)."""
        if not self.staged:
            return
        safe_slots = self.slots.clamp(min=0)
        live = self.slots >= 0
        first = torch.argmax(live.to(torch.int32)).view(1)
        first_slot = safe_slots.index_select(0, first)
        index = torch.where(live, safe_slots, first_slot)
        for cache_pool, ns_pool in _paired_pool_views(self.staged, self.staged_next):
            first_val = torch.where(
                live.index_select(0, first).view(1, 1, 1, 1),
                ns_pool.index_select(1, first),
                cache_pool[:, first_slot],
            )
            rows = torch.where(live.view(1, -1, 1, 1), ns_pool, first_val)
            cache_pool[:, index] = rows


@contextmanager
def non_sp_sconv_step(forward_batch, conv_meta, *, num_fused_layers: int = 0):
    """Enable fused single-GPU (ctx=None) short convolution for a non-SP extend step."""
    global _ACTIVE_NON_SP
    mode = forward_batch.forward_mode
    if not (
        _fused_sconv_enabled()
        and is_hip()
        and is_gfx95_supported()
        and mode.is_extend()
        and not mode.is_target_verify()
        and conv_meta is not None
        and _get_sp_short_conv_mod() is not None
    ):
        yield None
        return
    qsl = conv_meta.query_start_loc.long()
    seq_lens = qsl[1:] - qsl[:-1]
    slots = conv_meta.cache_indices.long().clone()
    slots = torch.where(seq_lens > 0, slots, torch.full_like(slots, -1))
    owned = torch.ones_like(slots, dtype=torch.bool)
    track_rows = None
    track_mask = None
    if conv_meta.track_conv_indices is not None:
        track_rows = conv_meta.track_conv_indices.long()
        track_mask = forward_batch.mamba_track_mask
        dst = torch.where(
            track_mask,
            conv_meta.track_cache_indices.long(),
            torch.full_like(conv_meta.track_cache_indices.long(), -1),
        )
        slots = torch.cat([slots, dst])
        owned = torch.cat([owned, torch.ones_like(dst, dtype=torch.bool)])
    _ACTIVE_NON_SP = NonSpSconvStep(
        slots=slots,
        owned=owned,
        track_rows=track_rows,
        track_mask=track_mask,
        staged=[],
        staged_next=[],
        num_fused_layers=num_fused_layers,
    )
    try:
        yield _ACTIVE_NON_SP
        _ACTIVE_NON_SP.commit_conv_states()
    finally:
        _ACTIVE_NON_SP = None
