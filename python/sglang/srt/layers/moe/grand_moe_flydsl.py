# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Aiter FlyDSL Grand MoE (gfx950) adapter and shared context registry."""

from __future__ import annotations

import atexit
import contextlib
import inspect
import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported, is_hip

logger = logging.getLogger(__name__)

SUPPORTED_MODEL_DIMS: tuple[int, ...] = (
    2048,
    2560,
    3584,
    4096,
    4608,
    5120,
    6144,
    7168,
    8192,
)
SUPPORTED_A_DTYPES: tuple[str, ...] = ("fp8", "fp4", "bf16")
SUPPORTED_H_DTYPES: tuple[str, ...] = ("fp8", "fp4", "bf16")
SUPPORTED_GATE_MODES: tuple[str, ...] = ("separated", "interleave")
SUPPORTED_ACTS: tuple[str, ...] = ("situ_glu", "silu_glu", "silu_clamped")
SUPPORTED_EPILOGUE_MODES: tuple[str, ...] = (
    "raw_bf16",
    "rmsnorm_only",
    "add_rmsnorm",
)

_CTX_CACHE: dict[tuple, Any] = {}


@dataclass
class GrandMoeConfig:
    tp_size: int
    ep_size: int
    model_dim: int
    inter_dim_total: int
    num_experts_total: int
    topk: int
    a_dtype: str = "fp8"
    h_dtype: str = "fp4"
    act: str = "situ_glu"
    situ_beta1: float = 4.0
    situ_beta2: float = 25.0
    clamp_limit: float = float("inf")
    gate_mode: str = "separated"
    input_sp: bool = False
    output_sp: bool = False
    epilogue_mode: str = "raw_bf16"
    max_tokens: int = 16384
    tp2_relays: int = 0
    relay_devices: tuple[int, ...] | None = None


def _import_aiter_grand_moe():
    try:
        from aiter.ops.flydsl import grand_moe as gm_mod
    except ImportError:
        return None
    return gm_mod


def is_grand_moe_available() -> bool:
    return (
        is_hip()
        and is_gfx95_supported()
        and _import_aiter_grand_moe() is not None
    )


def should_use_grand_moe(
    num_tokens_global: int,
    *,
    model_dim: int,
    inter_dim: int = 0,
    a_dtype: str = "fp8",
    h_dtype: str = "fp4",
    gate_mode: str = "separated",
    act: str = "situ_glu",
    min_tokens: int | None = None,
    check_available: bool = True,
) -> bool:
    if not envs.SGLANG_AITER_GRAND_MOE.get():
        return False
    if model_dim not in SUPPORTED_MODEL_DIMS:
        return False
    if inter_dim > 0 and inter_dim % 64 != 0:
        return False
    if a_dtype not in SUPPORTED_A_DTYPES or h_dtype not in SUPPORTED_H_DTYPES:
        return False
    if gate_mode not in SUPPORTED_GATE_MODES or act not in SUPPORTED_ACTS:
        return False
    threshold = (
        int(min_tokens)
        if min_tokens is not None
        else int(envs.SGLANG_AITER_GRAND_MOE_MIN_TOKENS.get())
    )
    if num_tokens_global < threshold:
        return False
    return not check_available or is_grand_moe_available()


def resolve_t_global(local_tokens: int, world: int, input_sp: bool) -> int:
    global_num_tokens = get_dp_global_num_tokens()
    if (
        isinstance(global_num_tokens, (list, tuple))
        and global_num_tokens
        and all(isinstance(n, int) for n in global_num_tokens)
        and not is_dsa_enable_prefill_cp()
    ):
        return sum(int(n) for n in global_num_tokens)
    return int(local_tokens) * world if input_sp else int(local_tokens)


def resolve_grand_moe_group(tp_size: int, ep_size: int):
    world = tp_size * ep_size
    if world <= 1:
        return None
    parallel = get_parallel()
    if tp_size == 1:
        return parallel.moe_ep_group.device_group
    if ep_size == 1:
        return parallel.moe_tp_group.device_group
    return parallel.world_group.device_group


def _device_index(device: torch.device | int | None) -> int:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else 0
    if isinstance(device, int):
        return device
    if device.index is not None:
        return device.index
    if device.type == "cpu":
        return -1
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


def _ctx_cache_key(
    config: GrandMoeConfig, group: Any, device: torch.device | int | None
) -> tuple:
    return (
        id(group) if group is not None else None,
        config.tp_size,
        config.ep_size,
        config.model_dim,
        config.inter_dim_total,
        config.num_experts_total,
        config.topk,
        config.tp2_relays,
        _device_index(device),
    )


def get_or_create_grand_moe_ctx(
    config: GrandMoeConfig,
    *,
    group: Any = None,
    device: torch.device | int | None = None,
) -> Any:
    key = _ctx_cache_key(config, group, device)
    ctx = _CTX_CACHE.get(key)
    if (
        ctx is not None
        and not getattr(ctx, "_closed", False)
        and getattr(ctx, "max_tokens", 0) >= config.max_tokens
    ):
        return ctx
    if ctx is not None:
        with contextlib.suppress(Exception):
            ctx.close()

    gm_mod = _import_aiter_grand_moe()
    if gm_mod is None:
        raise ImportError(
            "aiter.ops.flydsl.grand_moe is required when SGLANG_AITER_GRAND_MOE=1"
        )

    target_device = device
    if target_device is None:
        target_device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

    get_fn = getattr(gm_mod, "get_or_create_ctx", None)
    if callable(get_fn):
        ctx = get_fn(
            group=group,
            tp_size=config.tp_size,
            ep_size=config.ep_size,
            t_global=config.max_tokens,
            model_dim=config.model_dim,
            inter_dim_total=config.inter_dim_total,
            num_experts_total=config.num_experts_total,
            topk=config.topk,
            tp2_relays=config.tp2_relays,
            relay_devices=config.relay_devices,
            device=target_device,
        )
    else:
        ctx = gm_mod.GrandMoeContext(
            group,
            tp_size=config.tp_size,
            ep_size=config.ep_size,
            max_tokens=config.max_tokens,
            model_dim=config.model_dim,
            inter_dim_total=config.inter_dim_total,
            num_experts_total=config.num_experts_total,
            topk=config.topk,
            tp2_relays=config.tp2_relays,
            relay_devices=config.relay_devices,
            device=target_device,
        )
    _CTX_CACHE[key] = ctx
    return ctx


def close_all_grand_moe_contexts() -> None:
    for ctx in list(_CTX_CACHE.values()):
        with contextlib.suppress(Exception):
            ctx.close()
    _CTX_CACHE.clear()


atexit.register(close_all_grand_moe_contexts)


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


class GrandMoeFlydslRunner:
    """Thin SGLang lifecycle and dispatch wrapper around `aiter.ops.flydsl.grand_moe`."""

    def __init__(
        self,
        config: GrandMoeConfig,
        *,
        group: Any = None,
        device: torch.device | int | None = None,
    ) -> None:
        self.config = config
        self.group = group
        self.device = device
        self._ctx: Any = None

    def prepare(self) -> Any:
        self._ctx = get_or_create_grand_moe_ctx(
            self.config, group=self.group, device=self.device
        )
        return self._ctx

    def close(self) -> None:
        if self._ctx is not None:
            key = _ctx_cache_key(self.config, self.group, self.device)
            _CTX_CACHE.pop(key, None)
            with contextlib.suppress(Exception):
                self._ctx.close()
            self._ctx = None

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        a_dtype: str | None = None,
        h_dtype: str | None = None,
        act: str | None = None,
        situ_beta1: float | None = None,
        situ_beta2: float | None = None,
        clamp_limit: float | None = None,
        gate_mode: str | None = None,
        input_sp: bool | None = None,
        output_sp: bool | None = None,
        halo_rows: int = 0,
        epilogue_mode: str | None = None,
        norm_weight: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        t_global: int | None = None,
        ctx: Any = None,
        out: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        out_scale: torch.Tensor | None = None,
        eps: float = 1e-6,
        unit_offset_norm: bool = False,
    ) -> Any:
        cfg = self.config
        eff_input_sp = cfg.input_sp if input_sp is None else input_sp
        eff_output_sp = cfg.output_sp if output_sp is None else output_sp
        world = cfg.tp_size * cfg.ep_size
        eff_t_global = (
            int(t_global)
            if t_global is not None
            else resolve_t_global(x.shape[0], world, eff_input_sp)
        )

        gm_mod = _import_aiter_grand_moe()
        if eff_t_global == 0:
            empty_out = (
                out[:0]
                if out is not None
                else torch.empty((0, cfg.model_dim), dtype=torch.bfloat16, device=x.device)
            )
            result_cls = (
                getattr(gm_mod, "GrandMoeResult", None) if gm_mod is not None else None
            )
            if result_cls is not None:
                return result_cls(
                    out=empty_out,
                    residual_out=residual_out[:0] if residual_out is not None else None,
                    out_scale=out_scale[:0] if out_scale is not None else None,
                    row_start=0,
                    valid_rows=0,
                    padded_rows=0,
                )
            return SimpleNamespace(
                out=empty_out,
                residual_out=residual_out[:0] if residual_out is not None else None,
                out_scale=out_scale[:0] if out_scale is not None else None,
                row_start=0,
                valid_rows=0,
                padded_rows=0,
            )

        if gm_mod is None:
            raise ImportError(
                "aiter.ops.flydsl.grand_moe is required when SGLANG_AITER_GRAND_MOE=1"
            )

        active_ctx = ctx if ctx is not None else (self._ctx or self.prepare())
        eff_gate_mode = cfg.gate_mode if gate_mode is None else gate_mode
        eff_epi_mode = cfg.epilogue_mode if epilogue_mode is None else epilogue_mode

        kwargs: dict[str, Any] = {
            "ctx": active_ctx,
            "group": self.group,
            "tp_size": cfg.tp_size,
            "ep_size": cfg.ep_size,
            "input_sp": eff_input_sp,
            "output_sp": eff_output_sp,
            "a_dtype": cfg.a_dtype if a_dtype is None else a_dtype,
            "h_dtype": cfg.h_dtype if h_dtype is None else h_dtype,
            "act": cfg.act if act is None else act,
            "situ_beta1": cfg.situ_beta1 if situ_beta1 is None else situ_beta1,
            "situ_beta2": cfg.situ_beta2 if situ_beta2 is None else situ_beta2,
            "clamp_limit": cfg.clamp_limit if clamp_limit is None else clamp_limit,
            "epi_mode": eff_epi_mode,
            "residual": residual,
            "norm_weight": norm_weight,
            "eps": eps,
            "unit_offset_norm": unit_offset_norm,
            "tp2_relays": cfg.tp2_relays,
            "relay_devices": cfg.relay_devices,
            "t_global": eff_t_global,
            "out": out,
            "residual_out": residual_out,
            "out_scale": out_scale,
        }
        if _supports_kwarg(gm_mod.grand_moe, "gate_mode"):
            kwargs["gate_mode"] = eff_gate_mode
        if halo_rows > 0 and _supports_kwarg(gm_mod.grand_moe, "halo_rows"):
            kwargs["halo_rows"] = int(halo_rows)

        return gm_mod.grand_moe(
            x,
            topk_ids,
            topk_weights,
            w1,
            w2,
            w1_scale,
            w2_scale,
            **kwargs,
        )
