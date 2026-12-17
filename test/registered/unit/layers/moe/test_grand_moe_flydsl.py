"""CPU unit tests for Grand MoE FlyDSL wrapper, context registry, and DP gating."""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from types import ModuleType
from unittest.mock import patch

import pytest
import torch


def _load_grand_moe_flydsl():
    try:
        import sglang.srt.layers.moe.grand_moe_flydsl as mod

        return mod
    except ModuleNotFoundError:
        pass

    # Minimal stub loader for CPU-only environments without full sglang runtime deps.
    root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../../../../python")
    )
    environ_path = os.path.join(root, "sglang/srt/environ.py")
    gm_path = os.path.join(root, "sglang/srt/layers/moe/grand_moe_flydsl.py")

    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.moe",
        "sglang.srt.layers.attention",
        "sglang.srt.layers.attention.dsa",
        "sglang.srt.layers.attention.dsa.utils",
        "sglang.srt.layers.dp_attention",
        "sglang.srt.runtime_context",
        "sglang.srt.utils",
        "sglang.test",
        "sglang.test.ci",
        "sglang.test.ci.ci_register",
    ):
        sys.modules.setdefault(name, ModuleType(name))

    sys.modules["sglang.srt.layers.attention.dsa.utils"].is_dsa_enable_prefill_cp = (
        lambda: False
    )
    sys.modules["sglang.srt.layers.dp_attention"].get_dp_global_num_tokens = (
        lambda: None
    )
    sys.modules["sglang.srt.runtime_context"].get_parallel = lambda: None
    sys.modules["sglang.srt.utils"].is_gfx95_supported = lambda: False
    sys.modules["sglang.srt.utils"].is_hip = lambda: False
    sys.modules["sglang.test.ci.ci_register"].register_cpu_ci = lambda **kw: None

    # Load real sglang.srt.environ so EnvBool/EnvInt work identically.
    utils_common = ModuleType("sglang.srt.utils.common")
    utils_common.get_bool_env_var = lambda name, default="false": (
        os.environ.get(name, default).lower() in ("true", "1")
    )
    sys.modules.setdefault("sglang.srt.utils.common", utils_common)
    spec_env = importlib.util.spec_from_file_location("sglang.srt.environ", environ_path)
    env_mod = importlib.util.module_from_spec(spec_env)
    sys.modules["sglang.srt.environ"] = env_mod
    spec_env.loader.exec_module(env_mod)

    spec_gm = importlib.util.spec_from_file_location(
        "sglang.srt.layers.moe.grand_moe_flydsl", gm_path
    )
    gm_mod = importlib.util.module_from_spec(spec_gm)
    sys.modules["sglang.srt.layers.moe.grand_moe_flydsl"] = gm_mod
    spec_gm.loader.exec_module(gm_mod)
    return gm_mod


gm = _load_grand_moe_flydsl()
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@dataclass
class _FakeResult:
    out: torch.Tensor
    residual_out: torch.Tensor | None = None
    out_scale: torch.Tensor | None = None
    row_start: int = 0
    valid_rows: int = 0
    padded_rows: int = 0


def _install_fake_aiter_grand_moe(monkeypatch):
    state = {"ctx_builds": [], "calls": [], "closed": []}

    class FakeGrandMoeContext:
        def __init__(self, group, **kwargs):
            self.group = group
            self.max_tokens = kwargs["max_tokens"]
            self.kwargs = kwargs
            self._closed = False
            state["ctx_builds"].append(kwargs)

        def close(self):
            if not self._closed:
                self._closed = True
                state["closed"].append(self)

    def fake_grand_moe(
        x,
        topk_ids,
        topk_weights,
        w1,
        w2,
        w1_scale,
        w2_scale,
        **kwargs,
    ):
        state["calls"].append({"x_rows": x.shape[0], **kwargs})
        out = torch.zeros(
            (kwargs["t_global"] if not kwargs.get("output_sp") else x.shape[0], w2.shape[1]),
            dtype=torch.bfloat16,
        )
        return _FakeResult(out=out, valid_rows=x.shape[0], padded_rows=out.shape[0])

    aiter_mod = ModuleType("aiter")
    ops_mod = ModuleType("aiter.ops")
    flydsl_mod = ModuleType("aiter.ops.flydsl")
    gm_mod = ModuleType("aiter.ops.flydsl.grand_moe")
    gm_mod.GrandMoeContext = FakeGrandMoeContext
    gm_mod.GrandMoeResult = _FakeResult
    gm_mod.grand_moe = fake_grand_moe

    aiter_mod.ops = ops_mod
    ops_mod.flydsl = flydsl_mod
    flydsl_mod.grand_moe = gm_mod

    monkeypatch.setitem(sys.modules, "aiter", aiter_mod)
    monkeypatch.setitem(sys.modules, "aiter.ops", ops_mod)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl", flydsl_mod)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.grand_moe", gm_mod)
    return state


@pytest.fixture(autouse=True)
def _clean_ctx_cache():
    gm.close_all_grand_moe_contexts()
    yield
    gm.close_all_grand_moe_contexts()


def test_should_use_grand_moe_eligibility(monkeypatch):
    monkeypatch.setenv("SGLANG_AITER_GRAND_MOE", "0")
    assert not gm.should_use_grand_moe(
        2048, model_dim=3584, inter_dim=384, check_available=False
    )

    monkeypatch.setenv("SGLANG_AITER_GRAND_MOE", "1")
    monkeypatch.delenv("SGLANG_AITER_GRAND_MOE_MIN_TOKENS", raising=False)

    # Default threshold 512, supported model_dims, dtypes, gate_modes, acts
    assert not gm.should_use_grand_moe(
        511, model_dim=3584, inter_dim=384, check_available=False
    )
    assert gm.should_use_grand_moe(
        512, model_dim=3584, inter_dim=384, check_available=False
    )
    assert gm.should_use_grand_moe(
        1024, model_dim=3584, inter_dim=384, check_available=False
    )
    assert gm.should_use_grand_moe(
        2048,
        model_dim=4608,
        inter_dim=2304,
        a_dtype="fp4",
        h_dtype="fp4",
        gate_mode="separated",
        act="situ_glu",
        check_available=False,
    )
    assert gm.should_use_grand_moe(
        2048,
        model_dim=5120,
        inter_dim=2304,
        a_dtype="fp8",
        h_dtype="fp8",
        gate_mode="interleave",
        act="silu_clamped",
        check_available=False,
    )

    # Unsupported model_dim / gate_mode / act / inter_dim alignment
    assert not gm.should_use_grand_moe(
        4096, model_dim=3000, inter_dim=384, check_available=False
    )
    assert not gm.should_use_grand_moe(
        4096, model_dim=3584, inter_dim=100, check_available=False
    )
    assert not gm.should_use_grand_moe(
        4096,
        model_dim=3584,
        inter_dim=384,
        gate_mode="unknown",
        check_available=False,
    )
    assert not gm.should_use_grand_moe(
        4096,
        model_dim=3584,
        inter_dim=384,
        act="gelu",
        check_available=False,
    )

    # Graceful fallback when aiter.ops.flydsl.grand_moe is not installed
    with patch.object(gm, "_import_aiter_grand_moe", return_value=None):
        assert not gm.is_grand_moe_available()
        assert not gm.should_use_grand_moe(
            2048, model_dim=3584, inter_dim=384, check_available=True
        )


def test_shared_context_deduplication_across_48_mixed_layers(monkeypatch):
    state = _install_fake_aiter_grand_moe(monkeypatch)
    fake_group = object()

    runners = []
    # 48 Inkling-2-style layers: L0-39 A4W4 (separated), L40-47 A8W8 (interleave)
    for layer_idx in range(48):
        is_a8w8 = layer_idx >= 40
        cfg = gm.GrandMoeConfig(
            tp_size=1,
            ep_size=8,
            model_dim=4608,
            inter_dim_total=2304,
            num_experts_total=384,
            topk=8,
            a_dtype="fp8" if is_a8w8 else "fp4",
            h_dtype="fp8" if is_a8w8 else "fp4",
            act="situ_glu",
            situ_beta1=4.0,
            situ_beta2=25.0,
            gate_mode="interleave" if is_a8w8 else "separated",
            epilogue_mode="raw_bf16",
            max_tokens=4096,
        )
        runner = gm.GrandMoeFlydslRunner(cfg, group=fake_group, device=torch.device("cpu"))
        runner.prepare()
        runners.append(runner)

    # Exactly ONE GrandMoeContext created across all 48 mixed-precision layers
    assert len(state["ctx_builds"]) == 1

    x = torch.empty((16, 4608), dtype=torch.bfloat16)
    ids = torch.zeros((16, 8), dtype=torch.int32)
    weights = torch.ones((16, 8), dtype=torch.float32)
    w1 = torch.empty((48, 4608, 2304), dtype=torch.uint8)
    w1s = torch.empty((48, 4608, 72), dtype=torch.uint8)
    w2 = torch.empty((48, 4608, 1152), dtype=torch.uint8)
    w2s = torch.empty((48, 4608, 72), dtype=torch.uint8)

    for layer_idx, runner in enumerate(runners):
        res = runner.forward(x, ids, weights, w1, w1s, w2, w2s, t_global=1024)
        assert res.out.shape == (1024, 4608)
        call = state["calls"][layer_idx]
        if layer_idx < 40:
            assert call["a_dtype"] == "fp4"
            assert call["h_dtype"] == "fp4"
            assert call["gate_mode"] == "separated"
        else:
            assert call["a_dtype"] == "fp8"
            assert call["h_dtype"] == "fp8"
            assert call["gate_mode"] == "interleave"
        assert call["situ_beta1"] == 4.0
        assert call["situ_beta2"] == 25.0
        assert call["epi_mode"] == "raw_bf16"

    assert len(state["ctx_builds"]) == 1
    gm.close_all_grand_moe_contexts()
    assert len(state["closed"]) == 1


def test_empty_batch_short_circuit_and_dp_t_global(monkeypatch):
    state = _install_fake_aiter_grand_moe(monkeypatch)
    monkeypatch.setattr(gm, "is_dsa_enable_prefill_cp", lambda: False)

    cfg = gm.GrandMoeConfig(
        tp_size=1,
        ep_size=4,
        model_dim=5120,
        inter_dim_total=2304,
        num_experts_total=384,
        topk=6,
        a_dtype="fp8",
        h_dtype="fp4",
        act="silu_clamped",
        clamp_limit=10.0,
        gate_mode="separated",
        epilogue_mode="raw_bf16",
    )
    runner = gm.GrandMoeFlydslRunner(cfg, device=torch.device("cpu"))

    x_empty = torch.empty((0, 5120), dtype=torch.bfloat16)
    ids_empty = torch.empty((0, 6), dtype=torch.int32)
    w_empty = torch.empty((0, 6), dtype=torch.float32)
    w1 = torch.empty((96, 4608, 2560), dtype=torch.uint8)
    w1s = torch.empty((96, 4608, 80), dtype=torch.uint8)
    w2 = torch.empty((96, 5120, 1152), dtype=torch.uint8)
    w2s = torch.empty((96, 5120, 36), dtype=torch.uint8)

    # All DP ranks empty -> t_global == 0 -> short-circuit without kernel launch
    monkeypatch.setattr(gm, "get_dp_global_num_tokens", lambda: [0, 0, 0, 0])
    res_zero = runner.forward(x_empty, ids_empty, w_empty, w1, w1s, w2, w2s)
    assert res_zero.out.shape == (0, 5120)
    assert res_zero.out.dtype == torch.bfloat16
    assert len(state["calls"]) == 0

    # Partial-empty DP rank: local x is 0 rows, peers have 1536 rows -> t_global=1536
    monkeypatch.setattr(gm, "get_dp_global_num_tokens", lambda: [0, 1024, 0, 512])
    res_dp = runner.forward(x_empty, ids_empty, w_empty, w1, w1s, w2, w2s)
    assert len(state["calls"]) == 1
    assert state["calls"][0]["t_global"] == 1536
    assert state["calls"][0]["act"] == "silu_clamped"
    assert state["calls"][0]["clamp_limit"] == 10.0
    assert res_dp.out.shape == (1536, 5120)
