"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the ROCm kernels and dispatch Inkling2 runs on MI35x
register_amd_ci(est_time=50, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="Requires a ROCm GPU",
)

H, HKV, D, EXT = 6, 1, 128, 1024


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def _rel(a, b):
    return (
        (a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)
    ).item()


def _attention_reference(q, k, v, bias, q_pos, window=None, causal=True):
    """q (Lq, H, D) at positions q_pos over keys 0..len(k)-1; bias (Lq, H, EXT) by
    query-key distance, added for distances 0..EXT-1."""
    kk = k.double().repeat_interleave(H // HKV, 1)
    vv = v.double().repeat_interleave(H // HKV, 1)
    s = torch.einsum("qhd,khd->hqk", q.double(), kk) * D**-0.5
    dist = q_pos[:, None] - torch.arange(k.shape[0], device=q.device)[None, :]
    rel = torch.where(
        (dist >= 0) & (dist < EXT),
        bias.double()
        .permute(1, 0, 2)
        .gather(2, dist.clamp(0, EXT - 1)[None].expand(H, -1, -1)),
        0.0,
    )
    keep = dist >= 0 if causal else torch.ones_like(dist, dtype=torch.bool)
    if window is not None:
        keep &= dist <= window
    s = torch.where(keep[None], s + rel, float("-inf"))
    return torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), vv), torch.logsumexp(
        s, -1
    ).T


def _paged_problem(prefix, ext, window, page=128, seed=0):
    torch.manual_seed(seed)
    seq = [p + e for p, e in zip(prefix, ext)]
    pages = [-(-s // page) for s in seq]
    perm = torch.randperm(sum(pages), device="cuda")
    k_cache = torch.randn(
        sum(pages) * page, HKV, D, device="cuda", dtype=torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)
    slots, base = [], 0
    for b, n in enumerate(pages):
        pg = perm[base : base + n]
        base += n
        slots.append(
            (pg[:, None] * page + torch.arange(page, device="cuda")).flatten()[: seq[b]]
        )
    q = torch.randn(sum(ext), H, D, device="cuda", dtype=torch.bfloat16) * 2
    bias = torch.randn(sum(ext), H, EXT, device="cuda", dtype=torch.bfloat16)
    qo_indptr = torch.tensor(
        [0, *torch.tensor(ext).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    k_ext = torch.cat([k_cache[slots[b][p:]] for b, p in enumerate(prefix)])
    v_ext = torch.cat([v_cache[slots[b][p:]] for b, p in enumerate(prefix)])
    kv_lens = [p if window is None else min(p, window) for p in prefix]
    kv_indptr = torch.tensor(
        [0, *torch.tensor(kv_lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    kv_indices = torch.cat(
        [slots[b][p - n : p] for b, (p, n) in enumerate(zip(prefix, kv_lens))]
    ).long()
    return (
        q,
        k_ext,
        v_ext,
        k_cache,
        v_cache,
        bias,
        qo_indptr,
        kv_indptr,
        kv_indices,
        slots,
        seq,
    )


@pytest.mark.parametrize("window", [None, 1023])
@pytest.mark.parametrize("kernel", ["rel_extend", "rel_verify", "rel_verify_int64"])
def test_relative_bias_attention(kernel, window):
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    if kernel == "rel_extend":
        prefix, ext, fn = (
            (0, 300, 2000, 5000),
            (7, 129, 600, 1100),
            attention_hip.rel_extend_attention,
        )
    else:
        prefix, ext, fn = (
            (0, 37, 300, 1100, 70000),
            (1, 5, 8, 8, 2),
            attention_hip.rel_verify_attention,
        )
    q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, window
    )
    if kernel == "rel_verify_int64":
        qo, kvp = qo.long(), kvp.long()
    o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    args = (q, k_ext, v_ext, kc, vc, bias, o, lse, qo, kvp, kvi, max(ext), D**-0.5)
    fn(*args, window=-1 if window is None else window, page_size=128)
    first = o.clone()
    for b in range(len(prefix)):
        rows = slice(qo[b].item(), qo[b + 1].item())
        q_pos = torch.arange(prefix[b], seq[b], device="cuda")
        ro, rl = _attention_reference(
            q[rows], kc[slots[b]], vc[slots[b]], bias[rows], q_pos, window
        )
        assert _rel(o[rows], ro) < 2e-3
        assert (lse[rows].double() - rl).abs().max().item() < 1e-4
    for _ in range(10):
        o.fill_(1e3)
        fn(*args, window=-1 if window is None else window, page_size=128)
        assert torch.equal(o, first)


@pytest.mark.parametrize("window", [None, 1023])
@pytest.mark.parametrize(
    "prefix, ext, pad", [((0, 300, 2000), (7, 129, 600), 37), ((300,), (100,), 12)]
)
def test_rel_extend_padded_request_slots(prefix, ext, pad, window):
    """Full-graph prefill replays rel_extend_attention on a bucket: padded token rows,
    empty request slots and the bucket's token count as max_extend_len leave the real
    rows bitwise unchanged while the block height stays (a single request and its
    bucket never straddle the 128-token switch)."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    slots = 16
    q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi, _, _ = _paged_problem(
        prefix, ext, window
    )
    w = -1 if window is None else window
    rows = q.shape[0]
    o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    attention_hip.rel_extend_attention(
        q, k_ext, v_ext, kc, vc, bias, o, lse, qo, kvp, kvi, max(ext), D**-0.5,
        window=w, page_size=128,
    )  # fmt: skip
    padded = lambda t: torch.cat([t, torch.randn_like(t[:pad])])  # noqa: E731
    empty = lambda t: torch.cat([t, t[-1:].expand(slots - len(ext))])  # noqa: E731
    qp, kp, vp, bp = padded(q), padded(k_ext), padded(v_ext), padded(bias)
    op = torch.full(qp.shape, 1e3, device="cuda", dtype=torch.float32)
    lsep = torch.full(qp.shape[:2], 1e3, device="cuda", dtype=torch.float32)
    attention_hip.rel_extend_attention(
        qp, kp, vp, kc, vc, bp, op, lsep, empty(qo), empty(kvp), kvi, qp.shape[0],
        D**-0.5, window=w, page_size=128,
    )  # fmt: skip
    assert torch.equal(op[:rows], o)
    assert torch.equal(lsep[:rows], lse)


def test_decode_gate_sink_epilogue():
    """Decode with gate_sink applies the gate and sink in its reduction bitwise as
    gate_sink() does after the LSE-returning launch."""
    from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod

    torch.manual_seed(3)
    seq_lens, splits = (5, 700, 3000), 8
    batch, total = len(seq_lens), sum(seq_lens)
    k_buf = torch.randn(total, HKV, D, device="cuda", dtype=torch.bfloat16)
    v_buf = torch.randn_like(k_buf)
    kvp = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    kvi = torch.randperm(total, device="cuda").long()
    q = torch.randn(batch, H, D, device="cuda", dtype=torch.bfloat16) * 2
    bias = torch.randn(batch, H, EXT, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(batch, 3 * H * D, device="cuda", dtype=torch.bfloat16)[
        :, H * D : 2 * H * D
    ]
    sinks = torch.randn(batch, 2 * H, device="cuda", dtype=torch.bfloat16)[:, :H]
    nsplit = torch.tensor([1, 4, splits], device="cuda", dtype=torch.int32)
    logits, lse_buf = (
        torch.empty(batch, H, splits, D, device="cuda"),
        torch.empty(batch, H, splits, device="cuda"),
    )
    o32, lse = (
        torch.empty(batch, H, D, device="cuda"),
        torch.empty(batch, H, device="cuda"),
    )
    common = dict(score_mod=relative_bias_score_mod, aux_tensors=[bias])
    decode_attention_fwd(
        q,
        k_buf,
        v_buf,
        o32,
        kvp,
        kvi,
        logits,
        lse_buf,
        nsplit,
        splits,
        D**-0.5,
        1.0,
        1.0,
        lse_out=lse,
        **common,
    )
    ref = gate_sink(o32.view(batch, -1), gate, lse, sinks, output_dtype=torch.bfloat16)
    o16 = torch.empty(batch, H, D, device="cuda", dtype=torch.bfloat16)
    decode_attention_fwd(
        q,
        k_buf,
        v_buf,
        o16,
        kvp,
        kvi,
        logits,
        lse_buf,
        nsplit,
        splits,
        D**-0.5,
        1.0,
        1.0,
        gate_sink=(gate, sinks),
        **common,
    )
    assert torch.equal(o16.view(batch, -1), ref)


@pytest.mark.parametrize("bound,min_tokens", [(4, 64), (128, 32)])
def test_length_based_decode_splits_through_buffer_views(bound, min_tokens):
    """Decode with per-request length-based KV splits (the triton backend's
    SGLANG_TRITON_DECODE_SPLIT_MIN_TOKENS policy), launched over [:, :, :bound] views
    of a 128-split buffer as the backend does: bitwise equal to the same launch on
    contiguous bound-split buffers, and float64 attention to BF16 accuracy."""
    from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
    from sglang.kernels.ops.attention.metadata_hip import (
        get_num_kv_splits_by_length_triton,
    )

    torch.manual_seed(bound)
    seq_lens = (1, 63, 64, 65, 700, 3000, 9000)
    batch, total = len(seq_lens), sum(seq_lens)
    k_buf = torch.randn(total, HKV, D, device="cuda", dtype=torch.bfloat16)
    v_buf = torch.randn_like(k_buf)
    lens = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    kvp = torch.cat([lens.new_zeros(1), lens.cumsum(0)]).int()
    kvi = torch.randperm(total, device="cuda").long()
    q = torch.randn(batch, H, D, device="cuda", dtype=torch.bfloat16)
    nsplit = torch.empty(batch, device="cuda", dtype=torch.int32)
    get_num_kv_splits_by_length_triton[(1,)](
        nsplit, lens, batch, 1, bound, MIN_TOKENS=min_tokens, MAX_NUM_SEQ=256
    )
    want = [max(1, min(-(-n // min_tokens), bound)) for n in seq_lens]
    assert nsplit.tolist() == want
    logits = torch.empty(batch, H, 128, D, device="cuda")
    lse_buf = torch.empty(batch, H, 128, device="cuda")
    o = torch.empty(batch, H, D, device="cuda")
    decode_attention_fwd(
        q, k_buf, v_buf, o, kvp, kvi, logits[:, :, :bound], lse_buf[:, :, :bound],
        nsplit, bound, D**-0.5, 1.0, 1.0,
    )  # fmt: skip
    contiguous = torch.empty_like(o)
    decode_attention_fwd(
        q, k_buf, v_buf, contiguous, kvp, kvi,
        torch.empty(batch, H, bound, D, device="cuda"),
        torch.empty(batch, H, bound, device="cuda"),
        nsplit, bound, D**-0.5, 1.0, 1.0,
    )  # fmt: skip
    assert torch.equal(o, contiguous)
    for b, n in enumerate(seq_lens):
        idx = kvi[kvp[b] : kvp[b] + n]
        k, v = k_buf[idx, 0].double(), v_buf[idx, 0].double()
        p = torch.softmax(q[b].double() @ k.T * D**-0.5, -1)
        assert _rel(o[b], p @ v) < 5e-3, (b, n)


@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("local", [False, True])
def test_prologue_stores_kv_pool(m, local):
    """The ROCm decode prologue with kv_pool writes each row's K and V into the KV
    cache pool at its loc: bitwise what the attention backend's save stores (the
    same rows, padding rows included), with its other outputs unchanged."""
    from sglang.kernels.ops.attention.inkling2_attn_prologue import attention_prologue

    torch.manual_seed(m + local)
    H, KVH, D, DR, W = 6, 1, 128, 16, 4
    sizes = [H * D, KVH * D, KVH * D, H * DR]
    proj = (torch.randn(m, sum(sizes) + 8, device="cuda") * 3).bfloat16()
    q, k, v, r = proj[:, : sum(sizes)].split(sizes, dim=1)
    slots = 3 * m + 5
    idx = (torch.randperm(slots - 1, device="cuda") + 1)[:m]
    meta = {
        "safe_idx": idx,
        "cache_mask": torch.ones(m, 1, 1, device="cuda", dtype=torch.bool),
        "cu": torch.arange(0, m + 1, device="cuda"),
        "si": torch.arange(m, device="cuda", dtype=torch.int32),
    }
    if local:
        kw, vw = (
            torch.randn(KVH * D, W, device="cuda"),
            torch.randn(KVH * D, W, device="cuda"),
        )
        dyn = {}
    else:
        kw, vw = (
            torch.randn(W, KVH * D, device="cuda"),
            torch.randn(W, KVH * D, device="cuda"),
        )
        dyn = dict(
            k_dynamic=torch.randn(m, KVH * W, device="cuda").bfloat16(),
            v_dynamic=torch.randn(m, KVH * W, device="cuda").bfloat16(),
        )
    q_scale = torch.rand(H, D, device="cuda") * 2
    r_scale = torch.rand(H, DR, device="cuda") * 2
    rel_proj = (torch.randn(DR, 1024, device="cuda") * 3).bfloat16()
    seq_lens = torch.full((m,), 5000, device="cuda", dtype=torch.int32)
    pool_slots = 4 * m + 16
    loc = (torch.randperm(pool_slots - 1, device="cuda") + 1)[:m].long()
    if m > 1:
        loc[-1] = 0  # a CUDA-graph padding row writes the reserved slot like the save

    def run(fused):
        kc = torch.ones(slots, W - 1, KVH * D, device="cuda").bfloat16()
        vc = kc.clone() * 2
        k_pool = torch.zeros(pool_slots, KVH, D, device="cuda", dtype=torch.bfloat16)
        v_pool = torch.zeros_like(k_pool)
        out = attention_prologue(
            q, k, v, r, H, KVH, DR, H // KVH, kw, vw, kc, vc, meta, q_scale, r_scale,
            rel_proj, seq_lens, local, 22.627416997969522, 8.0, 1e-6, 1e-6,
            kv_pool=(k_pool, v_pool, loc) if fused else None, **dyn,
        )  # fmt: skip
        if not fused:
            k_pool[loc], v_pool[loc] = out[1], out[2]
        return (*out, kc, vc, k_pool, v_pool)

    for a, b in zip(run(True), run(False)):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("inkling", [True, False])
@pytest.mark.parametrize(
    "batch,seq,splits,bound",
    [
        (1, 2560, 80, 128),
        (3, 100, 2, 64),
        (2, 9000, 64, 64),
    ],
)
def test_decode_stage2_tree_merge_matches_loop(
    monkeypatch, inkling, batch, seq, splits, bound
):
    """ROCm's stage 2 tree merge of the splits matches the online-softmax loop to
    within one BF16 ulp (it reassociates the FP32 merge), and almost all outputs are
    bitwise equal: Inkling2's relative bias with the gate / sink epilogue, and plain
    GQA with sinks and the LSE output, including splits past the sequence end."""
    from sglang.kernels.ops.attention import decode_attention as da
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod

    torch.manual_seed(batch * 1000 + seq)
    H, HKV, D = (6, 1, 128) if inkling else (32, 8, 128)
    total = batch * seq
    k = torch.randn(total, HKV, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kvp = torch.arange(0, total + 1, seq, device="cuda", dtype=torch.int32)
    kvi = torch.randperm(total, device="cuda").long()
    q = torch.randn(batch, H, D, device="cuda", dtype=torch.bfloat16)
    extra = (
        dict(
            score_mod=relative_bias_score_mod,
            aux_tensors=[torch.randn(batch, H, 1024, device="cuda").bfloat16()],
            gate_sink=(
                torch.randn(batch, H * D, device="cuda").bfloat16(),
                torch.randn(batch, H, device="cuda").bfloat16(),
            ),
        )
        if inkling
        else dict(
            sinks=torch.randn(H, device="cuda"),
            lse_out=torch.empty(batch, H, device="cuda"),
        )
    )
    nsplit = torch.full((batch,), splits, device="cuda", dtype=torch.int32)

    def run():
        o = torch.empty(batch, H, D, device="cuda", dtype=torch.bfloat16)
        logits = torch.empty(batch, H, bound, D, device="cuda")
        lse = torch.empty(batch, H, bound, device="cuda")
        da.decode_attention_fwd(
            q, k, v, o, kvp, kvi, logits, lse, nsplit, bound, D**-0.5, 1.0, 1.0,
            **extra,
        )  # fmt: skip
        return o

    tree = run()
    monkeypatch.setattr(da, "STAGE2_TREE_MAX_ELEMENTS", 0)
    loop = run()
    torch.testing.assert_close(tree.float(), loop.float(), rtol=2**-7, atol=1e-6)
    assert (tree != loop).sum().item() <= max(1, tree.numel() // 500)


def test_rel_verify_attention_bidirectional_without_bias():
    """The DSpark draft's short blocks on ROCm: rel_verify_attention with a
    zero-extent bias and causal=False is plain attention over the cached prefix plus
    all of the block's own keys, against a float64 reference."""
    from sglang.kernels.ops.attention.inkling2_attn_hip import rel_verify_attention

    torch.manual_seed(0)
    ext = 8
    prefixes = (0, 63, 700, 3000)
    batch = len(prefixes)
    pool = sum(prefixes) + 7
    k_buf = torch.randn(pool, HKV, D, device="cuda").bfloat16()
    v_buf = torch.randn_like(k_buf)
    kv_indices = torch.randperm(pool, device="cuda")[: sum(prefixes)].long()
    kv_indptr = torch.tensor(
        [0, *torch.tensor(prefixes).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    qo_indptr = torch.arange(0, batch * ext + 1, ext, device="cuda", dtype=torch.int32)
    q = torch.randn(batch * ext, H, D, device="cuda").bfloat16()
    k_ext = torch.randn(batch * ext, HKV, D, device="cuda").bfloat16()
    v_ext = torch.randn_like(k_ext)
    o = torch.empty_like(q)
    lse = torch.empty(batch * ext, H, device="cuda")
    rel_verify_attention(
        q, k_ext, v_ext, k_buf, v_buf, q.new_zeros((1, 1, 1))[:, :, :0], o, lse,
        qo_indptr, kv_indptr, kv_indices, ext, D**-0.5, causal=False,
    )  # fmt: skip
    for b, p in enumerate(prefixes):
        idx = kv_indices[kv_indptr[b] : kv_indptr[b] + p]
        keys = torch.cat([k_buf[idx, 0], k_ext[b * ext : (b + 1) * ext, 0]]).double()
        vals = torch.cat([v_buf[idx, 0], v_ext[b * ext : (b + 1) * ext, 0]]).double()
        logits = q[b * ext : (b + 1) * ext].double() @ keys.T * D**-0.5
        ref = torch.softmax(logits, -1) @ vals
        assert _rel(o[b * ext : (b + 1) * ext], ref) < 5e-3, (b, p)


@pytest.mark.parametrize("batch,ext", [(3, 8), (2, 5)])
def test_rel_verify_gate_sink_in_combine(batch, ext):
    """rel_verify_attention(gate_sink=...) writes, from its own reduction, bitwise
    what gate_sink(o, gate, lse, sinks) gives after it (the ROCm MTP verify path),
    with o and lse unchanged."""
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink
    from sglang.kernels.ops.attention.inkling2_attn_hip import rel_verify_attention

    torch.manual_seed(batch * 10 + ext)
    prefixes = [700 + 1000 * i for i in range(batch)]
    pool = sum(prefixes) + 7
    k_buf = torch.randn(pool, HKV, D, device="cuda").bfloat16()
    v_buf = torch.randn_like(k_buf)
    kv_indices = torch.randperm(pool, device="cuda")[: sum(prefixes)].long()
    kv_indptr = torch.tensor(
        [0, *torch.tensor(prefixes).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    qo_indptr = torch.arange(0, batch * ext + 1, ext, device="cuda", dtype=torch.int32)
    tokens = batch * ext
    q = torch.randn(tokens, H, D, device="cuda").bfloat16()
    k_ext = torch.randn(tokens, HKV, D, device="cuda").bfloat16()
    v_ext = torch.randn_like(k_ext)
    bias = torch.randn(tokens, H, 1024, device="cuda").bfloat16()
    proj = torch.randn(tokens, H * D + H + 4, device="cuda").bfloat16()
    gate, sinks = proj[:, : H * D], proj[:, H * D : H * D + H]

    def run(fused):
        o = torch.empty_like(q)
        lse = torch.empty(tokens, H, device="cuda")
        y = torch.empty(tokens, H * D, device="cuda", dtype=q.dtype)
        rel_verify_attention(
            q, k_ext, v_ext, k_buf, v_buf, bias, o, lse, qo_indptr, kv_indptr,
            kv_indices, ext, D**-0.5, gate_sink=(gate, sinks, y) if fused else None,
        )  # fmt: skip
        if not fused:
            y = gate_sink(o.view(tokens, -1), gate, lse, sinks, output_dtype=q.dtype)
        return o, lse, y

    for a, b in zip(run(True), run(False)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("bs", [1, 64])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("window", [None, 4096])
def test_verify_indptrs_matches_torch(bs, dtype, window):
    """verify_indptrs (target-verify metadata in one launch) writes the integers the
    triton backend's separate torch ops computed, into the same buffers."""
    from sglang.kernels.ops.attention.metadata_hip import verify_indptrs

    torch.manual_seed(bs)
    tokens = 8
    seq_lens = torch.randint(1, 3 * 4096, (bs,), device="cuda", dtype=dtype)
    bufs = [
        torch.zeros(bs + 9, device="cuda", dtype=d)
        for d in (torch.int64, torch.int32, torch.int64, torch.int32, torch.int32)
    ]
    qo, kv, mask, win, offsets = (b.clone() for b in bufs)
    ref_qo, ref_kv, ref_mask, ref_win, ref_offsets = bufs
    lens, start = verify_indptrs(
        seq_lens, tokens, qo[: bs + 1], kv[: bs + 1], mask[: bs + 1], window, win,
        offsets,
    )  # fmt: skip
    ref_qo[: bs + 1] = torch.arange(
        0, (1 + bs) * tokens, step=tokens, dtype=torch.int32, device="cuda"
    )
    ref_kv[1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
    ref_mask[1 : bs + 1] = torch.cumsum(tokens * (seq_lens + tokens), dim=0)
    for out, ref in ((qo, ref_qo), (kv, ref_kv), (mask, ref_mask)):
        assert torch.equal(out, ref)
    if window is None:
        assert lens is None and start is None
        return
    ref_lens = torch.minimum(seq_lens, torch.tensor(window))
    ref_win[1 : bs + 1] = torch.cumsum(ref_lens, dim=0)
    ref_start = seq_lens - ref_lens
    ref_offsets[:bs] = ref_start
    assert lens.dtype == ref_lens.dtype and torch.equal(lens, ref_lens)
    assert start.dtype == ref_start.dtype and torch.equal(start, ref_start)
    assert torch.equal(win, ref_win) and torch.equal(offsets, ref_offsets)


@pytest.mark.parametrize("window", [None, 1023])
def test_rel_extend_int32_indptr_is_bitwise(window):
    """The extend kernel gives bitwise the same output and LSE from an int32 qo_indptr
    (the Triton backend's dtype for Inkling2 on ROCm) as from an int64 one."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    prefix, ext = ((0, 300, 0), (2000, 600, 3000))
    q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, window
    )
    outs = []
    for indptr in (qo.long(), qo.int()):
        o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
        lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
        attention_hip.rel_extend_attention(
            q, k_ext, v_ext, kc, vc, bias, o, lse, indptr, kvp, kvi, max(ext), D**-0.5,
            window=-1 if window is None else window, page_size=128,
        )  # fmt: skip
        outs.append((o, lse))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def _is_gfx950():
    return (
        torch.cuda.is_available()
        and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
    )


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize(
    "prefix, ext",
    [
        ((0, 300, 2000, 5000), (7, 129, 600, 1100)),
        ((0, 0), (4096, 4096)),
        ((1029, 5003), (300, 17)),
    ],
)
def test_ua_local_extend_matches_reference(prefix, ext):
    """The UA-Gluon local fork, its prefix reached through
    the window rail: o and LSE no farther from float64 than the extend kernel, the gated
    output gate_sink's of its own o and LSE, run-to-run identical; the sheared producer
    bitwise equal to the einsum."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink
    from sglang.test.kernels.inkling2_ua_reference import rel_bias_sheared

    window = 1023
    q, k_ext, v_ext, kc, vc, _, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, window
    )
    tokens = q.shape[0]
    r = torch.randn(tokens, H, 16, device="cuda", dtype=torch.bfloat16)
    proj = (torch.randn(16, EXT, device="cuda") * 0.5).to(torch.bfloat16)
    bias = torch.einsum("thd,de->the", r, proj)
    positions = torch.cat(
        [torch.arange(p, p + e, device="cuda") for p, e in zip(prefix, ext)]
    )
    seq_lens = torch.tensor(seq, device="cuda", dtype=torch.int64)
    gate = torch.randn(tokens, 3 * H * D, device="cuda", dtype=torch.bfloat16)[
        :, H * D : 2 * H * D
    ]
    sinks = torch.randn(tokens, 2 * H, device="cuda", dtype=torch.bfloat16)[:, :H]

    sheared = rel_bias_sheared(r, proj, positions)
    col = (positions % 8 + ua.E_PAD - 8)[:, None] - torch.arange(EXT, device="cuda")[
        None, :
    ]
    assert torch.equal(sheared.gather(2, col[:, None, :].expand(tokens, H, EXT)), bias)

    def fork(o=None, lse=None):
        return ua.ua_local_extend(q=q, k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, qo_indptr=qo,
                                  kv_indptr=kvp, kv_indices=kvi, seq_lens=seq_lens,
                                  rel_bias=sheared, gate=gate, sinks=sinks, scale=D**-0.5,
                                  window=window, o=o, lse=lse)  # fmt: skip

    o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    y = fork(o, lse)
    assert torch.equal(fork(), y) and torch.equal(fork(), y)
    # the bias computed in the kernel (FOLD) is bitwise the producer's
    y_fold = ua.ua_local_extend(q=q, k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, qo_indptr=qo,
                                kv_indptr=kvp, kv_indices=kvi, seq_lens=seq_lens, r=r,
                                proj_t=proj.t().contiguous(), gate=gate, sinks=sinks, scale=D**-0.5,
                                window=window)  # fmt: skip
    assert torch.equal(y_fold, y)
    # written into the caller's buffer (a prefill graph's attention output): same bits
    y_buf = torch.empty_like(y)
    y_into = ua.ua_local_extend(q=q, k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, qo_indptr=qo,
                                kv_indptr=kvp, kv_indices=kvi, seq_lens=seq_lens, r=r,
                                proj_t=proj.t().contiguous(), gate=gate, sinks=sinks,
                                scale=D**-0.5, window=window, y=y_buf)  # fmt: skip
    assert y_into.data_ptr() == y_buf.data_ptr() and torch.equal(y_buf, y)
    o_cur = torch.empty_like(o)
    lse_cur = torch.empty_like(lse)
    attention_hip.rel_extend_attention(q, k_ext, v_ext, kc, vc, bias, o_cur, lse_cur, qo, kvp,
                                       kvi, max(ext), D**-0.5, window=window, page_size=128)  # fmt: skip
    errs = {"fork": [], "cur": []}
    for b, (p, e) in enumerate(zip(prefix, ext)):
        s0 = qo[b].item()
        want_o, want_lse = _attention_reference(
            q[s0 : s0 + e], kc[slots[b]], vc[slots[b]], bias[s0 : s0 + e],
            torch.arange(p, p + e, device="cuda"), window=window,
        )  # fmt: skip
        for name, (oo, ll) in (("fork", (o, lse)), ("cur", (o_cur, lse_cur))):
            errs[name].append((_rel(oo[s0 : s0 + e], want_o),
                               (ll[s0 : s0 + e].double() - want_lse).abs().max().item()))  # fmt: skip
    for (fo, fl), (co, cl) in zip(errs["fork"], errs["cur"]):
        assert fo <= 1.1 * co + 1e-5 and fl <= 1.1 * cl + 1e-6, errs
    want_y = gate_sink(
        o.view(tokens, -1), gate, lse, sinks, output_dtype=torch.bfloat16
    )
    assert _rel(y, want_y) < 4e-3


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize(
    "prefix, ext",
    [
        ((0, 300, 2000, 5000), (7, 129, 600, 1100)),
        ((0, 0), (2048, 2048)),
        ((3000,), (1500,)),
    ],
)
def test_ua_global_extend_matches_reference(prefix, ext):
    """The UA-Gluon fork on full-attention layers: the full
    paged pool through a block table, the bias only on near key tiles; o and LSE no farther
    from float64 than the extend kernel, the gated output gate_sink's, run-to-run identical."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink

    q, k_ext, v_ext, kc, vc, _, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, None
    )
    tokens = q.shape[0]
    r = torch.randn(tokens, H, 16, device="cuda", dtype=torch.bfloat16)
    proj = (torch.randn(16, EXT, device="cuda") * 0.5).to(torch.bfloat16)
    bias = torch.einsum("thd,de->the", r, proj)
    gate = torch.randn(tokens, 3 * H * D, device="cuda", dtype=torch.bfloat16)[
        :, H * D : 2 * H * D
    ]
    sinks = torch.randn(tokens, 2 * H, device="cuda", dtype=torch.bfloat16)[:, :H]
    pages = max(-(-s // 128) for s in seq)
    block_table = torch.zeros(len(seq), pages + 2, device="cuda", dtype=torch.int32)
    for b, sl in enumerate(slots):
        pg = sl[::128] // 128
        block_table[b, : pg.numel()] = pg.int()

    def fork(o=None, lse=None):
        return ua.ua_global_extend(q=q, k_pool=kc, v_pool=vc, block_table=block_table, qo_indptr=qo,
                                   seq_lens=torch.tensor(seq, device="cuda"), r=r, proj_t=proj.t().contiguous(),
                                   gate=gate, sinks=sinks, scale=D**-0.5, o=o, lse=lse)  # fmt: skip

    o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    y = fork(o, lse)
    assert torch.equal(fork(), y) and torch.equal(fork(), y)
    o_cur = torch.empty_like(o)
    lse_cur = torch.empty_like(lse)
    attention_hip.rel_extend_attention(q, k_ext, v_ext, kc, vc, bias, o_cur, lse_cur, qo, kvp, kvi,
                                       max(ext), D**-0.5, window=-1, page_size=128)  # fmt: skip
    for b, (p, e) in enumerate(zip(prefix, ext)):
        s0 = qo[b].item()
        want_o, want_lse = _attention_reference(
            q[s0 : s0 + e], kc[slots[b]], vc[slots[b]], bias[s0 : s0 + e],
            torch.arange(p, p + e, device="cuda"),
        )  # fmt: skip
        errs = [
            (
                _rel(oo[s0 : s0 + e], want_o),
                (ll[s0 : s0 + e].double() - want_lse).abs().max().item(),
            )
            for oo, ll in ((o, lse), (o_cur, lse_cur))
        ]
        (fo, fl), (co, cl) = errs
        assert fo <= 1.1 * co + 1e-5 and fl <= 1.1 * cl + 1e-6, errs
    want_y = gate_sink(
        o.view(tokens, -1), gate, lse, sinks, output_dtype=torch.bfloat16
    )
    assert _rel(y, want_y) < 4e-3


def _ua_problem(prefix, ext, window):
    """A UA prefill's inputs over _paged_problem: r, the transposed projection, gate, sinks and
    the global layers' block table."""
    q, k_ext, v_ext, kc, vc, _, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, window
    )
    tokens = q.shape[0]
    r = torch.randn(tokens, H, 16, device="cuda", dtype=torch.bfloat16)
    proj_t = (torch.randn(EXT, 16, device="cuda") * 0.5).to(torch.bfloat16)
    gate = torch.randn(tokens, H * D, device="cuda", dtype=torch.bfloat16)
    sinks = torch.randn(tokens, H, device="cuda", dtype=torch.bfloat16)
    pages = max(-(-s // 128) for s in seq)
    block_table = torch.zeros(len(seq), pages + 2, device="cuda", dtype=torch.int32)
    for b, sl in enumerate(slots):
        pg = sl[::128] // 128
        block_table[b, : pg.numel()] = pg.int()
    seq_lens = torch.tensor(seq, device="cuda", dtype=torch.int64)
    return (
        q,
        k_ext,
        v_ext,
        kc,
        vc,
        qo,
        kvp,
        kvi,
        seq_lens,
        r,
        proj_t,
        gate,
        sinks,
        block_table,
    )


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize(
    "prefix, ext, pad", [((0, 300, 2000), (7, 129, 600), 37), ((1500,), (300,), 12)]
)
def test_ua_padded_request_slots(prefix, ext, pad, local):
    """A full-graph prefill replays the UA fork on a bucket: padded token rows and empty request
    slots (no queries, no keys, seq_len 0) leave the real rows' gated output bitwise unchanged,
    and the padded rows come back zero even from a buffer holding NaN (stale graph-pool memory)."""
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua

    slots = 16
    window = 1023 if local else None
    (q, k_ext, v_ext, kc, vc, qo, kvp, kvi, seq_lens, r, proj_t, gate, sinks,
     block_table) = _ua_problem(prefix, ext, window)  # fmt: skip

    def run(q, k, v, r, gate, sinks, qo, kvp, seq_lens, block_table, y=None):
        common = dict(q=q, qo_indptr=qo, seq_lens=seq_lens, r=r, proj_t=proj_t, gate=gate,
                      sinks=sinks, scale=D**-0.5, y=y)  # fmt: skip
        if local:
            return ua.ua_local_extend(k=k, v=v, k_pool=kc, v_pool=vc, kv_indptr=kvp,
                                      kv_indices=kvi, window=window, **common)  # fmt: skip
        return ua.ua_global_extend(
            k_pool=kc, v_pool=vc, block_table=block_table, **common
        )

    rows = q.shape[0]
    y = run(q, k_ext, v_ext, r, gate, sinks, qo, kvp, seq_lens, block_table)
    padded = lambda t: torch.cat([t, torch.randn_like(t[:pad])])  # noqa: E731
    empty = (
        lambda t, fill: torch.cat(  # noqa: E731
            [
                t,
                torch.full(
                    (slots - len(ext), *t.shape[1:]),
                    fill,
                    dtype=t.dtype,
                    device=t.device,
                ),
            ]
        )
    )
    stale = torch.full((rows + pad, H * D), float("nan"), device="cuda", dtype=y.dtype)
    y_padded = run(
        padded(q), padded(k_ext), padded(v_ext), padded(r), padded(gate), padded(sinks),
        empty(qo, qo[-1].item()), empty(kvp, kvp[-1].item()), empty(seq_lens, 0),
        empty(block_table, 0), y=stale,
    )  # fmt: skip
    assert torch.equal(y_padded[:rows], y)
    assert torch.equal(y_padded[rows:], torch.zeros_like(y_padded[rows:]))


def _ua_backend(**values):
    from types import SimpleNamespace

    return SimpleNamespace(
        page_size=values.pop("page_size"),
        enable_deterministic=values.pop("enable_deterministic"),
        forward_metadata=SimpleNamespace(max_extend_len=values.pop("max_extend_len")),
        runner_ids=SimpleNamespace(is_translating=values.pop("is_translating")),
        token_to_kv_pool=SimpleNamespace(dtype=values.pop("kv_dtype")),
    )


@pytest.mark.parametrize(
    "change, takes",
    [
        ({}, True),
        ({"mode": "MIXED"}, True),
        ({"is_local": False}, True),
        # Inkling-2-Small's config: sliding_window_size 1024, a 1023-key window
        ({"sliding_window_size": 512}, True),
        ({"gfx95": False}, False),
        ({"mode": "DECODE"}, False),
        ({"mode": "TARGET_VERIFY"}, False),
        ({"mode": "DRAFT_EXTEND_V2"}, False),
        # the window staging rows are one KV head wide: more crashed the first long prefill
        ({"num_tp_kv_heads": 2, "num_tp_heads": 12}, False),
        ({"num_tp_heads": 8}, False),
        ({"head_dim": 64}, False),
        ({"d_rel": 8}, False),
        ({"sliding_window_size": 1025}, False),
        ({"is_local": False, "page_size": 64}, False),
        ({"kv_dtype": torch.float8_e4m3fn}, False),
        ({"ua_proj_t": None}, False),
        ({"max_extend_len": 16}, False),
        ({"enable_deterministic": True}, False),
        # the global block table reads req_to_token, untranslated under unified memory
        ({"is_translating": True}, False),
        ({"available": False}, False),
    ],
)
@pytest.mark.parametrize("hybrid", [False, True])
def test_takes_ua_only_at_tested_geometry(monkeypatch, change, takes, hybrid):
    """A layer's prefill takes the UA fork only on gfx950, for plain or mixed extends past the
    verify kernel's limit, after loading, outside deterministic mode and id translation, at the
    geometry it is tested at (one KV head and 6 query heads per rank, head dim 128, d_rel 16, a
    bf16 KV cache, a window of at most 1023 keys behind the query, which a config
    sliding_window_size of 1024 gives, 128-token pages on global layers), and when its kernel
    imports; also through a hybrid backend's full-attention backend."""
    from types import SimpleNamespace

    from sglang.srt.layers.attention import triton_backend_hip
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.inkling_common import inkling2_attn_hip

    values = dict(is_local=True, num_tp_heads=6, num_tp_kv_heads=1, head_dim=128, d_rel=16,
                  sliding_window_size=1024, ua_proj_t=torch.empty(0), page_size=128,
                  kv_dtype=torch.bfloat16, max_extend_len=4096, enable_deterministic=False,
                  is_translating=False, gfx95=True, available=True, mode="EXTEND")  # fmt: skip
    values.update(change)
    mode = getattr(ForwardMode, values.pop("mode"))
    monkeypatch.setattr(inkling2_attn_hip, "_IS_GFX95", values.pop("gfx95"))
    available = values.pop("available")
    monkeypatch.setattr(triton_backend_hip, "ua_available", lambda: available)
    backend = _ua_backend(
        **{k: values.pop(k) for k in ("page_size", "kv_dtype", "max_extend_len",
                                      "enable_deterministic", "is_translating")}
    )  # fmt: skip
    if hybrid:
        wrapper = object.__new__(HybridLinearAttnBackend)
        wrapper.full_attn_backend = backend
        backend = wrapper
    monkeypatch.setattr(inkling2_attn_hip, "get_attn_backend", lambda: backend)
    sliding_window_size = values.pop("sliding_window_size")
    # as Inkling2Attention builds it: the window excludes the query's own key
    attn = RadixAttention(
        values["num_tp_heads"], values["head_dim"], 1.0, values["num_tp_kv_heads"], 0,
        sliding_window_size=sliding_window_size - 1 if values["is_local"] else -1,
    )  # fmt: skip
    attention = SimpleNamespace(**values)
    assert inkling2_attn_hip.takes_ua(attention, attn, mode) is takes


@pytest.mark.skipif(not _is_gfx950(), reason="the UA projection is filled on gfx950")
def test_prepare_loop_refills_ua_proj_t_in_place():
    """A weight reload copies into the projection's storage without rebinding it; prepare_loop
    then refreshes the transposed projection the UA fork reads in place, so a captured graph's
    pointer sees the new weights instead of a stale transpose. A direct weight update, which
    skips prepare_loop, is refused once the transpose exists."""
    from types import SimpleNamespace

    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _direct_weight_update_error,
    )
    from sglang.srt.models.inkling2 import Inkling2CausalLLM

    proj = torch.nn.Parameter(torch.randn(16, EXT, device="cuda").bfloat16())
    attn = torch.nn.Module()
    attn.rel_logits_proj = SimpleNamespace(proj=proj)
    attn.ua_proj_t = None
    attn._direct_weight_update_error = None
    layer = torch.nn.Module()
    layer.attn = attn
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    model.config = SimpleNamespace(loop_config=None)
    assert _direct_weight_update_error(model) is None
    Inkling2CausalLLM.prepare_loop(model)
    first = attn.ua_proj_t
    assert first.is_contiguous() and torch.equal(first, proj.data.t())
    assert "load_format='direct'" in _direct_weight_update_error(model)
    proj.data.copy_(torch.randn_like(proj.data))
    Inkling2CausalLLM.prepare_loop(model)
    assert attn.ua_proj_t.data_ptr() == first.data_ptr()
    assert torch.equal(attn.ua_proj_t, proj.data.t())


def _fp32_out_layer():
    from sglang.srt.layers.radix_attention import RadixAttention

    return RadixAttention(num_heads=H, head_dim=D, scaling=D**-0.5, num_kv_heads=HKV,
                          layer_id=0, out_dtype=torch.float32)  # fmt: skip


@pytest.mark.parametrize("gated", [True, False])
def test_prefill_graph_attention_buffer_follows_q_when_gated(monkeypatch, gated):
    """A gated (gate_sink) attention returns its output in q's dtype, so RadixAttention's
    eager prefill-graph region allocates its buffer in q's dtype even where the layer
    declares an FP32 out_dtype; without the gate, out_dtype wins."""
    from types import SimpleNamespace

    from sglang.srt.layers import radix_attention
    from sglang.srt.model_executor.forward_mode import ForwardMode

    for name in ("is_in_prefill_graph_scope", "is_in_breakable_cuda_graph"):
        monkeypatch.setattr(radix_attention, name, lambda: True)
    monkeypatch.setattr(radix_attention, "is_in_full_prefill_graph", lambda: False)
    seen = {}

    def eager(self, q, k, v, output, *args, **kwargs):
        seen["dtype"] = output.dtype

    monkeypatch.setattr(radix_attention.RadixAttention, "_eager_attention", eager)
    layer = _fp32_out_layer()
    q = torch.zeros(4, H, D, device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros(4, HKV, D, device="cuda", dtype=torch.bfloat16)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, mha_return_lse=False)
    extra = {"gate_sink": (None, None)} if gated else {}
    layer.forward(q, kv, kv, batch, **extra)
    assert seen["dtype"] == (torch.bfloat16 if gated else torch.float32)


@pytest.mark.parametrize("gated", [True, False])
def test_padded_rows_attention_buffer_follows_q_when_gated(monkeypatch, gated):
    """On a padded batch's real rows, the output buffer handed to the backend follows q's
    dtype for a gated attention and the layer's FP32 out_dtype otherwise."""
    from types import SimpleNamespace

    from sglang.srt.layers.attention import graph_utils

    seen = {}

    class Backend:
        def forward(self, q, k, v, layer, forward_batch, save_kv_cache, **kwargs):
            seen["dtype"] = forward_batch._attn_output.dtype
            return forward_batch._attn_output

    monkeypatch.setattr(graph_utils, "get_attn_backend", lambda: Backend())
    layer = _fp32_out_layer()
    q = torch.zeros(6, H, D, device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros(6, HKV, D, device="cuda", dtype=torch.bfloat16)
    batch = SimpleNamespace(mha_return_lse=False, _attn_output=None,
                            out_cache_loc=torch.zeros(6, dtype=torch.int64, device="cuda"),
                            positions=None)  # fmt: skip
    extra = {"gate_sink": (None, None)} if gated else {}
    graph_utils._attention_on_real_rows(layer, 4, q, kv, kv, batch, True, **extra)
    assert seen["dtype"] == (torch.bfloat16 if gated else torch.float32)


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize("local", [True, False])
def test_forward_ua_builds_inputs_from_the_backend(local):
    """The backend's UA call: the global layers' block table from req_to_token at the batch's
    request pool slots (in any order), the local layers' window rail from kv_indptr and
    kv_indices; the result is bitwise the launcher's on hand-built inputs."""
    from types import SimpleNamespace

    from sglang.kernels.ops.attention import inkling2_ua_hip as ua
    from sglang.srt.layers.attention import triton_backend_hip

    prefix, ext = (300, 2000, 0), (129, 600, 700)
    window = 1023 if local else None
    (q, k_ext, v_ext, kc, vc, qo, kvp, kvi, seq_lens, r, proj_t, gate, sinks,
     block_table) = _ua_problem(prefix, ext, window)  # fmt: skip
    _, _, _, _, _, _, _, _, _, slots, seq = _paged_problem(prefix, ext, window)
    pool_slots = torch.tensor([5, 1, 3], device="cuda")
    req_to_token = torch.zeros(8, 4096, dtype=torch.int64, device="cuda")
    for b, sl in enumerate(slots):
        req_to_token[pool_slots[b], : sl.numel()] = sl
    kv_layer = SimpleNamespace(key=lambda: kc, value=lambda: vc)
    backend = SimpleNamespace(
        kv_layers=SimpleNamespace(read=lambda layer_id: kv_layer),
        forward_metadata=SimpleNamespace(qo_indptr=qo),
        page_size=128,
        req_to_token=req_to_token,
    )
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=H, tp_k_head_num=HKV,
                            tp_v_head_num=HKV, qk_head_dim=D, v_head_dim=D, scaling=D**-0.5)  # fmt: skip
    batch = SimpleNamespace(req_pool_indices=pool_slots, seq_lens=seq_lens)
    got = triton_backend_hip._forward_ua(
        backend=backend, q=q, k=k_ext, v=v_ext, layer=layer, kv_indptr=kvp,
        kv_indices=kvi, window=window if local else -1, causal=True, r=r, proj_t=proj_t,
        gate_sink=(gate, sinks), forward_batch=batch, o=None,
    )  # fmt: skip
    common = dict(q=q, qo_indptr=qo, seq_lens=seq_lens, r=r, proj_t=proj_t, gate=gate,
                  sinks=sinks, scale=D**-0.5)  # fmt: skip
    if local:
        want = ua.ua_local_extend(k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, kv_indptr=kvp,
                                  kv_indices=kvi, window=window, **common)  # fmt: skip
    else:
        want = ua.ua_global_extend(
            k_pool=kc, v_pool=vc, block_table=block_table, **common
        )
    assert torch.equal(got, want)


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
def test_ua_local_extend_ignores_rail_keys_beyond_the_window():
    """The backend's window rail for an extend holds window + 1 keys, the oldest of which no
    query attends to and the window sub-pool may already have released (its id then reads back
    as the -1 tombstone). The local fork must not stage it: same output as the window-long rail,
    and staged lengths without it."""
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua

    window = 1023
    prefix, ext = (2047, 5000, 1500), (300, 129, 7)
    (q, k_ext, v_ext, kc, vc, qo, kvp, kvi, seq_lens, r, proj_t, gate, sinks,
     _) = _ua_problem(prefix, ext, window)  # fmt: skip
    _, _, _, _, _, _, _, _, _, slots, _ = _paged_problem(prefix, ext, window)
    # the backend's rail: window + 1 keys, the oldest released (-1)
    long_kvp = torch.tensor([0, *torch.tensor([window + 1] * len(prefix)).cumsum(0).tolist()],
                            device="cuda", dtype=torch.int32)  # fmt: skip
    long_kvi = torch.cat([
        torch.cat([torch.full((1,), -1, device="cuda"), sl[p - window : p]])
        for sl, p in zip(slots, prefix)
    ]).long()  # fmt: skip
    common = dict(q=q, k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, qo_indptr=qo, seq_lens=seq_lens,
                  r=r, proj_t=proj_t, gate=gate, sinks=sinks, scale=D**-0.5, window=window)  # fmt: skip
    want = ua.ua_local_extend(kv_indptr=kvp, kv_indices=kvi, **common)
    got = ua.ua_local_extend(kv_indptr=long_kvp, kv_indices=long_kvi, **common)
    assert torch.equal(got, want)
    _, _, _, staged = ua._stage_window_kv(k_ext, v_ext, kc, vc, qo, long_kvp, long_kvi,
                                         seq_lens, window)  # fmt: skip
    _, _, _, want_staged = ua._stage_window_kv(k_ext, v_ext, kc, vc, qo, kvp, kvi, seq_lens,
                                               window)  # fmt: skip
    assert torch.equal(staged, want_staged)


# ===== split-KV decode (inkling2_decode_split_hip) =====


def _split_decode_problem(kv_lens, seed, heads=H, kv_heads=HKV):
    torch.manual_seed(seed)
    batch, total = len(kv_lens), sum(kv_lens)
    k_buf = torch.randn(total + 7, kv_heads, D, device="cuda", dtype=torch.bfloat16)
    v_buf = torch.randn_like(k_buf)
    kvp = torch.tensor(
        [0, *torch.tensor(kv_lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    kvi = torch.randperm(total + 7, device="cuda")[:total].long()
    q = torch.randn(batch, heads, D, device="cuda", dtype=torch.bfloat16) * 2
    bias = torch.randn(batch, heads, EXT, device="cuda", dtype=torch.bfloat16)
    # strided gate and sinks, as the qkvr split hands them over
    gate = torch.randn(batch, 3 * heads * D, device="cuda", dtype=torch.bfloat16)[
        :, heads * D : 2 * heads * D
    ]
    sinks = torch.randn(batch, 2 * heads, device="cuda", dtype=torch.bfloat16)[
        :, :heads
    ]
    return q, k_buf, v_buf, kvp, kvi, bias, gate, sinks


def _split_decode_reference(q, k_buf, v_buf, kvp, kvi, bias, gate, sinks):
    out = []
    heads, group = q.shape[1], q.shape[1] // k_buf.shape[1]
    for b in range(q.shape[0]):
        idx = kvi[kvp[b] : kvp[b + 1]]
        k = k_buf[idx].double().repeat_interleave(group, 1)
        v = v_buf[idx].double().repeat_interleave(group, 1)
        n = k.shape[0]
        dist = torch.arange(n - 1, -1, -1, device=q.device)
        bb = torch.where(dist < EXT, bias[b].double()[:, dist.clamp(max=EXT - 1)], 0.0)
        s = torch.einsum("hd,nhd->hn", q[b].double(), k) * D**-0.5 + bb
        lse = torch.logsumexp(s, -1)
        o = torch.einsum("hn,nhd->hd", torch.softmax(s, -1), v)
        g = (
            torch.sigmoid(gate[b].double().view(heads, D))
            * torch.sigmoid(lse - sinks[b].double())[:, None]
        )
        out.append(o * g)
    return torch.stack(out)


def _split_decode(
    q, k_buf, v_buf, kvp, kvi, bias, gate, sinks, num_splits, num_stages=1
):
    from sglang.kernels.ops.attention.inkling2_decode_split_hip import (
        split_decode_attention,
    )

    o = torch.empty(q.shape, device="cuda", dtype=torch.bfloat16)
    return split_decode_attention(
        q=q,
        k_buf=k_buf,
        v_buf=v_buf,
        o=o,
        kv_indptr=kvp,
        kv_indices=kvi,
        rel_bias=bias,
        gate=gate,
        sinks=sinks,
        sm_scale=D**-0.5,
        num_splits=num_splits,
        num_stages=num_stages,
    )


def _gated_decode_attention_fwd(q, k_buf, v_buf, kvp, kvi, bias, gate, sinks, splits=8):
    from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod

    batch, heads = q.shape[:2]
    o = torch.empty(q.shape, device="cuda", dtype=torch.bfloat16)
    decode_attention_fwd(
        q,
        k_buf,
        v_buf,
        o,
        kvp,
        kvi,
        torch.empty(batch, heads, splits, D, device="cuda"),
        torch.empty(batch, heads, splits, device="cuda"),
        torch.full((batch,), splits, device="cuda", dtype=torch.int32),
        splits,
        D**-0.5,
        1.0,
        1.0,
        score_mod=relative_bias_score_mod,
        aux_tensors=[bias],
        gate_sink=(gate, sinks),
    )
    return o


# key counts below, at and across one 64-key block, the window, and beyond the extent
SPLIT_DECODE_KV_LENS = [
    (1,),
    (5, 63, 64, 65),
    (1024, 700, 3, 1024),
    (3000, 1, 2048, 9000),
]


@pytest.mark.parametrize("kv_lens", SPLIT_DECODE_KV_LENS)
@pytest.mark.parametrize("num_splits", [1, 4, 17, 128])
def test_split_decode_matches_reference(kv_lens, num_splits):
    args = _split_decode_problem(kv_lens, seed=len(kv_lens) + num_splits)
    ref = _split_decode_reference(*args)
    out = _split_decode(*args, num_splits=num_splits)
    assert not out.isnan().any()
    # bf16 output: one rounding of an O(1) value
    assert _rel(out, ref) < 5e-3
    # the path it replaces lands within the same bound of it
    assert _rel(out, _gated_decode_attention_fwd(*args)) < 5e-3


@pytest.mark.parametrize("heads, kv_heads", [(16, 4), (64, 8)])
@pytest.mark.parametrize("batch", [16, 17])
def test_split_decode_gqa_groups(heads, kv_heads, batch):
    """Several KV heads (query groups of 4 and 8), at and past the 16-request
    threshold, with key counts mixing short window-style lists and long ones."""
    kv_lens = [(5, 64, 300, 1500)[i % 4] for i in range(batch)]
    args = _split_decode_problem(kv_lens, seed=batch, heads=heads, kv_heads=kv_heads)
    ref = _split_decode_reference(*args)
    for num_splits in (1, 13):
        for num_stages in (1, 2):
            out = _split_decode(*args, num_splits=num_splits, num_stages=num_stages)
            assert _rel(out, ref) < 5e-3, (num_splits, num_stages, _rel(out, ref))
    assert _rel(_gated_decode_attention_fwd(*args), ref) < 5e-3


def test_plan_splits():
    """Two programs per CU over the batch, at least one split, at most 128 on global
    layers and one 64-key block of the window per split on window layers."""
    from sglang.kernels.ops.attention.inkling2_decode_split_hip import plan_splits

    def plan(batch, is_window=False, extent=1024, kv_heads=1):
        return plan_splits(
            is_window=is_window,
            batch=batch,
            kv_heads=kv_heads,
            extent=extent,
            num_cus=256,
        )

    assert [plan(b) for b in (1, 4, 16, 64, 512, 4096)] == [128, 128, 32, 8, 1, 1]
    assert plan(1, is_window=True, extent=1024) == 17
    assert plan(1, is_window=True, extent=128) == 3
    assert plan(64, is_window=True) == 8
    # the work is requests x KV heads
    assert plan(16, kv_heads=4) == plan(64) == 8


@pytest.mark.parametrize("window", [None, 512])
def test_forward_split_decode_graph_replay(window):
    """The backend entry, captured once at 16 requests, replays new KV lengths, key
    slots and queries like an eager call: the split count depends only on the batch,
    and the FP32 partials it allocates during capture come from the graph's pool."""
    from types import SimpleNamespace

    from sglang.srt.layers.attention.triton_backend_hip import forward_split_decode

    bs, pool, heads, kv_heads = 16, 40_000, 16, 4
    g = torch.Generator(device="cuda").manual_seed(0)
    k_buf = torch.randn(
        pool, kv_heads, D, device="cuda", dtype=torch.bfloat16, generator=g
    )
    v_buf = torch.randn(
        pool, kv_heads, D, device="cuda", dtype=torch.bfloat16, generator=g
    )
    kv = SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
    backend = SimpleNamespace(
        kv_layers=SimpleNamespace(read=lambda layer_id: kv),
        device_core_count=torch.cuda.get_device_properties(0).multi_processor_count,
    )
    layer = SimpleNamespace(
        layer_id=0,
        sliding_window_size=window,
        tp_q_head_num=heads,
        tp_k_head_num=kv_heads,
        qk_head_dim=D,
        v_head_dim=D,
        scaling=D**-0.5,
    )
    q = torch.empty(bs, heads * D, device="cuda", dtype=torch.bfloat16)
    o = torch.empty_like(q)
    kv_indptr = torch.zeros(bs + 1, device="cuda", dtype=torch.int32)
    kv_indices = torch.zeros(pool, device="cuda", dtype=torch.int64)
    bias = torch.empty(bs, heads, EXT, device="cuda", dtype=torch.bfloat16)
    gate = torch.empty(bs, heads * D, device="cuda", dtype=torch.bfloat16)
    sinks = torch.empty(bs, heads, device="cuda", dtype=torch.bfloat16)

    def fill(lens):
        q.copy_(torch.randn(q.shape, device="cuda", generator=g))
        bias.copy_(torch.randn(bias.shape, device="cuda", generator=g))
        gate.copy_(torch.randn(gate.shape, device="cuda", generator=g))
        sinks.copy_(torch.randn(sinks.shape, device="cuda", generator=g))
        kv_indptr[1:] = torch.tensor(lens, device="cuda").cumsum(0)
        kv_indices[: sum(lens)] = torch.randperm(pool, device="cuda", generator=g)[
            : sum(lens)
        ]

    def run(out):
        return forward_split_decode(
            backend,
            q=q,
            o=out,
            layer=layer,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            rel_bias=bias,
            gate_sink=(gate, sinks),
        )

    fill([64] * bs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(o)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(o)
    mixed = [(1, 63, 64, 65, 1500)[i % 5] for i in range(bs)]
    for lens in ([1] * bs, [2000] * bs, mixed, [0] + mixed[1:]):
        fill(lens)
        graph.replay()
        torch.cuda.synchronize()
        eager = run(torch.empty_like(o))
        assert torch.equal(o, eager) and not o.isnan().any()
        # a row without keys (never a real decode request) only needs to stay finite
        rows = [i for i, n in enumerate(lens) if n]
        ref = _split_decode_reference(
            q.view(bs, heads, D), k_buf, v_buf, kv_indptr, kv_indices, bias, gate, sinks
        )
        assert _rel(o.view(bs, heads, D)[rows], ref[rows]) < 5e-3


def test_split_decode_deterministic():
    args = _split_decode_problem((3000, 1, 2048, 9000, 64), seed=7)
    a = _split_decode(*args, num_splits=32)
    b = _split_decode(*args, num_splits=32)
    assert torch.equal(a, b)


@pytest.mark.parametrize("kv_lens", SPLIT_DECODE_KV_LENS)
@pytest.mark.parametrize("num_splits", [1, 17, 128])
def test_split_decode_pipelined_matches(kv_lens, num_splits):
    """The pipelined key loop (num_stages 2, the backend's setting) changes only the
    schedule of the key loop: same reference bound, and within one bf16 ulp of the
    unpipelined kernel at the output's scale."""
    args = _split_decode_problem(kv_lens, seed=len(kv_lens) + num_splits)
    ref = _split_decode_reference(*args)
    one = _split_decode(*args, num_splits=num_splits, num_stages=1)
    two = _split_decode(*args, num_splits=num_splits, num_stages=2)
    assert not two.isnan().any()
    assert _rel(two, ref) < 5e-3
    # Within 1 bf16 ulp at the output's scale; elementwise, outputs near zero can
    # differ by more ulps (even in sign) after the different FP32 accumulation order.
    assert (two.float() - one.float()).abs().max() <= 2**-7 * one.float().abs().max()
    # measured rel <= 9e-5 (the FP32 accumulation order only)
    assert _rel(two, one) < 2e-4, _rel(two, one)
    assert torch.equal(two, _split_decode(*args, num_splits=num_splits, num_stages=2))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
