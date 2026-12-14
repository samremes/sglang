"""The swap planner Muse Spark and Inkling-2 share: its swaps are pinned to what Muse Spark's planner produced before
it moved here, so a change to either model's placement shows up as a changed plan."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import numpy as np
import pytest

from sglang.srt.eplb.swap_planner import (
    MAX_SWAPS,
    plan_dispatch_group_swaps,
    plan_swaps,
    plan_swaps_joint,
    source_slots,
)

# Computed with sglang.srt.rocm_muse_spark.expert_placement before the planner moved (same seeds and inputs).
SINGLE = {
    (0, 16, 4): [(13, 10), (14, 6)],
    (1, 64, 16): [(40, 56)],
    (2, 384, 48): [(156, 131)],
}
UNIFORM_384_48 = [(164, 35), (149, 76), (324, 143), (15, 70), (163, 261), (339, 96)]
JOINT = {
    (10, 16, 4): [(11, 6), (12, 2), (2, 6)],
    (11, 384, 48): [
        (26, 240), (238, 344), (48, 383), (112, 254), (314, 249), (41, 299),
        (163, 124), (210, 244), (92, 117), (20, 242), (308, 160), (380, 139),
    ],
}  # fmt: skip


@pytest.mark.parametrize("seed,slots,local", list(SINGLE))
def test_plan_swaps_unchanged(seed, slots, local):
    load = np.random.default_rng(seed).zipf(1.6, size=slots).clip(max=10**6)
    assert plan_swaps(load.astype(np.int64), local) == SINGLE[seed, slots, local]


def test_plan_swaps_unchanged_on_an_even_mix():
    load = np.random.default_rng(20).integers(0, 1000, size=384).astype(np.int64)
    assert plan_swaps(load, 48) == UNIFORM_384_48


@pytest.mark.parametrize("seed,slots,local", list(JOINT))
def test_plan_swaps_joint_unchanged(seed, slots, local):
    loads = np.random.default_rng(seed).integers(0, 1000, size=(2, slots))
    assert plan_swaps_joint(loads.astype(np.int64), local) == JOINT[seed, slots, local]


def test_source_slots_applies_swaps_in_order():
    swaps = [(0, 5), (3, 9), (12, 1), (5, 3)]
    expected = [5, 12, 2, 0, 4, 9, 6, 7, 8, 3, 10, 11, 1, 13, 14, 15]
    assert source_slots(swaps, 16) == expected


def test_plan_dispatch_group_swaps_intra_rank_and_bounded():
    """Zero-NCCL intra-rank swaps place each rank's hottest experts in G_last,
    never cross ranks, stay within 2*MAX_SWAPS staging rows, and no-op on flat loads."""
    rng = np.random.default_rng(7)
    load = rng.zipf(1.8, size=384).clip(max=10**5).astype(np.int64)
    # Plant extreme super-experts inside G0 on every rank.
    for r in range(4):
        load[r * 96 + 0] = 90000
        load[r * 96 + 3] = 75000

    sw = plan_swaps(load, 96)
    src_cross = source_slots(sw, 384)
    already = [
        sum(src_cross[r * 96 + k] != r * 96 + k for k in range(96)) for r in range(4)
    ]
    local_sw = plan_dispatch_group_swaps(
        load[src_cross],
        num_local=96,
        dispatch_groups=6,
        top_in_last=5,
        max_changed_per_rank=2 * MAX_SWAPS,
        already_changed=already,
    )
    assert local_sw == plan_dispatch_group_swaps(
        load[src_cross],
        num_local=96,
        dispatch_groups=6,
        top_in_last=5,
        max_changed_per_rank=2 * MAX_SWAPS,
        already_changed=already,
    )
    assert all(i // 96 == j // 96 for i, j in local_sw)

    src = source_slots(sw + local_sw, 384)
    final_load = load[src]
    for r in range(4):
        changed = sum(src[r * 96 + k] != r * 96 + k for k in range(96))
        assert changed <= 2 * MAX_SWAPS
        local = final_load[r * 96 : (r + 1) * 96]
        top5 = np.sort(local)[-5:]
        assert np.all(np.isin(top5, local[80:96]))
        assert int(local[:16].max()) < int(top5[0])

    # Flat or degenerate dispatch_groups emits no swaps.
    assert plan_dispatch_group_swaps(np.ones(384, dtype=np.int64), 96, 6) == []
    assert plan_dispatch_group_swaps(load, 96, 1) == []
    assert plan_dispatch_group_swaps(load, 96, 7) == []
