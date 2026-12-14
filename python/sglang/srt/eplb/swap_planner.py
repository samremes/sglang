"""Swap-only expert placement planning: greedy slot swaps that move the heaviest expert-parallel rank's load toward
the mean, shared by the models that place their own experts (Muse Spark on ROCm, Inkling-2's --enable-eplb). Pure
numpy and deterministic, so every rank plans the same swaps from the same counts."""

import numpy as np

# Per layer: stop when a swap gains under MIN_GAIN of the mean rank load, or after MAX_SWAPS swaps (each moves
# two experts, ~25 MB apiece).
MAX_SWAPS = 12
MIN_GAIN = 0.005


def plan_swaps(load: np.ndarray, num_local: int) -> list[tuple[int, int]]:
    """Greedy slot swaps lowering the heaviest rank's load; ``load`` is per physical slot (rank = slot // num_local).
    Deterministic: the same counts give the same swaps on every rank."""
    load = load.astype(np.int64).copy()
    ranks = load.size // num_local
    mean = load.sum() / ranks
    swaps = []
    for _ in range(MAX_SWAPS):
        rank_load = load.reshape(ranks, num_local).sum(1)
        a = int(np.argmax(rank_load))
        la = load[a * num_local : (a + 1) * num_local]
        best = None
        for b in np.argsort(rank_load, kind="stable"):
            b = int(b)
            if b == a:
                continue
            lb = load[b * num_local : (b + 1) * num_local]
            d = la[:, None] - lb[None, :]
            new_max = np.maximum(rank_load[a] - d, rank_load[b] + d)
            new_max = np.where(
                (d > 0) & (d < rank_load[a] - rank_load[b]),
                new_max,
                np.iinfo(np.int64).max,
            )
            k = int(np.argmin(new_max))
            if best is None or new_max.flat[k] < best[0]:
                best = (
                    int(new_max.flat[k]),
                    a * num_local + k // num_local,
                    b * num_local + k % num_local,
                )
        if best is None or rank_load[a] - best[0] < MIN_GAIN * mean:
            break
        _, i, j = best
        load[[i, j]] = load[[j, i]]
        swaps.append((i, j))
    return swaps


def plan_swaps_joint(loads: np.ndarray, num_local: int) -> list[tuple[int, int]]:
    """``plan_swaps`` for several loads per slot (rows [k, slots]): a rank's cost is its largest load relative to that
    load's mean over ranks, and each swap lowers the heaviest rank's cost the most. Deterministic."""
    loads = loads.astype(np.float64)
    ranks = loads.shape[1] // num_local
    means = loads.sum(1, keepdims=True) / ranks
    norm = loads / np.where(means > 0, means, 1.0)
    swaps = []
    for _ in range(MAX_SWAPS):
        rank_load = norm.reshape(-1, ranks, num_local).sum(2)  # [k, ranks]
        cost = rank_load.max(0)
        a = int(np.argmax(cost))
        la = norm[:, a * num_local : (a + 1) * num_local]
        best = None
        for b in np.argsort(cost, kind="stable"):
            b = int(b)
            if b == a:
                continue
            lb = norm[:, b * num_local : (b + 1) * num_local]
            d = la[:, :, None] - lb[:, None, :]  # [k, slot of a, slot of b]
            new_a = (rank_load[:, a, None, None] - d).max(0)
            new_b = (rank_load[:, b, None, None] + d).max(0)
            new_max = np.maximum(new_a, new_b)
            k = int(np.argmin(new_max))
            if best is None or new_max.flat[k] < best[0]:
                best = (
                    float(new_max.flat[k]),
                    a * num_local + k // num_local,
                    b * num_local + k % num_local,
                )
        if best is None or cost[a] - best[0] < MIN_GAIN:
            break
        _, i, j = best
        norm[:, [i, j]] = norm[:, [j, i]]
        swaps.append((i, j))
    return swaps


def source_slots(swaps: list[tuple[int, int]], num_experts: int) -> list[int]:
    """src[p] = the slot whose expert ends up in slot p after applying ``swaps`` in order."""
    src = list(range(num_experts))
    for i, j in swaps:
        src[i], src[j] = src[j], src[i]
    return src


def plan_dispatch_group_swaps(
    load: np.ndarray,
    num_local: int,
    dispatch_groups: int,
    *,
    top_in_last: int | None = None,
    max_changed_per_rank: int = 2 * MAX_SWAPS,
    already_changed: list[int] | None = None,
) -> list[tuple[int, int]]:
    """Deterministic zero-NCCL intra-rank slot swaps for expert-group dispatch (``g_exp > 1``).

    Moves each rank's ``top_in_last`` hottest experts into the last local group
    ``G_{g-1}`` and evicts heavy experts out of ``G0`` into ``G1..G_{g-2}``,
    preventing first-hit ``G0`` wire collapse while earlier groups' GEMM1 compute
    hides the hottest experts' dispatch wire. Bounded so total changed slots per
    rank (including ``already_changed`` from cross-rank swaps) never exceed
    ``max_changed_per_rank``.
    """
    if dispatch_groups <= 1 or num_local % dispatch_groups != 0:
        return []
    load = load.astype(np.int64).copy()
    ranks = load.size // num_local
    group_size = num_local // dispatch_groups
    k_hot = (
        max(1, min(group_size, group_size // 3))
        if top_in_last is None
        else max(1, min(group_size, int(top_in_last)))
    )
    swaps: list[tuple[int, int]] = []
    for r in range(ranks):
        base = r * num_local
        local = load[base : base + num_local]
        if int(local.max()) <= int(local.min()):
            continue
        used_before = already_changed[r] if already_changed is not None else 0
        budget = max(0, (max_changed_per_rank - used_before) // 2)
        if budget == 0:
            continue

        order_desc = np.argsort(-local, kind="stable")
        hot_set = {int(i) for i in order_desc[:k_hot]}
        g_last_start = num_local - group_size

        hot_outside = [int(i) for i in order_desc[:k_hot] if int(i) < g_last_start]
        last_non_hot_asc = sorted(
            (i for i in range(g_last_start, num_local) if i not in hot_set),
            key=lambda i: (int(local[i]), i),
        )
        last_non_hot_desc = list(reversed(last_non_hot_asc))

        did = 0
        for src_i in hot_outside:
            if did >= budget or not last_non_hot_asc:
                break
            if src_i < group_size:
                dst_j = last_non_hot_asc[0]
                if int(local[src_i]) <= int(local[dst_j]):
                    continue
                last_non_hot_asc.pop(0)
                last_non_hot_desc.remove(dst_j)
            else:
                dst_j = last_non_hot_desc[0]
                if int(local[src_i]) <= int(local[dst_j]):
                    continue
                last_non_hot_desc.pop(0)
                last_non_hot_asc.remove(dst_j)
            local[src_i], local[dst_j] = local[dst_j], local[src_i]
            swaps.append((base + src_i, base + dst_j))
            did += 1

        if did < budget and dispatch_groups >= 3:
            g0_desc = sorted(range(group_size), key=lambda i: (-int(local[i]), i))
            mid_asc = sorted(
                range(group_size, g_last_start), key=lambda i: (int(local[i]), i)
            )
            med_val = int(np.median(local))
            for g0_i in g0_desc:
                if did >= budget or not mid_asc:
                    break
                mid_j = mid_asc[0]
                if int(local[g0_i]) <= max(int(local[mid_j]) * 2, med_val):
                    break
                mid_asc.pop(0)
                local[g0_i], local[mid_j] = local[mid_j], local[g0_i]
                swaps.append((base + g0_i, base + mid_j))
                did += 1
    return swaps
