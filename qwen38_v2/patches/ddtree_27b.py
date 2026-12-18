# SPDX-License-Identifier: Apache-2.0
"""Zero-retrain DDTree 16-node diffusion draft tree (Track C2, QWEN38_DDTREE=1).

Provides:
- Best-First search over [7, 16, 16] DFlash2 transition scores selecting 1 anchor +
  15 draft nodes in DFS topological order with active branch stack depth <= 3.
- Exact rational and float multi-branch sibling residual rejection sampling
  (p_res <- normalize([p_res - q_branch]+)), supporting deterministic Best-First
  siblings (q = delta_t), stochastic without-replacement SparseDraftProbs siblings,
  and hybrid (stochastic primary + deterministic backup) siblings.
- Reference GDN 3-slot UB-stack DFS recurrence & 16x16 tree causal mask builders.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DDTREE_MAX_NODES = 16
DDTREE_MAX_STEPS = 7
DDTREE_MAX_STACK = 3
DDTREE_K = 16


def ddtree_enabled() -> bool:
    return os.environ.get("QWEN38_DDTREE", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )


@dataclass
class DDTreePlan:
    """16-node DFS-ordered DDTree topology for a single request."""
    tokens: List[int]           # len <= 16; tokens[0] is anchor
    parent_idx: List[int]       # len <= 16; parent_idx[0] == -1, parent_idx[i] < i
    depths: List[int]           # len <= 16; depths[0] == 0, depths[i] in 1..7
    cand_col: List[int]         # len <= 16; cand_col[0] == 0, candidate col in 0..K-1
    tree_mask: List[List[int]]  # [N][N] 0/1 causal ancestor mask (self + ancestors)
    tree_mask_bits: List[int]   # [N] uint16 bitmask (bit j == tree_mask[i][j])
    max_stack_depth: int        # verified peak DFS UB stack depth (<= 3)


def _compute_dfs_stack_peak(parent_idx: Sequence[int]) -> int:
    """Simulate the exact GDN 3-slot UB parent stack along DFS order 0..N-1."""
    n = len(parent_idx)
    if n <= 1:
        return 0
    child_count = [0] * n
    last_child = [-1] * n
    for i in range(1, n):
        p = int(parent_idx[i])
        if p < 0 or p >= i:
            raise ValueError(f"Invalid DFS parent_idx[{i}]={p}")
        child_count[p] += 1
        last_child[p] = i

    stack: List[int] = []
    peak = 0
    cur_state_node = -1
    for i in range(n):
        p = int(parent_idx[i])
        if i > 0 and p != cur_state_node:
            if not stack or stack[-1] != p:
                raise ValueError(
                    f"Non-DFS order at node {i}: parent={p}, stack={stack}"
                )
            if i == last_child[p]:
                stack.pop()
        cur_state_node = i
        if child_count[i] >= 2:
            stack.append(i)
            if len(stack) > peak:
                peak = len(stack)
    if stack:
        raise ValueError(f"Unpopped stack entries at end of DFS: {stack}")
    return peak


def build_tree_causal_mask(parent_idx: Sequence[int]) -> Tuple[List[List[int]], List[int]]:
    """Build [N, N] 0/1 ancestor mask and [N] uint16 bitmask for DFS parent_idx."""
    n = len(parent_idx)
    mask = [[0] * n for _ in range(n)]
    bits = [0] * n
    for i in range(n):
        cur = i
        b = 0
        while cur >= 0:
            mask[i][cur] = 1
            b |= (1 << cur)
            cur = int(parent_idx[cur])
        bits[i] = b
    return mask, bits


def _row_log_softmax(row: Sequence[float], inv_temp: float = 1.0) -> List[float]:
    import math
    if not row:
        return []
    scale = inv_temp if inv_temp > 0.0 else 1.0
    m = max(float(v) * scale for v in row)
    exps = [math.exp(max(float(v) * scale - m, -80.0)) for v in row]
    z = sum(exps)
    log_z = math.log(z) if z > 0.0 else 0.0
    return [max(float(v) * scale - m, -80.0) - log_z for v in row]


def build_ddtree_best_first(
    anchor_token: int,
    cand_ids: Sequence[Sequence[int]],
    scores: Sequence[Sequence[Sequence[float]]],
    *,
    max_nodes: int = DDTREE_MAX_NODES,
    max_stack: int = DDTREE_MAX_STACK,
    inv_temp: float = 1.0,
    scores_are_log_probs: bool = False,
) -> DDTreePlan:
    """Single-request Best-First search over [S, K, K] transition scores.

    Selects 1 anchor + up to (max_nodes - 1) draft nodes with active DFS branch
    stack depth <= max_stack (default 3), then reorders into DFS topological order.
    """
    num_steps = len(cand_ids)
    k_width = len(cand_ids[0]) if num_steps > 0 else 0
    cap = max(1, min(int(max_nodes), DDTREE_MAX_NODES))
    if num_steps == 0 or k_width == 0 or cap == 1:
        mask, bits = build_tree_causal_mask([-1])
        return DDTreePlan([int(anchor_token)], [-1], [0], [0], mask, bits, 0)

    # Precompute row-normalized log-probs [S][K][K]
    lp: List[List[List[float]]] = []
    for s in range(num_steps):
        s_rows: List[List[float]] = []
        for r in range(k_width):
            if scores_are_log_probs:
                s_rows.append([float(v) for v in scores[s][r]])
            else:
                s_rows.append(_row_log_softmax(scores[s][r], inv_temp=inv_temp))
        lp.append(s_rows)

    # Node storage during Best-First expansion (node 0 = anchor)
    bf_tok = [int(anchor_token)]
    bf_parent = [-1]
    bf_depth = [0]
    bf_col = [0]
    bf_score = [0.0]
    bf_children: List[List[int]] = [[]]
    bf_child_toks: List[set] = [set()]

    def _can_add_child(parent: int) -> bool:
        # Adding a child to `parent` only changes branching status if len == 1 -> 2.
        if len(bf_children[parent]) != 1:
            return True
        # Count strict ancestors of `parent` that already have >= 2 children.
        anc_branches = 0
        cur = bf_parent[parent]
        while cur >= 0:
            if len(bf_children[cur]) >= 2:
                anc_branches += 1
            cur = bf_parent[cur]
        if anc_branches + 1 > max_stack:
            return False
        # Also verify no existing descendant of `parent` would exceed max_stack.
        stack_chk = [(bf_children[parent][0], anc_branches + 1)]
        while stack_chk:
            u, b_cnt = stack_chk.pop()
            if b_cnt > max_stack:
                return False
            next_b = b_cnt + (1 if len(bf_children[u]) >= 2 else 0)
            if next_b > max_stack and bf_children[u]:
                return False
            for ch in bf_children[u]:
                stack_chk.append((ch, next_b))
        return True

    # Frontier entries: (cum_score, parent_id, step_idx, col_idx, tok_id)
    frontier: List[Tuple[float, int, int, int, int]] = []

    def _push_children_candidates(node_id: int) -> None:
        step = bf_depth[node_id]
        if step >= num_steps:
            return
        prev_c = bf_col[node_id]
        row_lp = lp[step][prev_c]
        base = bf_score[node_id]
        for c in range(k_width):
            tok = int(cand_ids[step][c])
            frontier.append((base + row_lp[c], node_id, step, c, tok))

    _push_children_candidates(0)
    while len(bf_tok) < cap and frontier:
        # Pick highest cum_score legal candidate (deterministic tie-break: lower parent, lower col)
        best_i = -1
        best_key = None
        for idx, (sc, pid, step, col, tok) in enumerate(frontier):
            if tok in bf_child_toks[pid]:
                continue
            if not _can_add_child(pid):
                continue
            key = (sc, -pid, -step, -col)
            if best_key is None or key > best_key:
                best_key = key
                best_i = idx
        if best_i < 0:
            break
        sc, pid, step, col, tok = frontier.pop(best_i)
        nid = len(bf_tok)
        bf_tok.append(tok)
        bf_parent.append(pid)
        bf_depth.append(step + 1)
        bf_col.append(col)
        bf_score.append(sc)
        bf_children.append([])
        bf_child_toks.append(set())
        bf_children[pid].append(nid)
        bf_child_toks[pid].add(tok)
        _push_children_candidates(nid)

    # Order children of each node by descending cumulative score, then DFS pre-order
    for kids in bf_children:
        kids.sort(key=lambda u: (-bf_score[u], bf_col[u]))

    dfs_order: List[int] = []
    dfs_stack = [0]
    while dfs_stack:
        u = dfs_stack.pop()
        dfs_order.append(u)
        for ch in reversed(bf_children[u]):
            dfs_stack.append(ch)

    old_to_new = {old: new for new, old in enumerate(dfs_order)}
    tokens = [bf_tok[u] for u in dfs_order]
    parent_idx = [-1 if bf_parent[u] < 0 else old_to_new[bf_parent[u]] for u in dfs_order]
    depths = [bf_depth[u] for u in dfs_order]
    cand_col = [bf_col[u] for u in dfs_order]
    mask, bits = build_tree_causal_mask(parent_idx)
    peak = _compute_dfs_stack_peak(parent_idx)
    if peak > max_stack:
        raise RuntimeError(f"DDTree DFS stack peak {peak} > max_stack {max_stack}")
    return DDTreePlan(tokens, parent_idx, depths, cand_col, mask, bits, peak)


def _norm_frac(dist: Dict[int, Fraction]) -> Dict[int, Fraction]:
    clean = {k: Fraction(v) for k, v in dist.items() if v > 0}
    total = sum(clean.values(), Fraction(0))
    if total <= 0:
        raise ValueError("Distribution must have positive total mass")
    return {k: v / total for k, v in clean.items()}


def _build_children_map(parent_idx: Sequence[int]) -> List[List[int]]:
    n = len(parent_idx)
    children: List[List[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        p = int(parent_idx[i])
        if p < 0 or p >= i:
            raise ValueError(f"Invalid parent_idx[{i}]={p}")
        children[p].append(i)
    return children


def tree_residual_law_rational(
    tokens: Sequence[int],
    parent_idx: Sequence[int],
    target_dists: Sequence[Dict[int, Fraction]],
    branch_proposals: Sequence[Optional[Dict[int, Fraction]]],
) -> Dict[Tuple[int, ...], Fraction]:
    """Exact rational law of root-to-leaf multi-branch residual rejection sampling.

    At node `u` (starting from root `0`) with children `v_1, ..., v_m`:
      - Initialize residual target distribution `r = target_dists[u]` and survival mass `w = 1`.
      - For each child `v` in `children[u]`:
          * Let `t = tokens[v]` and `q = branch_proposals[v]` (if None, point-mass `delta_t`).
          * Acceptance probability given reaching `v`: `alpha = min(1, r(t) / q(t))`.
          * Branch accepted with probability `w * alpha`: emit `t` and recurse into node `v`!
          * Branch rejected with probability `w * (1 - alpha)`:
              compute unnormalized residual `res(x) = max(0, r(x) - q(x))`.
              Wait: for exact coupling when `t` is GIVEN (already drawn from `q`):
              the exact conditional residual distribution upon rejecting `t` is
              `r_next(x) = max(0, r(x) - q(x)) / sum_y max(0, r(y) - q(y))`!
              Notice `sum_y max(0, r(y) - q(y)) = 1 - sum_y min(r(y), q(y))`.
      - If all children are rejected, sample bonus token `x ~ r` and stop!

    Returns exact dict mapping emitted token tuple `(t_1, ..., t_L)` (length 1..max_depth+1)
    to exact rational probability `Fraction`, conditioned on the given realized tree.
    """
    n = len(tokens)
    children = _build_children_map(parent_idx)
    norm_targets = [_norm_frac(d) for d in target_dists]
    norm_props: List[Dict[int, Fraction]] = []
    for i in range(n):
        if i == 0:
            norm_props.append({})
        elif branch_proposals[i] is None:
            norm_props.append({int(tokens[i]): Fraction(1)})
        else:
            q_i = _norm_frac(branch_proposals[i])
            if q_i.get(int(tokens[i]), Fraction(0)) <= 0:
                raise ValueError(f"Branch node {i} token {tokens[i]} has zero proposal prob")
            norm_props.append(q_i)

    out: Dict[Tuple[int, ...], Fraction] = {}

    def _walk(u: int, prefix: Tuple[int, ...], reach_prob: Fraction) -> None:
        r = dict(norm_targets[u])
        surv = reach_prob
        for v in children[u]:
            if surv <= 0:
                break
            t = int(tokens[v])
            q = norm_props[v]
            rt = r.get(t, Fraction(0))
            qt = q[t]
            alpha = min(Fraction(1), rt / qt)
            if alpha > 0:
                _walk(v, prefix + (t,), surv * alpha)
            surv = surv * (Fraction(1) - alpha)
            if surv > 0:
                # Update residual distribution r <- normalize([r - q]+)
                all_keys = set(r.keys()) | set(q.keys())
                res = {x: r.get(x, Fraction(0)) - q.get(x, Fraction(0)) for x in all_keys}
                res = {x: val for x, val in res.items() if val > 0}
                z = sum(res.values(), Fraction(0))
                if z <= 0:
                    # Residual vanishes (only possible if q == r, where alpha == 1 so surv == 0)
                    surv = Fraction(0)
                    break
                r = {x: val / z for x, val in res.items()}

        if surv > 0:
            for tok, prob in r.items():
                seq = prefix + (tok,)
                out[seq] = out.get(seq, Fraction(0)) + surv * prob

    _walk(0, (), Fraction(1))
    return out


def tree_residual_verify(
    tokens: Sequence[int],
    parent_idx: Sequence[int],
    target_dists: Sequence[Dict[int, float]],
    branch_proposals: Sequence[Optional[Dict[int, float]]],
    u_accept: Sequence[float],
    u_bonus: float,
) -> Tuple[List[int], List[int]]:
    """Float implementation of root-to-leaf multi-branch residual rejection sampling.

    Args:
        tokens: [N] tree node tokens (tokens[0] is anchor).
        parent_idx: [N] DFS parent indices (parent_idx[0] == -1).
        target_dists: [N] normalized target probability dicts for each node.
        branch_proposals: [N] proposal distribution dicts for nodes 1..N-1 (None => delta_t).
        u_accept: [N] uniform draws in [0, 1) indexed by child node id `v`.
        u_bonus: uniform draw in [0, 1) for final residual bonus token.

    Returns:
        (emitted_tokens, accepted_node_path) where accepted_node_path starts with 0 (anchor)
        and lists every accepted tree node along the winning root-to-leaf branch.
    """
    children = _build_children_map(parent_idx)
    emitted: List[int] = []
    path: List[int] = [0]
    u = 0

    while True:
        # Normalize target dist at current node u
        raw = target_dists[u]
        z_t = sum(v for v in raw.values() if v > 0.0)
        if z_t <= 0.0:
            raise ValueError(f"Zero target mass at node {u}")
        r: Dict[int, float] = {int(k): float(v) / z_t for k, v in raw.items() if v > 0.0}

        accepted_child = -1
        for v in children[u]:
            t = int(tokens[v])
            q_raw = branch_proposals[v]
            if q_raw is None:
                q = {t: 1.0}
            else:
                zq = sum(val for val in q_raw.values() if val > 0.0)
                q = {int(k): float(val) / zq for k, val in q_raw.items() if val > 0.0}
            qt = q.get(t, 0.0)
            rt = r.get(t, 0.0)
            alpha = 1.0 if (qt <= 0.0 and rt > 0.0) else (min(1.0, rt / qt) if qt > 0.0 else 0.0)
            if float(u_accept[v]) < alpha:
                accepted_child = v
                emitted.append(t)
                path.append(v)
                break
            # Rejected: r <- normalize([r - q]+)
            res: Dict[int, float] = {}
            z_res = 0.0
            for tok, rv in r.items():
                diff = rv - q.get(tok, 0.0)
                if diff > 0.0:
                    res[tok] = diff
                    z_res += diff
            if z_res > 0.0:
                inv_z = 1.0 / z_res
                r = {tok: val * inv_z for tok, val in res.items()}
            else:
                break

        if accepted_child >= 0:
            u = accepted_child
            continue

        # All children rejected (or u is leaf): sample bonus token from residual r
        cdf = 0.0
        bonus = next(iter(r.keys()))
        for tok, prob in sorted(r.items()):
            bonus = tok
            cdf += prob
            if float(u_bonus) < cdf:
                break
        emitted.append(bonus)
        return emitted, path


# ===========================================================================
# Reference GDN 3-Slot UB-Stack DFS Recurrence (for CPU verification & parity)
# ===========================================================================
def gdn_tree_recurrence_ref_f32(
    q, k, v, g, beta, init_state, parent_idx, scale: float, round_fp16: bool = True
):
    """Exact reference of the 3-slot UB-stack GDN tree recurrence for 1 request.

    Shapes:
      q, k: [N, Hk, D], v: [N, Hv, D], g, beta: [N, Hv], init_state: [Hv, D, D] (row=v, col=k)
    Returns (out [N, Hv, D], node_states [N, Hv, D, D], peak_stack_depth).
    """
    import numpy as np

    n, hv, d = v.shape
    hk = q.shape[1]
    group = hv // hk
    pidx = [int(p) for p in parent_idx]
    peak = _compute_dfs_stack_peak(pidx)
    if peak > DDTREE_MAX_STACK:
        raise ValueError(f"GDN tree stack peak {peak} exceeds 3-slot UB limit")

    child_count = [0] * n
    last_child = [-1] * n
    for i in range(1, n):
        child_count[pidx[i]] += 1
        last_child[pidx[i]] = i

    out = np.zeros((n, hv, d), dtype=np.float32)
    node_states = np.zeros((n, hv, d, d), dtype=np.float32)

    for h in range(hv):
        kh = h // group
        state = init_state[h].astype(np.float32).copy()
        stack_states: List[np.ndarray] = []
        stack_nodes: List[int] = []
        cur_node = -1

        for s in range(n):
            if s > 0 and pidx[s] != cur_node:
                p = pidx[s]
                assert stack_nodes and stack_nodes[-1] == p
                state = stack_states[-1].copy()
                if s == last_child[p]:
                    stack_states.pop()
                    stack_nodes.pop()

            dec = float(np.exp(np.float32(g[s, h])))
            bt = float(np.float32(beta[s, h]))
            ks = k[s, kh].astype(np.float32)
            qs = q[s, kh].astype(np.float32) * np.float32(scale)
            vs = v[s, h].astype(np.float32)

            state = state * np.float32(dec)
            kv = state @ ks
            delta = (vs - kv) * np.float32(bt)
            state = state + np.outer(delta, ks)
            y = state @ qs
            out[s, h] = y.astype(np.float16).astype(np.float32) if round_fp16 else y
            st_ckpt = state.astype(np.float16).astype(np.float32) if round_fp16 else state.copy()
            node_states[s, h] = st_ckpt

            if child_count[s] > 0:
                state = st_ckpt.copy()
                if child_count[s] >= 2:
                    stack_states.append(state.copy())
                    stack_nodes.append(s)
            cur_node = s

    return out, node_states, peak


def build_tree_mrope_positions(base_pos: int, depths: Sequence[int], is_mrope: bool = False):
    """Per-node RoPE / 3D-MRoPE positions: pos[i] = base_pos + depths[i]."""
    pos_1d = [int(base_pos) + int(d) for d in depths]
    if is_mrope:
        return [list(pos_1d), list(pos_1d), list(pos_1d)]
    return pos_1d


# ===========================================================================
# NPU ctypes Launchers & Runtime Context (QWEN38_DDTREE=1)
# ===========================================================================
import ctypes
import logging
from contextvars import ContextVar

logger = logging.getLogger(__name__)
_ddtree_ctx: ContextVar[Optional["DDTreeStepContext"]] = ContextVar(
    "qwen38_ddtree_step_ctx", default=None
)
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


@dataclass
class DDTreeStepContext:
    """Per-forward-step active DDTree metadata for B=1..N Q<=16 tree verification."""
    tokens: object              # [B, 16] int32 NPU tensor
    parent_idx: object          # [B, 16] int32 NPU tensor
    depths: object              # [B, 16] int32 NPU tensor
    tree_mask: object           # [B, 16, 16] int32 NPU tensor
    tree_mask_bits: object      # [B, 16] uint16 NPU tensor
    init_node_idx: Optional[object] = None   # [B] int32 NPU tensor (prev accepted_leaf)
    conv_rings: Optional[Dict[int, object]] = None  # layer_idx -> (conv_ring, conv_state, cache_indices)
    kv_layers: Optional[Dict[int, object]] = None   # layer_id -> (key_cache, value_cache, block_tables, seq_lens)
    write_interm_ssm: bool = True
    req_slot: int = -1
    spec_ref: Optional[object] = None
    last_accepted_leaf: Optional[object] = None
    last_accepted_path: Optional[object] = None
    last_num_sampled: Optional[object] = None
    base_pos: int = -1


def set_active_ddtree_ctx(ctx: Optional[DDTreeStepContext]):
    return _ddtree_ctx.set(ctx)


def reset_active_ddtree_ctx(token) -> None:
    _ddtree_ctx.reset(token)


def get_active_ddtree_ctx() -> Optional[DDTreeStepContext]:
    return _ddtree_ctx.get()


def _load_cdll(env_key: str, default_path: str = "") -> ctypes.CDLL:
    path = os.environ.get(env_key, "").strip() or default_path
    if not path or not os.path.isabs(path):
        raise ValueError(f"{env_key} must be an absolute path to a compiled .so library")
    lib = _LIB_CACHE.get(path)
    if lib is None:
        lib = ctypes.CDLL(path)
        _LIB_CACHE[path] = lib
    return lib


def _fresh_npu_stream() -> int:
    import torch
    return int(torch.npu.current_stream().npu_stream)


def launch_ddtree_search_npu(
    anchor_toks,
    cand_ids,
    scores,
    inv_temp,
    tokens_out,
    parent_out,
    depths_out,
    cand_col_out,
    tree_mask_out,
    tree_mask_bits_out,
    node_probs_out=None,
    *,
    max_nodes: int = DDTREE_MAX_NODES,
    max_stack: int = DDTREE_MAX_STACK,
    lib_path: str = "",
) -> None:
    lib = _load_cdll("QWEN38_DFLASH2_SAMPLING_LIB", lib_path)
    fn = lib.launch_dflash2_ddtree_search_310p
    fn.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_uint32] * 5
    fn.restype = ctypes.c_int
    batch_size = int(anchor_toks.shape[0])
    num_steps = int(cand_ids.shape[1])
    top_k = int(cand_ids.shape[2])
    rc = fn(
        _fresh_npu_stream(),
        anchor_toks.data_ptr(),
        cand_ids.data_ptr(),
        scores.data_ptr(),
        inv_temp.data_ptr(),
        tokens_out.data_ptr(),
        parent_out.data_ptr(),
        depths_out.data_ptr(),
        cand_col_out.data_ptr(),
        tree_mask_out.data_ptr(),
        tree_mask_bits_out.data_ptr(),
        node_probs_out.data_ptr() if node_probs_out is not None else 0,
        batch_size,
        num_steps,
        top_k,
        int(max_nodes),
        int(max_stack),
    )
    if rc != 0:
        raise RuntimeError(f"launch_dflash2_ddtree_search_310p failed: rc={rc}")


def launch_ddtree_reject_npu(
    target_ids,
    target_probs,
    tree_toks,
    parent_idx,
    u_rand,
    greedy,
    sampled_out,
    num_sampled_out,
    accepted_path_out,
    accepted_leaf_out,
    *,
    draft_prop_ids=None,
    draft_prop_probs=None,
    draft_prop_mask=None,
    sparse_k: int = 0,
    lib_path: str = "",
) -> None:
    lib = _load_cdll("QWEN38_DFLASH2_SAMPLING_LIB", lib_path)
    fn = lib.launch_dflash2_ddtree_reject_310p
    fn.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_uint32] * 5
    fn.restype = ctypes.c_int
    batch_size = int(target_ids.shape[0])
    num_nodes = int(target_ids.shape[1])
    cand_width = int(target_ids.shape[2])
    max_out_stride = int(sampled_out.shape[1])
    rc = fn(
        _fresh_npu_stream(),
        target_ids.data_ptr(),
        target_probs.data_ptr(),
        tree_toks.data_ptr(),
        parent_idx.data_ptr(),
        draft_prop_ids.data_ptr() if draft_prop_ids is not None else 0,
        draft_prop_probs.data_ptr() if draft_prop_probs is not None else 0,
        draft_prop_mask.data_ptr() if draft_prop_mask is not None else 0,
        u_rand.data_ptr(),
        greedy.data_ptr(),
        sampled_out.data_ptr(),
        num_sampled_out.data_ptr(),
        accepted_path_out.data_ptr(),
        accepted_leaf_out.data_ptr(),
        batch_size,
        num_nodes,
        cand_width,
        int(sparse_k),
        max_out_stride,
    )
    if rc != 0:
        raise RuntimeError(f"launch_dflash2_ddtree_reject_310p failed: rc={rc}")


def launch_gdn_tree_npu(
    q, k, v, g, beta, state, cu_seqlens, ssm_state_indices, parent_idx, out,
    *,
    init_node_idx=None,
    valid_tokens=None,
    state_row_width: int = 0,
    write_interm: bool = True,
    scale: float = 0.08838834764831843,
    lib_path: str = "",
) -> None:
    lib = _load_cdll("QWEN38_GDN_ASCENDC_LIB", lib_path)
    fn = lib.launch_gdn_recurrent_decode_tree_fp16
    fn.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_uint32] * 9 + [ctypes.c_float]
    fn.restype = ctypes.c_int
    rc = fn(
        _fresh_npu_stream(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        g.data_ptr(),
        beta.data_ptr(),
        state.data_ptr(),
        cu_seqlens.data_ptr(),
        ssm_state_indices.data_ptr(),
        parent_idx.data_ptr(),
        init_node_idx.data_ptr() if init_node_idx is not None else 0,
        valid_tokens.data_ptr() if valid_tokens is not None else 0,
        out.data_ptr(),
        int(q.shape[0]),
        int(cu_seqlens.shape[0]) - 1,
        int(q.shape[1]),
        int(v.shape[1]),
        int(state.shape[0]),
        int(state_row_width),
        1 if init_node_idx is not None else 0,
        1 if write_interm else 0,
        1 if valid_tokens is not None else 0,
        float(scale),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_recurrent_decode_tree_fp16 failed: rc={rc}")


def launch_split_q16_tree_npu(
    q, key_cache, value_cache, block_table, seq_lens, tree_mask, work, out, zero,
    *,
    lib_path: str = "",
) -> None:
    lib = _load_cdll("QWEN38_SPLIT_KV_LIB", lib_path)
    fn = lib.launch_dense_v4_split_q16_tree
    fn.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_uint32] * 2
    fn.restype = ctypes.c_int
    rc = fn(
        _fresh_npu_stream(),
        q.data_ptr(),
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        tree_mask.data_ptr(),
        work.data_ptr(),
        out.data_ptr(),
        zero.data_ptr(),
        int(key_cache.shape[0]),
        int(block_table.shape[1]),
    )
    if rc != 0:
        raise RuntimeError(f"launch_dense_v4_split_q16_tree failed: rc={rc}")


def launch_v5_mm_q16_npu(
    q, w, ws, xs, out, *, down: bool = False, lib_path: str = ""
) -> None:
    env_key = "QWEN38_V6_DOWN_LIB" if down else "QWEN38_V5_MM_LIB"
    lib = _load_cdll(env_key, lib_path)
    fn = lib.launch_dense_v6_mm_q16 if down else lib.launch_dense_v5_mm_q16
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 3
    fn.restype = ctypes.c_int
    k, n = int(w.shape[0]), int(w.shape[1])
    rc = fn(
        _fresh_npu_stream(),
        q.data_ptr(),
        w.data_ptr(),
        ws.data_ptr(),
        xs.data_ptr(),
        out.data_ptr(),
        k,
        n,
        0,
    )
    if rc != 0:
        raise RuntimeError(f"launch_dense_{'v6' if down else 'v5'}_mm_q16 failed: rc={rc}")


def _patch_dflash2_speculator(mod) -> None:
    """Wrap DFlash2Speculator310P (__init__ + _walk_selector_path_npu) for QWEN38_DDTREE=1."""
    import functools

    cls = getattr(mod, "DFlash2Speculator310P", None)
    if cls is None or getattr(cls, "_qwen38_ddtree_patched", False):
        return
    orig_init = cls.__dict__.get("__init__")
    orig_walk = getattr(cls, "_walk_selector_path_npu", None)
    if not callable(orig_walk):
        return

    if callable(orig_init):
        @functools.wraps(orig_init)
        def _ddtree_init(self, *args, **kwargs):
            vllm_config = args[0] if args else kwargs.get("vllm_config")
            spec_cfg = getattr(vllm_config, "speculative_config", None)
            bridge_15 = (
                ddtree_enabled()
                and spec_cfg is not None
                and int(getattr(spec_cfg, "num_speculative_tokens", 0)) == DDTREE_MAX_NODES - 1
            )
            if bridge_15:
                spec_cfg.num_speculative_tokens = DDTREE_MAX_STEPS
            try:
                orig_init(self, *args, **kwargs)
            finally:
                if bridge_15:
                    spec_cfg.num_speculative_tokens = DDTREE_MAX_NODES - 1
            if bridge_15:
                import torch

                self.ddtree_num_spec_tokens = DDTREE_MAX_NODES - 1
                shape16 = (self.max_slots, DDTREE_MAX_NODES)
                self._slot_cand_ids = torch.zeros(
                    (*shape16, self.K), dtype=torch.int32, device=self.device
                )
                self._slot_draft_probs = torch.zeros(
                    (*shape16, self.K), dtype=torch.float32, device=self.device
                )
                self._slot_draft_tokens = torch.full(
                    shape16, -1, dtype=torch.int32, device=self.device
                )
                self._slot_is_prob = torch.zeros(
                    shape16, dtype=torch.int32, device=self.device
                )

        cls.__init__ = _ddtree_init

    @functools.wraps(orig_walk)
    def _ddtree_walk(self, cand_ids, scores, idx_mapping_np, sampler, chunked):
        if not ddtree_enabled():
            return orig_walk(self, cand_ids, scores, idx_mapping_np, sampler, chunked)
        import numpy as np
        import torch

        B, S, K = int(cand_ids.shape[0]), int(cand_ids.shape[1]), int(cand_ids.shape[2])
        if B != 1 or S != DDTREE_MAX_STEPS or K > DDTREE_K or bool(chunked[0]):
            return orig_walk(self, cand_ids, scores, idx_mapping_np, sampler, chunked)

        req_slot = int(idx_mapping_np[0])
        q_ids_buf = getattr(self, "_q_ids_buf", None)
        if q_ids_buf is not None:
            anchor_toks = q_ids_buf[:1, 0].to(torch.int32).contiguous()
        else:
            anchor_toks = torch.zeros((1,), dtype=torch.int32, device=cand_ids.device)

        if sampler is not None and getattr(self, "enable_prob_draft", False):
            temp = float(sampler._temperature_np[req_slot])
            inv_t_val = (1.0 / temp) if temp >= 1e-5 else 1.0
            is_prob_val = 1 if temp >= 1e-5 else 0
        else:
            inv_t_val = 1.0
            is_prob_val = 0

        dev = cand_ids.device
        inv_temp_t = torch.tensor([inv_t_val], dtype=torch.float32, device=dev)
        toks_out = torch.empty((1, DDTREE_MAX_NODES), dtype=torch.int32, device=dev)
        par_out = torch.empty((1, DDTREE_MAX_NODES), dtype=torch.int32, device=dev)
        dep_out = torch.empty((1, DDTREE_MAX_NODES), dtype=torch.int32, device=dev)
        col_out = torch.empty((1, DDTREE_MAX_NODES), dtype=torch.int32, device=dev)
        mask_out = torch.empty(
            (1, DDTREE_MAX_NODES, DDTREE_MAX_NODES), dtype=torch.int32, device=dev
        )
        bits_out = torch.empty((1, DDTREE_MAX_NODES), dtype=torch.uint16, device=dev)
        nprobs_out = torch.empty((1, DDTREE_MAX_NODES, K), dtype=torch.float32, device=dev)

        lib_path = os.environ.get("QWEN38_DFLASH2_SAMPLING_LIB", "").strip()
        if dev.type == "npu" and lib_path and os.path.isabs(lib_path):
            launch_ddtree_search_npu(
                anchor_toks, cand_ids.contiguous(), scores.contiguous(), inv_temp_t,
                toks_out, par_out, dep_out, col_out, mask_out, bits_out, nprobs_out,
                lib_path=lib_path,
            )
        else:
            plan = build_ddtree_best_first(
                int(anchor_toks[0].item()),
                cand_ids[0].detach().cpu().tolist(),
                scores[0].detach().cpu().tolist(),
                inv_temp=inv_t_val,
            )
            toks_out[0].copy_(torch.tensor(plan.tokens, dtype=torch.int32, device=dev))
            par_out[0].copy_(torch.tensor(plan.parent_idx, dtype=torch.int32, device=dev))
            dep_out[0].copy_(torch.tensor(plan.depths, dtype=torch.int32, device=dev))
            col_out[0].copy_(torch.tensor(plan.cand_col, dtype=torch.int32, device=dev))
            mask_out[0].copy_(torch.tensor(plan.tree_mask, dtype=torch.int32, device=dev))
            bits_out[0].copy_(torch.tensor(plan.tree_mask_bits, dtype=torch.uint16, device=dev))
            nprobs_out.zero_()

        plans = getattr(self, "_ddtree_plans", None)
        if plans is None:
            plans = {}
            self._ddtree_plans = plans
        prev_leaves = getattr(self, "_ddtree_prev_leaf", None)
        if prev_leaves is None:
            prev_leaves = {}
            self._ddtree_prev_leaf = prev_leaves

        plans[req_slot] = DDTreeStepContext(
            tokens=toks_out,
            parent_idx=par_out,
            depths=dep_out,
            tree_mask=mask_out,
            tree_mask_bits=bits_out,
            init_node_idx=prev_leaves.get(req_slot),
            conv_rings={},
            kv_layers={},
            write_interm_ssm=True,
            req_slot=req_slot,
            spec_ref=self,
        )

        # Emit 15 draft tokens (or 7 primary DFS tokens if runner expects S=7)
        num_spec = int(
            getattr(self, "ddtree_num_spec_tokens", getattr(self, "num_speculative_tokens", S))
        )
        if num_spec == DDTREE_MAX_NODES - 1:
            dt_out = toks_out[:, 1:DDTREE_MAX_NODES].contiguous()
            dp_out = nprobs_out[:, 1:DDTREE_MAX_NODES, :].contiguous()
        else:
            dt_out = toks_out[:, 1 : 1 + S].contiguous()
            dp_out = nprobs_out[:, 1 : 1 + S, :].contiguous()
        ip_out = torch.tensor([is_prob_val], dtype=torch.int32, device=dev)
        return dt_out, dp_out, ip_out

    cls._walk_selector_path_npu = _ddtree_walk

    orig_store = getattr(cls, "_store_sparse_draft_probs", None)
    if callable(orig_store):
        @functools.wraps(orig_store)
        def _ddtree_store_sparse_draft_probs(
            self, indices, cand_ids, draft_probs, draft_tokens, is_prob
        ):
            slot_w = int(self._slot_cand_ids.shape[1])
            if not ddtree_enabled() or slot_w == self.block_size:
                return orig_store(self, indices, cand_ids, draft_probs, draft_tokens, is_prob)
            from torch.nn.functional import pad

            c_pad = max(0, slot_w - int(cand_ids.shape[1]))
            p_pad = max(0, slot_w - int(draft_probs.shape[1]))
            t_w = int(draft_tokens.shape[1])
            t_pad = max(0, slot_w - t_w)
            c_src = pad(cand_ids, (0, 0, 0, c_pad)) if c_pad else cand_ids[:, :slot_w, :]
            p_src = pad(draft_probs, (0, 0, 0, p_pad)) if p_pad else draft_probs[:, :slot_w, :]
            t_src = pad(draft_tokens, (0, t_pad), value=-1) if t_pad else draft_tokens[:, :slot_w]
            valid = is_prob[:, None].expand(-1, min(t_w, slot_w))
            v_pad = max(0, slot_w - int(valid.shape[1]))
            v_src = pad(valid, (0, v_pad)) if v_pad else valid
            self._slot_cand_ids.index_copy_(0, indices, c_src.contiguous())
            self._slot_draft_probs.index_copy_(0, indices, p_src.contiguous())
            self._slot_draft_tokens.index_copy_(0, indices, t_src.contiguous())
            self._slot_is_prob.index_copy_(0, indices, v_src.contiguous())

        cls._store_sparse_draft_probs = _ddtree_store_sparse_draft_probs

    orig_propose = getattr(cls, "propose", None)
    if callable(orig_propose):
        @functools.wraps(orig_propose)
        def _ddtree_propose(
            self,
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            *args,
            **kwargs,
        ):
            if not ddtree_enabled():
                return orig_propose(
                    self, input_batch, attn_metadata, slot_mappings,
                    last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                    *args, **kwargs,
                )
            verified_map = (
                None
                if kwargs.get("dummy_run", False)
                else getattr(self, "_ddtree_last_verified", None)
            )
            num_reqs = int(getattr(input_batch, "num_reqs", 0))
            if (
                verified_map
                and num_reqs == 1
                and int(getattr(input_batch, "num_tokens", 0)) == DDTREE_MAX_NODES
            ):
                req_slot = int(input_batch.idx_mapping_np[0])
                vctx = verified_map.pop(req_slot, None)
                if (
                    vctx is not None
                    and vctx.last_accepted_path is not None
                    and vctx.last_num_sampled is not None
                ):
                    import numpy as np
                    import torch

                    ns = max(1, min(DDTREE_MAX_STEPS + 1, int(vctx.last_num_sampled.reshape(-1)[0].item())))
                    dev = vctx.last_accepted_path.device
                    acc_path = vctx.last_accepted_path.reshape(-1)[:ns].to(torch.int64)
                    # Gather aux_hidden_states & last_hidden_states along winning tree path
                    if aux_hidden_states is not None:
                        aux_hidden_states = [h.index_select(0, acc_path) for h in aux_hidden_states]
                    if last_hidden_states is not None:
                        last_hidden_states = last_hidden_states.index_select(0, acc_path)
                    pos = input_batch.positions
                    pos_1d = pos[0, :DDTREE_MAX_NODES] if pos.ndim == 2 else pos[:DDTREE_MAX_NODES]
                    gathered_pos = pos_1d.index_select(0, acc_path)
                    base_pos = (
                        vctx.base_pos
                        if vctx.base_pos >= 0
                        else int(pos_1d[0].item())
                    )

                    class _TreeBatchProxy:
                        def __init__(self, orig):
                            self._orig = orig
                            self.num_tokens = ns
                            self.positions = gathered_pos
                            self.query_start_loc_np = np.array([0, ns], dtype=np.int32)
                            self.query_start_loc = torch.tensor([0, ns], dtype=torch.int32, device=dev)
                            self.seq_lens_np = np.array([base_pos + ns], dtype=np.int32)

                        def __getattr__(self, name):
                            return getattr(self._orig, name)

                    input_batch = _TreeBatchProxy(input_batch)
                    num_rejected = torch.zeros_like(num_rejected)

            out = orig_propose(
                self, input_batch, attn_metadata, slot_mappings,
                last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                *args, **kwargs,
            )
            target_spec = int(getattr(self, "ddtree_num_spec_tokens", 0))
            if (
                ddtree_enabled()
                and target_spec > 0
                and hasattr(out, "ndim")
                and out.ndim == 2
                and int(out.shape[1]) < target_spec
            ):
                from torch.nn.functional import pad
                out = pad(out, (0, target_spec - int(out.shape[1])), value=0)
            return out

        cls.propose = _ddtree_propose

    cls._qwen38_ddtree_patched = True
    logger.info("[DDTree] Patched DFlash2Speculator310P (__init__, _walk_selector_path_npu, propose)")


def apply_tree_positions_inplace(positions, depths) -> None:
    """Set per-node RoPE / 3D-MRoPE positions[i] = base_pos + depths[i] (32B-aligned 1D DMA)."""
    n = int(depths.shape[-1])
    d_flat = depths.reshape(-1)[:n].to(positions.dtype)
    if positions.ndim == 2 and int(positions.shape[0]) == 3 and int(positions.shape[1]) >= n:
        for axis in range(3):
            base = positions[axis, 0:1].clone()
            positions[axis, :n].copy_(base + d_flat)
    elif positions.ndim == 1 and int(positions.shape[0]) >= n:
        base = positions[0:1].clone()
        positions[:n].copy_(base + d_flat)


def compact_nz64_kv_branch(
    key_cache,
    value_cache,
    block_table_1d,
    seq_len: int,
    accepted_path: Sequence[int],
    *,
    num_tree_nodes: int = DDTREE_MAX_NODES,
) -> int:
    """Compact winning tree branch K/V slots into contiguous logical positions.

    During Q=16 target forward, reshape_and_cache writes all 16 tree nodes into
    logical positions `base_pos + 0 .. base_pos + 15` (where `base_pos = seq_len - 16`).
    If a non-primary sibling branch wins (`accepted_path[d] != d`, where DFS
    pre-order guarantees `d < accepted_path[d]`), copies each winning slot
    `base_pos + accepted_path[d]` into `base_pos + d` in topological order
    `d = 1 .. len(accepted_path) - 1`.

    Uses 1D flat `index_select` + `index_copy_` over 32B-aligned `[*, 16]` FP16
    NZ64 rows (`[num_blocks, 16, 64, 16]`), avoiding 2D fancy indexing.
    Returns the number of compacted token positions.
    """
    import torch

    base_pos = int(seq_len) - int(num_tree_nodes)
    if base_pos < 0 or len(accepted_path) <= 1:
        return 0

    moves: List[Tuple[int, int]] = []
    for d in range(1, len(accepted_path)):
        node_idx = int(accepted_path[d])
        if node_idx < 0:
            break
        if node_idx < d:
            raise ValueError(
                f"Non-DFS accepted_path violates d <= accepted_path[d]: d={d}, node={node_idx}"
            )
        if node_idx != d:
            moves.append((base_pos + d, base_pos + node_idx))
    if not moves:
        return 0

    bt_cpu = (
        block_table_1d.detach().cpu().tolist()
        if hasattr(block_table_1d, "detach")
        else list(block_table_1d)
    )
    dev = key_cache.device
    if key_cache.ndim == 4 and tuple(key_cache.shape[1:]) == (16, 64, 16):
        src_flat: List[int] = []
        dst_flat: List[int] = []
        for dst_pos, src_pos in moves:
            dst_blk = int(bt_cpu[dst_pos // 64])
            dst_off = dst_pos % 64
            src_blk = int(bt_cpu[src_pos // 64])
            src_off = src_pos % 64
            for f in range(16):
                dst_flat.append((dst_blk * 16 + f) * 64 + dst_off)
                src_flat.append((src_blk * 16 + f) * 64 + src_off)
        src_idx = torch.tensor(src_flat, dtype=torch.int64, device=dev)
        dst_idx = torch.tensor(dst_flat, dtype=torch.int64, device=dev)
        k_flat = key_cache.view(-1, 16)
        v_flat = value_cache.view(-1, 16)
        # Read all source rows first so overlapping multi-hop moves are exact.
        k_src = k_flat.index_select(0, src_idx)
        v_src = v_flat.index_select(0, src_idx)
        k_flat.index_copy_(0, dst_idx, k_src)
        v_flat.index_copy_(0, dst_idx, v_src)
        return len(moves)

    raise ValueError(f"Unsupported KV cache shape for NZ64 compaction: {tuple(key_cache.shape)}")


def commit_tree_kv_caches(ctx: DDTreeStepContext, accepted_path_tensor, num_sampled_tensor) -> int:
    """Compact NZ64 KV caches across all recorded Full-Attn layers for the winning branch."""
    if not ctx.kv_layers:
        return 0
    ns = int(num_sampled_tensor.reshape(-1)[0].item())
    if ns <= 1:
        return 0
    path_raw = accepted_path_tensor.reshape(-1)[:ns].detach().cpu().tolist()
    path = [int(x) for x in path_raw if int(x) >= 0]
    if len(path) <= 1 or all(path[d] == d for d in range(len(path))):
        return 0
    total_moved = 0
    for _layer_id, (k_cache, v_cache, block_tables, seq_lens) in ctx.kv_layers.items():
        if k_cache is None or v_cache is None or block_tables is None or seq_lens is None:
            continue
        bt_1d = block_tables[0] if block_tables.ndim >= 2 else block_tables
        seq_len = int(seq_lens.reshape(-1)[0].item())
        total_moved += compact_nz64_kv_branch(k_cache, v_cache, bt_1d, seq_len, path)
    return total_moved


def commit_tree_conv_states(
    ctx: DDTreeStepContext, accepted_leaf, cache_indices=None, *, pad_slot_id: int = -1
) -> None:
    """Commit winning leaf's 3-row conv ancestor history across all GDN layers."""
    if not ctx.conv_rings:
        return
    lib_path = os.environ.get("QWEN38_GDN_ASCENDC_LIB", "").strip()
    for _layer_key, entry in ctx.conv_rings.items():
        if len(entry) == 3:
            conv_ring, conv_state, layer_cache_idx = entry
        else:
            conv_ring, conv_state = entry
            layer_cache_idx = cache_indices
        if conv_ring is None or conv_state is None or layer_cache_idx is None:
            continue
        if conv_ring.device.type == "npu" and lib_path and os.path.isabs(lib_path):
            launch_gdn_conv1d_commit_tree_npu(
                conv_ring, conv_state, layer_cache_idx, ctx.parent_idx, accepted_leaf,
                pad_slot_id=pad_slot_id, lib_path=lib_path,
            )


def _deterministic_tp_u_rand(step_counter: int, req_slot: int, device):
    """Rank-invariant deterministic uniform [1, 17] FP32 tensor across all TP ranks."""
    import torch

    gen = torch.Generator(device="cpu")
    seed = (0x512DD7 + int(step_counter) * 1000003 + max(0, int(req_slot)) * 97) & 0x7FFFFFFF
    gen.manual_seed(seed)
    u_cpu = torch.rand((1, DDTREE_MAX_NODES + 1), generator=gen, dtype=torch.float32)
    return u_cpu.to(device=device) if device.type != "cpu" else u_cpu


def _gather_tp_global_topk(logits_f32, vocab_start: int, cand_w: int, tp_group=None):
    """Compute global top-K (vals, global_ids) identical across all TP ranks."""
    import torch

    k_loc = min(int(logits_f32.shape[-1]), int(cand_w))
    loc_vals, loc_idx = torch.topk(logits_f32, k=k_loc, dim=-1)
    loc_gids = (loc_idx + int(vocab_start)).to(torch.int32)
    if tp_group is not None and int(getattr(tp_group, "world_size", 1)) > 1:
        ws = int(tp_group.world_size)
        g_vals = tp_group.all_gather(loc_vals.contiguous(), dim=-1)
        g_ids = tp_group.all_gather(loc_gids.contiguous(), dim=-1)
        k_eff = min(int(cand_w), int(g_vals.shape[-1]), ws * k_loc)
        top_vals, pick = torch.topk(g_vals, k=k_eff, dim=-1)
        top_ids = g_ids.gather(-1, pick)
        return top_vals, top_ids
    return loc_vals, loc_gids


def _ddtree_verify_and_commit(
    ctx: DDTreeStepContext,
    logits,
    *,
    vocab_start: int = 0,
    tp_group=None,
    temp: float = 0.0,
    top_k: int = 0,
    max_spec: int = DDTREE_MAX_NODES - 1,
    step_counter: int = 0,
    req_slot: int = -1,
):
    """Run TP-lockstep DDTree residual rejection + GDN conv & NZ64 KV commits."""
    import torch

    dev = logits.device
    is_greedy = float(temp) < 1e-5
    cand_w = 64 if (top_k <= 0 or top_k > 64) else int(top_k)
    logits_f32 = logits.to(torch.float32)
    top_vals, top_ids = _gather_tp_global_topk(logits_f32, vocab_start, cand_w, tp_group=tp_group)
    eff_w = int(top_ids.shape[-1])
    if not is_greedy:
        top_vals = top_vals / float(temp)
    top_probs = torch.softmax(top_vals, dim=-1).unsqueeze(0).contiguous()
    top_ids_i32 = top_ids.to(torch.int32).unsqueeze(0).contiguous()

    max_out = max(int(max_spec) + 1, DDTREE_MAX_NODES)
    sampled_out = torch.full((1, max_out), -1, dtype=torch.int32, device=dev)
    num_sampled_out = torch.zeros((1,), dtype=torch.int32, device=dev)
    acc_path_out = torch.full((1, max_out), -1, dtype=torch.int32, device=dev)
    acc_leaf_out = torch.zeros((1,), dtype=torch.int32, device=dev)

    u_rand = _deterministic_tp_u_rand(step_counter, req_slot, dev)
    lib_path = os.environ.get("QWEN38_DFLASH2_SAMPLING_LIB", "").strip()
    if dev.type == "npu" and lib_path and os.path.isabs(lib_path):
        greedy_t = torch.tensor([1 if is_greedy else 0], dtype=torch.int32, device=dev)
        launch_ddtree_reject_npu(
            top_ids_i32, top_probs, ctx.tokens, ctx.parent_idx, u_rand, greedy_t,
            sampled_out, num_sampled_out, acc_path_out, acc_leaf_out,
            lib_path=lib_path,
        )
    else:
        toks_l = ctx.tokens[0].detach().cpu().tolist()
        par_l = ctx.parent_idx[0].detach().cpu().tolist()
        ids_np = top_ids_i32[0].detach().cpu().tolist()
        pr_np = top_probs[0].detach().cpu().tolist()
        if is_greedy:
            tdists = [{int(ids_np[u][0]): 1.0} for u in range(DDTREE_MAX_NODES)]
            u_acc, u_bon = [0.5] * DDTREE_MAX_NODES, 0.5
        else:
            tdists = [
                {int(ids_np[u][j]): float(pr_np[u][j]) for j in range(eff_w)}
                for u in range(DDTREE_MAX_NODES)
            ]
            u_vec = u_rand[0].detach().cpu().tolist()
            u_acc, u_bon = u_vec[:DDTREE_MAX_NODES], float(u_vec[DDTREE_MAX_NODES])
        emitted, path = tree_residual_verify(
            toks_l, par_l, tdists, [None] * DDTREE_MAX_NODES, u_acc, u_bon
        )
        ns = min(len(emitted), max_out)
        sampled_out[0, :ns].copy_(torch.tensor(emitted[:ns], dtype=torch.int32, device=dev))
        num_sampled_out[0] = ns
        np_len = min(len(path), max_out)
        acc_path_out[0, :np_len].copy_(torch.tensor(path[:np_len], dtype=torch.int32, device=dev))
        acc_leaf_out[0] = int(path[-1])

    commit_tree_conv_states(ctx, acc_leaf_out)
    commit_tree_kv_caches(ctx, acc_path_out, num_sampled_out)
    ctx.last_accepted_leaf = acc_leaf_out
    ctx.last_accepted_path = acc_path_out
    ctx.last_num_sampled = num_sampled_out
    if ctx.spec_ref is not None and req_slot >= 0:
        prev_leaves = getattr(ctx.spec_ref, "_ddtree_prev_leaf", None)
        if prev_leaves is not None:
            prev_leaves[req_slot] = acc_leaf_out
        last_ver = getattr(ctx.spec_ref, "_ddtree_last_verified", None)
        if last_ver is None:
            last_ver = {}
            ctx.spec_ref._ddtree_last_verified = last_ver
        last_ver[req_slot] = ctx

    # Exact vLLM contract: num_scheduled_tokens == 16, so num_rejected = 16 - num_sampled!
    num_rejected_out = (DDTREE_MAX_NODES - num_sampled_out).to(torch.int32)
    return sampled_out, num_sampled_out, num_rejected_out


def _resolve_lm_head_and_logits_proc(model):
    """Resolve (logits_processor, lm_head) on plain LM or Qwen3_5ForConditionalGeneration."""
    for cand in (model, getattr(model, "language_model", None)):
        if cand is None:
            continue
        lp = getattr(cand, "logits_processor", None)
        lh = getattr(cand, "lm_head", None)
        if lp is not None and lh is not None:
            return lp, lh
    return None


def _ensure_ddtree_sample_outermost(cls) -> None:
    """Guarantee `_ddtree_sample` sits outside `sampling_27b_310p` / `runtime_27b_310p`."""
    import functools

    cur_sample = getattr(cls, "sample", None)
    if not callable(cur_sample) or getattr(cur_sample, "_ddtree_self_id", None) == id(cur_sample):
        return
    orig_sample = cur_sample

    @functools.wraps(orig_sample)
    def _ddtree_sample(self, hidden_states, input_batch, grammar_output=None, *args, **kwargs):
        ctx = get_active_ddtree_ctx()
        if ctx is None:
            ctx = getattr(self, "_ddtree_pending_ctx", None)
        self._ddtree_pending_ctx = None
        rs = getattr(self, "rejection_sampler", None)
        if (
            ctx is None
            or not ddtree_enabled()
            or rs is None
            or int(getattr(input_batch, "num_reqs", 0)) != 1
            or int(getattr(input_batch, "num_draft_tokens", 0)) != DDTREE_MAX_NODES - 1
        ):
            return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)

        import torch

        sel_h = hidden_states[input_batch.logits_indices]
        if int(sel_h.shape[0]) != DDTREE_MAX_NODES:
            return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)

        resolved = _resolve_lm_head_and_logits_proc(self.model)
        if resolved is None:
            return orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)
        logits_proc, lm_head = resolved
        local_logits = logits_proc(lm_head, sel_h, skip_gather=True)
        shard = getattr(lm_head, "shard_indices", None)
        vocab_start = int(shard.org_vocab_start_index) if shard is not None else 0
        if shard is not None:
            num_valid = max(0, int(shard.org_vocab_end_index) - vocab_start)
            if num_valid < int(local_logits.shape[-1]):
                local_logits = local_logits[..., :num_valid]
        tp_group = None
        try:
            from vllm.distributed import get_tp_group
            tp_group = get_tp_group()
        except Exception:
            tp_group = None

        idx_map = getattr(input_batch, "idx_mapping_np", None)
        req_slot = int(idx_map[0]) if (idx_map is not None and len(idx_map) > 0) else ctx.req_slot
        sampler = getattr(self, "sampler", None)
        temp = float(sampler._temperature_np[req_slot]) if (sampler is not None and hasattr(sampler, "_temperature_np") and req_slot >= 0) else 0.0
        top_k = int(sampler._top_k_np[req_slot]) if (sampler is not None and hasattr(sampler, "_top_k_np") and req_slot >= 0) else 0
        step_cnt = int(getattr(self, "_ddtree_rng_step", 0)) + 1
        self._ddtree_rng_step = step_cnt
        max_spec = int(getattr(rs, "num_speculative_steps", DDTREE_MAX_NODES - 1))

        sampled, num_sampled, num_rejected = _ddtree_verify_and_commit(
            ctx, local_logits, vocab_start=vocab_start, tp_group=tp_group,
            temp=temp, top_k=top_k, max_spec=max_spec,
            step_counter=step_cnt, req_slot=req_slot,
        )

        # Populate RejectionSampler packed D2H buffers matching runtime_27b_310p contract
        if hasattr(rs, "_packed_dev") and hasattr(rs, "_packed_cpu"):
            packed_vec = torch.cat((sampled.reshape(-1), num_sampled, num_rejected), dim=0)
            plen = int(packed_vec.numel())
            rs._packed_dev[:plen].copy_(packed_vec)
            rs._packed_cpu[:plen].copy_(rs._packed_dev[:plen], non_blocking=True)
            if hasattr(rs, "_copy_event") and rs._copy_event is not None:
                rs._copy_event.record()
            rs._copy_pending = True
            rs._pending_num_reqs = 1
            if hasattr(rs, "sampled_tokens_cpu"):
                self._sampled_tokens_cpu = rs.sampled_tokens_cpu[:1]
            if hasattr(rs, "num_sampled_cpu"):
                self._num_sampled_cpu = rs.num_sampled_cpu[:1]
            if hasattr(rs, "num_rejected_cpu"):
                self._num_rejected_cpu = rs.num_rejected_cpu[:1]

        try:
            from vllm.v1.worker.gpu.sample.output import SamplerOutput
            out_obj = SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )
        except Exception:
            import types
            out_obj = types.SimpleNamespace(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )
        return out_obj, num_sampled, num_rejected

    _ddtree_sample._ddtree_self_id = id(_ddtree_sample)
    cls.sample = _ddtree_sample


def _patch_model_runner_ddtree(mod) -> None:
    """Wrap NPUModelRunner310V2 (execute_model, prepare_inputs, sample) for QWEN38_DDTREE=1."""
    import functools

    cls = getattr(mod, "NPUModelRunner310V2", None)
    if cls is None:
        return
    if getattr(cls, "_qwen38_ddtree_runner_patched", False):
        _ensure_ddtree_sample_outermost(cls)
        return
    orig_exec = getattr(cls, "execute_model", None)
    if not callable(orig_exec):
        return

    # 1. Post-prepare_inputs hook: overwrite linear positions with tree depths AFTER prepare_inputs
    for prep_name in ("_prepare_inputs_310p", "prepare_inputs"):
        orig_prep = getattr(cls, prep_name, None)
        if not callable(orig_prep):
            continue

        @functools.wraps(orig_prep)
        def _ddtree_prepare(self, *args, _orig=orig_prep, **kwargs):
            res = _orig(self, *args, **kwargs)
            ctx = get_active_ddtree_ctx()
            if ctx is not None and ddtree_enabled():
                ib = res[0] if isinstance(res, tuple) and res else res
                ib_pos = getattr(ib, "positions", None)
                if ib_pos is not None:
                    p0 = ib_pos[0, 0] if ib_pos.ndim == 2 else ib_pos[0]
                    ctx.base_pos = int(p0.item())
                    apply_tree_positions_inplace(ib_pos, ctx.depths)
                buf_pos = getattr(getattr(self, "input_buffers", None), "positions", None)
                if buf_pos is not None and buf_pos is not ib_pos:
                    if ctx.base_pos < 0:
                        p0 = buf_pos[0, 0] if buf_pos.ndim == 2 else buf_pos[0]
                        ctx.base_pos = int(p0.item())
                    apply_tree_positions_inplace(buf_pos, ctx.depths)
            return res

        setattr(cls, prep_name, _ddtree_prepare)

    # 2. Wrap NPUModelRunner310V2.sample outermost (and re-assert inside execute_model!)
    _ensure_ddtree_sample_outermost(cls)

    # Ensure separate sample_tokens() RPC clears any unconsumed _ddtree_pending_ctx
    orig_sample_tokens = getattr(cls, "sample_tokens", None)
    if callable(orig_sample_tokens):
        @functools.wraps(orig_sample_tokens)
        def _ddtree_sample_tokens(self, *args, **kwargs):
            try:
                return orig_sample_tokens(self, *args, **kwargs)
            finally:
                self._ddtree_pending_ctx = None

        cls.sample_tokens = _ddtree_sample_tokens

    @functools.wraps(orig_exec)
    def _ddtree_execute_model(self, scheduler_output, *args, **kwargs):
        self._ddtree_pending_ctx = None
        if not ddtree_enabled():
            return orig_exec(self, scheduler_output, *args, **kwargs)
        # Re-assert outermost sample hook if sampling_27b_310p wrapped cls.sample later via sys.meta_path[0]
        _ensure_ddtree_sample_outermost(type(self))
        spec = getattr(self, "speculator", None)
        plans = getattr(spec, "_ddtree_plans", None) if spec is not None else None
        if not plans:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        req_states = getattr(self, "req_states", None)
        sched_map = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        if len(sched_map) != 1 or req_states is None:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        rid, n_sched = next(iter(sched_map.items()))
        if int(n_sched) != DDTREE_MAX_NODES:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        req_to_idx = getattr(req_states, "req_id_to_index", None) or {}
        req_slot = req_to_idx.get(rid)
        ctx = plans.get(req_slot) if req_slot is not None else None
        if ctx is None:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        ctx.conv_rings = {}
        ctx.kv_layers = {}
        ctx.base_pos = -1
        # Keep ctx pending across the separate vLLM V1 MRv2 execute_model -> sample_tokens RPC!
        self._ddtree_pending_ctx = ctx
        tok = set_active_ddtree_ctx(ctx)
        try:
            if not (hasattr(cls, "_prepare_inputs_310p") or hasattr(cls, "prepare_inputs")):
                positions = getattr(getattr(self, "input_buffers", None), "positions", None)
                if positions is not None:
                    p0 = positions[0, 0] if positions.ndim == 2 else positions[0]
                    ctx.base_pos = int(p0.item())
                    apply_tree_positions_inplace(positions, ctx.depths)
            return orig_exec(self, scheduler_output, *args, **kwargs)
        except Exception:
            self._ddtree_pending_ctx = None
            raise
        finally:
            reset_active_ddtree_ctx(tok)

    cls.execute_model = _ddtree_execute_model
    cls._qwen38_ddtree_runner_patched = True
    logger.info("[DDTree] Patched NPUModelRunner310V2 (execute_model, prepare_inputs, sample)")


def _patch_gdn_ddtree(mod) -> None:
    """Wrap gdn_ascendc_27b decode helpers to route Q<=16 DDTree steps to 3-slot UB stack."""
    import functools

    if getattr(mod, "_qwen38_ddtree_gdn_patched", False):
        return
    orig_conv = getattr(mod, "gdn_conv1d_prep_decode", None)
    orig_rec = getattr(mod, "gdn_recurrent_decode_strided", None)

    if callable(orig_conv):
        @functools.wraps(orig_conv)
        def _ddtree_conv(
            mixed_qkv, ba, conv_w_t, conv_bias, conv_state, neg_exp_a, dt_bias,
            query_start_loc, cache_indices, *args, **kwargs,
        ):
            ctx = get_active_ddtree_ctx()
            if (
                ctx is None
                or not ddtree_enabled()
                or int(mixed_qkv.shape[0]) > DDTREE_MAX_NODES
                or mixed_qkv.device.type != "npu"
            ):
                return orig_conv(
                    mixed_qkv, ba, conv_w_t, conv_bias, conv_state, neg_exp_a, dt_bias,
                    query_start_loc, cache_indices, *args, **kwargs,
                )
            import torch

            num_toks = int(mixed_qkv.shape[0])
            num_reqs = int(query_start_loc.shape[0]) - 1
            num_k_heads = int(kwargs.get("num_k_heads", 4))
            num_v_heads = int(kwargs.get("num_v_heads", 12))
            head_dim = int(kwargs.get("head_dim", 128))
            conv_dim = int(conv_state.shape[2])
            dev = mixed_qkv.device
            q_out = torch.empty((num_toks, num_k_heads, head_dim), dtype=torch.float16, device=dev)
            k_out = torch.empty((num_toks, num_k_heads, head_dim), dtype=torch.float16, device=dev)
            v_out = torch.empty((num_toks, num_v_heads, head_dim), dtype=torch.float16, device=dev)
            g_out = torch.empty((num_toks, num_v_heads), dtype=torch.float32, device=dev)
            beta_out = torch.empty((num_toks, num_v_heads), dtype=torch.float16, device=dev)
            conv_ring = torch.empty((num_reqs, 3 + DDTREE_MAX_NODES, conv_dim), dtype=torch.float16, device=dev)
            launch_gdn_conv1d_prep_tree_npu(
                mixed_qkv, ba, conv_w_t, conv_bias, conv_state, conv_ring,
                neg_exp_a, dt_bias, query_start_loc, cache_indices,
                ctx.parent_idx, None, q_out, k_out, v_out, g_out, beta_out,
                num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_dim=head_dim,
                pad_slot_id=int(kwargs.get("pad_slot_id", -1)),
            )
            if ctx.conv_rings is not None:
                ctx.conv_rings[id(conv_state)] = (conv_ring, conv_state, cache_indices)
            return q_out, k_out, v_out, g_out, beta_out

        mod.gdn_conv1d_prep_decode = _ddtree_conv

    if callable(orig_rec):
        @functools.wraps(orig_rec)
        def _ddtree_rec(
            q, k, v, g, beta, state, cu_seqlens, ssm_state_indices, *args, **kwargs
        ):
            ctx = get_active_ddtree_ctx()
            if (
                ctx is None
                or not ddtree_enabled()
                or int(q.shape[0]) > DDTREE_MAX_NODES
                or q.device.type != "npu"
            ):
                return orig_rec(
                    q, k, v, g, beta, state, cu_seqlens, ssm_state_indices, *args, **kwargs
                )
            import torch

            out = kwargs.get("out")
            if out is None:
                out = torch.empty_like(v)
            state_row_width = int(ssm_state_indices.shape[1]) if ssm_state_indices.ndim == 2 else 0
            launch_gdn_tree_npu(
                q, k, v, g, beta, state, cu_seqlens, ssm_state_indices,
                ctx.parent_idx, out,
                init_node_idx=ctx.init_node_idx,
                valid_tokens=kwargs.get("valid_tokens"),
                state_row_width=state_row_width,
                write_interm=ctx.write_interm_ssm,
                scale=float(kwargs.get("scale", 128.0 ** -0.5)),
            )
            return out

        mod.gdn_recurrent_decode_strided = _ddtree_rec

    mod._qwen38_ddtree_gdn_patched = True
    logger.info("[DDTree] Patched gdn_ascendc_27b tree conv1d & 3-slot UB stack recurrence")


def _patch_split_attn_ddtree(mod) -> None:
    """Wrap AscendAttentionBackendImpl310 post-reshape_and_cache path for Q=16 tree mask."""
    import functools

    cls = getattr(mod, "AscendAttentionBackendImpl310", None)
    if cls is None or getattr(cls, "_qwen38_ddtree_attn_patched", False):
        return

    def _run_ddtree_split(self, query, kv_cache, attn_metadata, output):
        ctx = get_active_ddtree_ctx()
        if (
            ctx is None
            or not ddtree_enabled()
            or query is None
            or int(query.shape[0]) != DDTREE_MAX_NODES
            or query.device.type != "npu"
        ):
            return False
        k_cache = getattr(self, "key_cache", None)
        v_cache = getattr(self, "value_cache", None)
        if (k_cache is None or v_cache is None) and isinstance(kv_cache, (tuple, list)) and len(kv_cache) >= 2:
            k_cache, v_cache = kv_cache[0], kv_cache[1]
        if k_cache is None or v_cache is None:
            return False

        import torch

        scratch = getattr(self, "_ddtree_split_work", None)
        if scratch is None or scratch.device != query.device:
            scratch = torch.empty((8, 2 * 48 * 258), dtype=torch.float32, device=query.device)
            self._ddtree_split_work = scratch
        zero = getattr(self, "_ddtree_split_zero", None)
        if zero is None or zero.device != query.device:
            zero = torch.zeros((64, 256), dtype=torch.float16, device=query.device)
            self._ddtree_split_zero = zero
        if ctx.kv_layers is not None:
            ctx.kv_layers[id(k_cache)] = (
                k_cache,
                v_cache,
                attn_metadata.block_tables,
                attn_metadata.seq_lens,
            )
        launch_split_q16_tree_npu(
            query.contiguous(),
            k_cache,
            v_cache,
            attn_metadata.block_tables.contiguous(),
            attn_metadata.seq_lens.contiguous(),
            ctx.tree_mask[0].contiguous(),
            scratch,
            output,
            zero,
        )
        return True

    # Preferred hook: forward_chunked_prefill_310 runs AFTER reshape_and_cache has
    # written all 16 tree nodes' K/V into NZ64 key_cache/value_cache!
    # Also stash kv_cache in forward_impl in case self.key_cache is not populated yet.
    orig_chunked = getattr(cls, "forward_chunked_prefill_310", None)
    orig_fwd = getattr(cls, "forward_impl", None)
    if callable(orig_chunked):
        if callable(orig_fwd):
            @functools.wraps(orig_fwd)
            def _ddtree_stash_kv(self, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
                self._ddtree_kv_cache = kv_cache
                return orig_fwd(self, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)

            cls.forward_impl = _ddtree_stash_kv

        @functools.wraps(orig_chunked)
        def _ddtree_forward_chunked(self, query, attn_metadata, output, *args, **kwargs):
            if _run_ddtree_split(
                self, query, getattr(self, "_ddtree_kv_cache", None), attn_metadata, output
            ):
                return output
            return orig_chunked(self, query, attn_metadata, output, *args, **kwargs)

        cls.forward_chunked_prefill_310 = _ddtree_forward_chunked
        cls._qwen38_ddtree_attn_patched = True
        logger.info("[DDTree] Patched AscendAttentionBackendImpl310.forward_chunked_prefill_310 for Q=16 tree mask")
        return

    if not callable(orig_fwd):
        return

    @functools.wraps(orig_fwd)
    def _ddtree_forward_impl(self, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
        if _run_ddtree_split(self, query, kv_cache, attn_metadata, output):
            return output
        return orig_fwd(self, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)

    cls.forward_impl = _ddtree_forward_impl
    cls._qwen38_ddtree_attn_patched = True
    logger.info("[DDTree] Patched AscendAttentionBackendImpl310.forward_impl for Q=16 tree mask")


def _patch_rejection_ddtree(mod) -> None:
    """Wrap RejectionSampler310V2.__call__ for Q=16 DDTree residual verify & conv commit."""
    import functools

    cls = getattr(mod, "RejectionSampler310V2", None)
    if cls is None or getattr(cls, "_qwen38_ddtree_rej_patched", False):
        return
    orig_call = getattr(cls, "__call__", None)
    if not callable(orig_call):
        return

    @functools.wraps(orig_call)
    def _ddtree_rejection_call(self, logits, input_batch, draft_logits, *args, **kwargs):
        ctx = get_active_ddtree_ctx()
        if (
            ctx is None
            or not ddtree_enabled()
            or logits is None
            or int(logits.shape[0]) != DDTREE_MAX_NODES
        ):
            return orig_call(self, logits, input_batch, draft_logits, *args, **kwargs)

        idx_map = getattr(input_batch, "idx_mapping_np", None)
        req_slot = int(idx_map[0]) if (idx_map is not None and len(idx_map) > 0) else ctx.req_slot
        sampler = getattr(self, "sampler", None)
        temp = 0.0
        top_k = 0
        if sampler is not None and hasattr(sampler, "_temperature_np") and req_slot >= 0:
            temp = float(sampler._temperature_np[req_slot])
        if sampler is not None and hasattr(sampler, "_top_k_np") and req_slot >= 0:
            top_k = int(sampler._top_k_np[req_slot])
        step_cnt = int(getattr(self, "_ddtree_rng_step", 0)) + 1
        self._ddtree_rng_step = step_cnt
        max_spec = int(getattr(self, "num_speculative_steps", DDTREE_MAX_NODES - 1))
        return _ddtree_verify_and_commit(
            ctx, logits, vocab_start=0, tp_group=None,
            temp=temp, top_k=top_k, max_spec=max_spec,
            step_counter=step_cnt, req_slot=req_slot,
        )

    cls.__call__ = _ddtree_rejection_call
    cls._qwen38_ddtree_rej_patched = True
    logger.info("[DDTree] Patched RejectionSampler310V2.__call__ for Q=16 residual verify")


def install(on_module_imported=None) -> str:
    """Register opt-in QWEN38_DDTREE=1 Worker V2 hooks (strictly inert when unset/0)."""
    if not ddtree_enabled():
        return "disabled"
    if callable(on_module_imported):
        on_module_imported("qwen38_v2.patches.dflash2_opt_27b", _patch_dflash2_speculator)
        on_module_imported("dflash2_opt_27b", _patch_dflash2_speculator)
        on_module_imported("vllm_ascend._310p.worker.v2.model_runner", _patch_model_runner_ddtree)
        on_module_imported("vllm_ascend._310p.worker.v2.rejection_sampler", _patch_rejection_ddtree)
        on_module_imported("qwen38_v2.patches.gdn_ascendc_27b", _patch_gdn_ddtree)
        on_module_imported("gdn_ascendc_27b", _patch_gdn_ddtree)
        on_module_imported("vllm_ascend._310p.attention.attention_v1", _patch_split_attn_ddtree)
    logger.warning("[DDTree] QWEN38_DDTREE=1 enabled (16-node DFS stack<=3 Worker V2 hooks active)")
    return "ok"


def launch_gdn_conv1d_prep_tree_npu(
    mixed_qkv, ba, conv_w_t, conv_bias, conv_state, conv_ring_out,
    neg_exp_a, dt_bias, query_start_loc, cache_indices, parent_idx, state_tok_off,
    q_out, k_out, v_out, g_out, beta_out,
    *,
    num_k_heads: int = 4,
    num_v_heads: int = 12,
    head_dim: int = 128,
    pad_slot_id: int = -1,
    activation_mode: int = 1,
    eps: float = 1e-6,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    lib_path: str = "",
) -> None:
    lib = _load_cdll("QWEN38_GDN_ASCENDC_LIB", lib_path)
    fn = lib.launch_gdn_conv1d_prep_tree_fp16
    fn.argtypes = (
        [ctypes.c_void_p] * 18
        + [ctypes.c_uint32] * 10
        + [ctypes.c_int32]
        + [ctypes.c_uint32] * 2
        + [ctypes.c_float] * 3
    )
    fn.restype = ctypes.c_int
    rc = fn(
        _fresh_npu_stream(),
        mixed_qkv.data_ptr(),
        ba.data_ptr(),
        conv_w_t.data_ptr(),
        conv_bias.data_ptr() if conv_bias is not None else 0,
        conv_state.data_ptr(),
        conv_ring_out.data_ptr() if conv_ring_out is not None else 0,
        neg_exp_a.data_ptr(),
        dt_bias.data_ptr(),
        query_start_loc.data_ptr(),
        cache_indices.data_ptr(),
        parent_idx.data_ptr(),
        state_tok_off.data_ptr() if state_tok_off is not None else 0,
        q_out.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        g_out.data_ptr(),
        beta_out.data_ptr(),
        int(mixed_qkv.shape[0]),
        int(query_start_loc.shape[0]) - 1,
        int(num_k_heads),
        int(num_v_heads),
        int(head_dim),
        int(mixed_qkv.stride(0)),
        int(ba.stride(0)),
        int(conv_state.shape[0]),
        int(conv_state.shape[1]),
        int(g_out.numel()),
        int(beta_out.numel()),
        int(pad_slot_id),
        1 if conv_bias is not None else 0,
        int(activation_mode),
        float(eps),
        float(softplus_beta),
        float(softplus_threshold),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_conv1d_prep_tree_fp16 failed: rc={rc}")


def launch_gdn_conv1d_commit_tree_npu(
    conv_ring_out, conv_state, cache_indices, parent_idx, accepted_leaf,
    *,
    pad_slot_id: int = -1,
    lib_path: str = "",
) -> None:
    lib = _load_cdll("QWEN38_GDN_ASCENDC_LIB", lib_path)
    fn = lib.launch_gdn_conv1d_commit_tree_fp16
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_uint32] * 4 + [ctypes.c_int32]
    fn.restype = ctypes.c_int
    rc = fn(
        _fresh_npu_stream(),
        conv_ring_out.data_ptr(),
        conv_state.data_ptr(),
        cache_indices.data_ptr(),
        parent_idx.data_ptr(),
        accepted_leaf.data_ptr(),
        int(cache_indices.shape[0]),
        int(conv_state.shape[2]),
        int(conv_state.shape[0]),
        int(conv_state.shape[1]),
        int(pad_slot_id),
    )
    if rc != 0:
        raise RuntimeError(f"launch_gdn_conv1d_commit_tree_fp16 failed: rc={rc}")
