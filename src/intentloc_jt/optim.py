"""AdamW with fp32 master weights and optionally rank-sharded optimizer state.

The PyTorch code trains in bf16 under DeepSpeed ZeRO-3, i.e. the optimizer keeps
**fp32 master weights and fp32 moments**, partitioned across data-parallel ranks,
and the bf16 weights used in the forward pass are a rounded copy. Jittor's own
``jt.optim.AdamW`` instead keeps the moments in the parameter dtype (bf16 -> the
``1 - beta`` updates are lost to rounding) and its ``load_state_dict`` drops the
moments entirely, so this module provides the equivalent of the DeepSpeed setup:

* fp32 master weight + fp32 ``exp_avg`` / ``exp_avg_sq`` per parameter,
* the same update rule and decoupled weight decay as ``torch.optim.AdamW``,
* ZeRO-1-style sharding: each rank owns a slice of the parameters, updates only
  those, and broadcasts the result (memory per rank: 12 bytes x params / ranks),
* global-norm gradient clipping computed in fp32 over all ranks,
* a state dict that actually round-trips (master weights, moments, step).
"""

import math
import os
from typing import Dict, List, Optional, Sequence

import jittor as jt
import numpy as np

from intentloc_jt import ops
from intentloc_jt.utils import get_rank, get_world_size


class AdamW(jt.optim.Optimizer):
    """``torch.optim.AdamW`` (fp32 master weights) over Jittor parameters.

    ``param_groups``: list of dicts with ``params``, ``lr``, ``weight_decay``.
    With ``shard=True`` and more than one rank, master weights and moments are
    partitioned over ranks (each parameter is owned by exactly one rank).
    """

    def __init__(self, param_groups: Sequence[Dict], lr: float, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, shard: bool = True):
        self.betas, self.eps = betas, eps
        self.rank, self.world_size = get_rank(), get_world_size()
        self.shard = bool(shard and self.world_size > 1 and jt.in_mpi)
        super().__init__([dict(g) for g in param_groups], lr)
        self.weight_decay = weight_decay
        self.n_step = 0
        self._owner: Dict[int, int] = {}
        if self.shard:  # balance by element count
            sizes = [(p.numel(), gi, pi) for gi, g in enumerate(self.param_groups) for pi, p in enumerate(g["params"])]
            load = [0] * self.world_size
            for numel, gi, pi in sorted(sizes, key=lambda s: -s[0]):
                r = int(np.argmin(load))
                load[r] += numel
                self._owner[(gi, pi)] = r
        for gi, group in enumerate(self.param_groups):
            group["master"], group["exp_avg"], group["exp_avg_sq"] = [], [], []
            for pi, p in enumerate(group["params"]):
                mine = (not self.shard) or self._owner[(gi, pi)] == self.rank
                if mine:
                    group["master"].append(ops.f32(p).clone().stop_grad())
                    group["exp_avg"].append(jt.zeros(p.shape, "float32").stop_grad())
                    group["exp_avg_sq"].append(jt.zeros(p.shape, "float32").stop_grad())
                else:
                    group["master"].append(None)
                    group["exp_avg"].append(None)
                    group["exp_avg_sq"].append(None)

    # -- helpers -------------------------------------------------------------

    def _iter(self):
        for gi, group in enumerate(self.param_groups):
            for pi in range(len(group["params"])):
                yield gi, pi, group

    def global_grad_norm(self) -> Optional[jt.Var]:
        sq = []
        for _, pi, group in self._iter():
            g = group["grads"][pi]
            if g is not None:
                sq.append((ops.f32(g) ** 2).sum())
        if not sq:
            return None
        return jt.sqrt(sum(sq))

    def clip_grad_norm(self, max_norm: float, norm_type: int = 2) -> Optional[jt.Var]:
        """Clip all gradients by their global fp32 norm; returns the norm before clipping."""
        total = self.global_grad_norm()
        if total is None or max_norm <= 0:
            return total
        clip = jt.minimum(max_norm / (total + 1e-6), jt.float32(1.0))
        for _, pi, group in self._iter():
            g = group["grads"][pi]
            if g is not None:
                group["grads"][pi] = ops.to_dtype(ops.f32(g) * clip, g.dtype)
        return total

    # -- step ----------------------------------------------------------------

    def step(self, loss=None, retain_graph=False):
        self.pre_step(loss, retain_graph)   # computes grads; averages them across ranks under MPI
        self.n_step += 1
        n = float(self.n_step)
        b1, b2 = self.betas
        bias1, bias2 = 1 - b1 ** n, 1 - b2 ** n
        for gi, pi, group in self._iter():
            p = group["params"][pi]
            if p.is_stop_grad():
                continue
            trainable = True
            master = group["master"][pi]
            if master is not None:
                lr = group.get("lr", self.lr)
                wd = group.get("weight_decay", self.weight_decay)
                g = ops.f32(group["grads"][pi])
                m, v = group["exp_avg"][pi], group["exp_avg_sq"][pi]
                # Jittor is lazy: materialize the new values before writing them back into the
                # state, otherwise `m.update(b1 * m + ...)` reads a partially overwritten `m`.
                new_m = b1 * m + (1 - b1) * g
                new_v = b2 * v + (1 - b2) * g * g
                denom = jt.sqrt(new_v) / math.sqrt(bias2) + self.eps
                new_w = master * (1 - lr * wd) - (lr / bias1) * new_m / denom   # decoupled weight decay
                new_w.sync()
                master.update(new_w)
                m.update(new_m)
                v.update(new_v)
                p.update(ops.to_dtype(new_w, p.dtype))  # bf16 copy used by the forward pass
                if trainable and p.is_stop_grad():
                    # Var.update() copies the stop_grad flag of the assigned value; the new weight
                    # derives from stop-grad optimizer state, so re-enable gradients explicitly.
                    p.start_grad()
            if self.shard:
                p.update(p.mpi_broadcast(self._owner[(gi, pi)]))
        self.post_step()

    # -- state ---------------------------------------------------------------

    def state_dict(self) -> Dict:
        state = {"n_step": self.n_step, "groups": []}
        for gi, group in enumerate(self.param_groups):
            state["groups"].append({
                "lr": group.get("lr", self.lr),
                "weight_decay": group.get("weight_decay", self.weight_decay),
                "master": [None if m is None else m.numpy() for m in group["master"]],
                "exp_avg": [None if m is None else m.numpy() for m in group["exp_avg"]],
                "exp_avg_sq": [None if m is None else m.numpy() for m in group["exp_avg_sq"]],
            })
        return state

    def load_state_dict(self, state: Dict) -> None:
        self.n_step = int(state["n_step"])
        for group, saved in zip(self.param_groups, state["groups"]):
            group["lr"], group["weight_decay"] = saved["lr"], saved["weight_decay"]
            for key in ("master", "exp_avg", "exp_avg_sq"):
                for i, arr in enumerate(saved[key]):
                    if arr is not None and group[key][i] is not None:
                        group[key][i].update(jt.array(np.asarray(arr, dtype=np.float32)))
        jt.sync_all()

    def save(self, path: str) -> None:
        """One file per rank (the shards differ)."""
        jt.save(self.state_dict(), f"{path}.rank{self.rank}" if self.shard else path)

    def load(self, path: str) -> bool:
        p = f"{path}.rank{self.rank}" if self.shard else path
        if not os.path.exists(p):
            return False
        self.load_state_dict(jt.load(p))
        return True
