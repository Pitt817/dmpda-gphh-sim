# -*- coding: utf-8 -*-
"""
诊断：DEPLETE（补给返程）造成的"能力缺口空窗"有多大？

只观测、不改仿真器逻辑。用子类 hook _send_back / _on_refill，
记录每次撤离前后的 U(C_j) 与 γ_j、补给窗口长度、窗口内火势增长。

用途：判断"DEPLETE 时刻是否应触发一次全量重分配"。
用法：python diag_refill_gap.py
"""
import sys
import gp_core as gp
from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import feasible_filter


class Probe(Simulator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.deps = []        # 每次 DEPLETE: {t,k,j,Ub,Ua,g,q0,t_back,refill_t,q1}
        self._open = {}       # k -> 最近一次未配对的 dep 索引

    def _send_back(self, k, t, heap):
        j = self.rob_task[k]
        Ub = self._coalition_power(j) if j >= 0 else None
        g = self.ins.gamma[j] if j >= 0 else None
        q0 = self.q[j] if j >= 0 else None
        px, py = self.rob_pos[k]
        dx, dy = self.ins.depot
        back = ((px - dx) ** 2 + (py - dy) ** 2) ** 0.5 / self.ins.s[k] \
            + self.ins.tau[k]
        out = super()._send_back(k, t, heap)
        Ua = self._coalition_power(j) if j >= 0 else None
        rec = {"t": t, "k": k, "j": j, "Ub": Ub, "Ua": Ua, "g": g,
               "q0": q0, "t_back": back, "refill_t": None, "q1": None,
               "rebound": (Ub is not None and g is not None
                           and Ub > g + 1e-12 and Ua <= g + 1e-12)}
        self.deps.append(rec)
        self._open[k] = len(self.deps) - 1
        return out

    def _on_refill(self, k, t):
        out = super()._on_refill(k, t)
        idx = self._open.pop(k, None)
        if idx is not None:
            r = self.deps[idx]
            r["refill_t"] = t
            j = r["j"]
            if j >= 0 and not self.completed[j]:
                r["q1"] = self.q[j]
        return out


def main():
    # 用 3 棵能跑出有限 makespan 的树，覆盖不同行为
    trees = {
        "sub(gamma, tt)": ("sub", ("gamma",), ("tt",)),
        "pdiv(gamma, add(q, csz))": ("pdiv", ("gamma",),
                                     ("add", ("q",), ("csz",))),
        "min(gamma, tt) × grem/tt": ("mul",
                                     ("min", ("gamma",), ("tt",)),
                                     ("pdiv", ("grem",), ("tt",))),
    }
    for mode in ("agent", "task"):
        print(f"\n{'=' * 74}\n决策方式 {mode}\n{'=' * 74}")
        tot_dep = tot_reb = 0
        backs, growths = [], []
        for seed in range(1, 6):
            ins = gen_instance(M=6, N=50, abi_var="L", gamma_level="S",
                               rho=1.0, seed=seed)
            rows = []
            for name, tree in trees.items():
                sim = Probe(ins, gp.make_policy(tree), filter_=feasible_filter,
                            mode=mode, wait_strategy="stay")
                try:
                    sim.run(time_limit=3.0 * max(ins.t0) + 5000.0)
                except DeadlockError:
                    pass
                dep = len(sim.deps)
                reb = sum(1 for r in sim.deps if r["rebound"])
                bk = [r["t_back"] for r in sim.deps]
                # 窗口内火势净增长（只统计未完成火点）
                gr = [(r["q1"] - r["q0"]) for r in sim.deps
                      if r["q1"] is not None and r["q0"] is not None]
                rows.append((name, dep, reb, bk, gr))
                tot_dep += dep
                tot_reb += reb
                backs += bk
                growths += [g for g in gr if g > 0]
            print(f"\n  seed {seed}:")
            for name, dep, reb, bk, gr in rows:
                mb = sum(bk) / len(bk) if bk else 0.0
                mg = sum(gr) / len(gr) if gr else 0.0
                print(f"    {name:<28} DEPLETE {dep:2d} 次, "
                      f"其中反弹 {reb:2d} 次, "
                      f"平均补给窗口 {mb:6.1f}, "
                      f"窗口内 q 平均净增 {mg:7.2f}")
        print(f"\n  >>> 汇总: DEPLETE {tot_dep} 次，反弹 {tot_reb} 次 "
              f"({tot_reb / max(tot_dep, 1) * 100:.0f}%)")
        if backs:
            print(f"      平均补给窗口 {sum(backs) / len(backs):.1f} "
                  f"(min {min(backs):.1f} / max {max(backs):.1f})")
        if growths:
            print(f"      反弹窗口内 q 平均净增 {sum(growths) / len(growths):.2f} "
                  f"(max {max(growths):.2f})，共 {len(growths)} 次")


if __name__ == "__main__":
    main()
