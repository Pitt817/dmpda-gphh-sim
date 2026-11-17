# -*- coding: utf-8 -*-
"""
诊断：方式二（任务触发）到底有没有 bug？
=========================================

用户观察到："方式二以前结果很一致，现在很多种子之间有 8%~10% 的差异"。
本报告针对三种互斥假说给出证据：

  H1 仿真器不确定（同 Policy 同 instance 两次运行结果不同）→ 真 bug
  H2 决策点几乎没有选择余地 → 差异来自训练/测试集划分，不是方式二特有
  H3 不同个体的树形不同看似微小，但其实在多个状态分支上有稳定的价值差异 → 不是 bug

分别对应三节：确定性检测 / 候选空间检测 / 个体行为差异检测。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dmpda_instance as inst_mod
import dmpda_sim
import gp_core as gp
from dmpda_sim import Simulator, DeadlockError
from policies import POLICIES, feasible_filter


def make_ins(seed=1, M=6, N=50):
    return inst_mod.gen_instance(M=M, N=N, abi_var="L", gamma_level="S",
                                rho=1.0, seed=seed)


def eval_policy(policy, instances, mode="task", filter_=feasible_filter):
    """返回 (平均 makespan, 完成数)。"""
    tot, ok = 0.0, 0
    for ins in instances:
        tl = 3.0 * max(ins.t0) + 5000.0
        try:
            sim = Simulator(ins, policy, filter_=filter_, mode=mode,
                            wait_strategy="stay")
            r = sim.run(time_limit=tl)
        except DeadlockError:
            tot += tl * 3.0
            continue
        if r.completed_all:
            ok += 1
            tot += r.makespan
        else:
            tot += tl * 3.0
    return tot / len(instances), ok


# --------------------------------------------------------------------------- #
# H1：确定性检测
# --------------------------------------------------------------------------- #
def h1_determinism():
    print("=" * 78)
    print("H1 确定性检测：同一棵树在同一批实例上跑两次，结果是否逐位一致？")
    print("=" * 78)
    ins = [make_ins(s) for s in range(1, 4)]
    rng = __import__("random").Random(20260323)
    trees = gp.ramped_population(rng, 6, 2, 4)
    for mode in ("agent", "task"):
        bad = 0
        for i, t in enumerate(trees):
            pol = gp.make_policy(t)
            a, _ = eval_policy(pol, ins, mode)
            b, _ = eval_policy(pol, ins, mode)
            if a != b:
                bad += 1
                print(f"  [X] {mode} 树{i}: 两次结果不一致 {a:.10f} vs {b:.10f}")
        print(f"  模式 {mode:5s}：{len(trees)} 棵树 × 2 次重复 → 不一致 {bad} 棵 "
              f"→ {'**存在不确定性，需要查 sim**' if bad else '完全确定'}")


# --------------------------------------------------------------------------- #
# H2：候选空间检测
# --------------------------------------------------------------------------- #
def h2_candidate_space():
    print()
    print("=" * 78)
    print("H2 候选空间检测：每个决策点到底有几个候选任务可选？")
    print("=" * 78)
    ins = [make_ins(s) for s in range(1, 4)]
    import random as _r
    rng = _r.Random(1)
    trees = gp.ramped_population(rng, 5, 2, 4)

    stats = {}
    for mode in ("agent", "task"):
        dist = {}

        class Probe(Simulator):
            def _decision_stage(self, idle, t, heap):
                return super()._decision_stage(idle, t, heap)

        # 直接复用 dmpda_sim 的 Simulator，通过 hook _candidates 统计
        import types
        orig = {}
        for k, v in enumerate(ins):
            sim = Simulator(v, POLICIES["Nearest(最近优先)"],
                            filter_=feasible_filter, mode=mode,
                            wait_strategy="stay")
            counts = []

            def wrapped(self, *a, **kw):
                c = orig_fn(self, *a, **kw)
                counts.append(len(c))
                return c

            orig_fn = sim._candidates
            sim._candidates = types.MethodType(wrapped, sim)
            try:
                sim.run(time_limit=3.0 * max(v.t0) + 5000.0)
            except DeadlockError:
                pass
            for n in counts:
                dist[n] = dist.get(n, 0) + 1
        total = sum(dist.values())
        ges2 = sum(v for k, v in dist.items() if k >= 2)
        ges3 = sum(v for k, v in dist.items() if k >= 3)
        avg = sum(k * v for k, v in dist.items()) / max(1, total)
        print(f"\n  模式 {mode}:")
        print(f"    决策点（调用 _candidates 次数）: {total}")
        print(f"    平均候选数: {avg:.2f}")
        print(f"    候选数分布: {dict(sorted(dist.items()))}")
        print(f"    有 ≥2 个可选（RCS 真正起作用）: "
              f"{ges2 / total * 100:.1f}% 的决策点")
        print(f"    有 ≥3 个可选                  : "
              f"{ges3 / total * 100:.1f}% 的决策点")
        stats[mode] = ges2 / total * 100
    print()
    print(f"  → 方式一有选择的决策点占比 {stats['agent']:.1f}% vs "
          f"方式二 {stats['task']:.1f}%")


# --------------------------------------------------------------------------- #
# H3：个体行为差异检测
# --------------------------------------------------------------------------- #
def h3_tree_differences():
    print()
    print("=" * 78)
    print("H3 个体行为差异检测：Cy 类内部的分歧是否只是噪声？")
    print("=" * 78)
    ins = [make_ins(s) for s in range(1, 4)]
    import random as _r
    rng = _r.Random(7)
    trees = gp.ramped_population(rng, 12, 2, 4)
    rows = []
    for i, t in enumerate(trees):
        pol = gp.make_policy(t)
        m, ok = eval_policy(pol, ins, "task")
        rows.append((gp.to_infix(t), m, ok, len(ins)))
    rows.sort(key=lambda r: r[1])
    print(f"  {'sympy 表达式':<58}{'平均 makespan':>13}{'完成':>8}")
    print("  " + "-" * 79)
    for infix, m, ok, n in rows[:3] + rows[-3:]:
        s = infix if len(infix) <= 56 else infix[:53] + "..."
        print(f"  {s:<58}{m:>13.1f}{f'{ok}/{n}':>8}")
    vals = [r[1] for r in rows]
    spread = (max(vals) - min(vals)) / (sum(vals) / len(vals)) * 100
    print(f"\n  12 个随机个体的 makespan 极差/均值 = {spread:.1f}%")
    if spread > 5:
        print("  → 不同树形之间确实存在系统性差异（>5%），"
              "所以 Cy 类内部的波动不应只归因于随机噪声。")


if __name__ == "__main__":
    h1_determinism()
    h2_candidate_space()
    h3_tree_differences()
