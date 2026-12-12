# -*- coding: utf-8 -*-
"""P0 诊断：paper_fail（原文失败语义）改前/改后对照
====================================================
判据（方案 v3 P0，2026-12-12 已确认口径）：
  同一批实例、同一棵规则树，改前/改后**完成数不变**、正常规则
  **makespan 逐位一致**；只有坏规则的失败时刻提前。满足才继续 P1/P2。

两部分：
  A. 无误杀闸口：16 实例（γ-L/abi-S/M20/N30、split_seed=0，与正式实验同池）
     × 9 条手工规则 × 2 机制（agent / agent_r lose1）× paper_fail ∈ {0,1}。
     逐实例比较 (completed, makespan) 必须逐项一致。
  B. 坏规则提前量：手工构造 Σu < γ 的不可行实例 + 必然全局压不住的规则，
     两态都应失败，paper_fail=1 的失败时刻应远早于时钟熔断。

只读诊断：不改任何核心代码行为（paper_fail 默认 True 的改动已就位，
本脚本显式传 False 复现旧行为）。
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dmpda_instance import gen_instance, make_manual
from dmpda_sim import Simulator, DeadlockError
from policies import POLICIES


def tl_of(ins):
    return 3.0 * max(ins.t0) + 5000.0


def run_one(ins, policy, mode, paper_fail):
    """返回 (completed_all, makespan, t_end, n_events, elapsed)。"""
    tl = tl_of(ins)
    t_start = time.time()
    try:
        sim = Simulator(ins, policy, filter_=None, mode=mode,
                        wait_strategy="stay", realloc_on_deplete=True,
                        lose_filter=True, paper_fail=paper_fail)
        res = sim.run(time_limit=tl)
        return (res.completed_all, res.makespan if res.completed_all else None,
                sim.t, res.n_events, time.time() - t_start)
    except DeadlockError:
        return (False, None, sim.t, sim.n_events, time.time() - t_start)


def main():
    # ---------- A. 无误杀闸口 ---------- #
    print("=" * 78)
    print("A. 无误杀闸口：16 实例 × 9 规则 × 2 机制，paper_fail 0/1 逐位对照")
    print("=" * 78)
    n_pool = 16
    pool = [gen_instance(M=20, N=30, abi_var="S", gamma_level="L",
                         rho=1.0, seed=s) for s in range(1, n_pool + 1)]
    import random
    idx = list(range(n_pool))
    random.Random(0).shuffle(idx)
    pool = [pool[i] for i in idx]

    n_mismatch = 0
    n_checks = 0
    for pname, pol in POLICIES.items():
        for mode in ("agent", "agent_r"):
            for ins in pool:
                n_checks += 1
                c0 = run_one(ins, pol, mode, False)
                c1 = run_one(ins, pol, mode, True)
                # 完成状态必须一致；完成的实例 makespan 必须逐位一致
                if c0[0] != c1[0]:
                    n_mismatch += 1
                    print(f"  ✗ 完成数变化 {pname} [{mode}] {ins.name}: "
                          f"旧 {c0[0]} -> 新 {c1[0]}")
                elif c0[0] and c0[1] != c1[1]:
                    n_mismatch += 1
                    print(f"  ✗ makespan 变化 {pname} [{mode}] {ins.name}: "
                          f"旧 {c0[1]} -> 新 {c1[1]}")
    print(f"\n  对照 {n_checks} 组（规则×机制×实例），不一致 {n_mismatch} 组")
    print(f"  闸口判定：{'通过（改前/改后逐位一致）' if n_mismatch == 0 else '不通过，须回退重定义'}")

    # ---------- B. 坏规则提前量 ---------- #
    print()
    print("=" * 78)
    print("B. 坏规则/不可行实例：失败时刻应提前，且两态都判失败")
    print("=" * 78)
    # B1 手工不可行实例：唯一火点 γ=1.0 > Σu=0.7（违反模型约束 6，仅用于测试）
    ins_bad = make_manual(u=[0.035] * 20, B=[100.0] * 20, r=[0.1] * 20,
                          s=[1.0] * 20, tau=[10.0] * 20,
                          gamma=[1.0], q0=[2.3], t0=[0.0],
                          task_loc=[(10.0, 10.0)], depot=(50.0, 50.0),
                          name="infeasible")
    for mode in ("agent", "agent_r"):
        c0 = run_one(ins_bad, POLICIES["Nearest(最近优先)"], mode, False)
        c1 = run_one(ins_bad, POLICIES["Nearest(最近优先)"], mode, True)
        print(f"  B1 不可行实例 [{mode:8}] 旧: 完成={c0[0]} 时钟={c0[2]:10.1f} "
              f"事件={c0[3]:6d} 耗时={c0[4]:6.2f}s | "
              f"新: 完成={c1[0]} 时钟={c1[2]:10.1f} 事件={c1[3]:6d} "
              f"耗时={c1[4]:6.2f}s")

    # B2 可行实例 + 摊大饼规则（评分=最小缺口优先，把人力打散到压不住的火点）
    def spread_thin(sim, rob, task, t):
        # 优先去"缺口最小（接近压得住但还压不住）"的火点：每个火点都去一点人，
        # γ-L 档下大概率全局压不住 -> 空转。
        return -(abs(sim.suppression_gap(task)))

    ins2 = pool[0]
    for mode in ("agent", "agent_r"):
        c0 = run_one(ins2, spread_thin, mode, False)
        c1 = run_one(ins2, spread_thin, mode, True)
        print(f"  B2 摊大饼规则 [{mode:8}] 旧: 完成={c0[0]} 时钟={c0[2]:10.1f} "
              f"事件={c0[3]:6d} 耗时={c0[4]:6.2f}s | "
              f"新: 完成={c1[0]} 时钟={c1[2]:10.1f} 事件={c1[3]:6d} "
              f"耗时={c1[4]:6.2f}s")

    print()
    print("判读：B1/B2 两态都应 完成=False；新态时钟应显著小于旧态（提前宣判），")
    print("      且新态耗时更短。若 B1 新态时钟=旧态时钟，说明 _hopeless 没触发。")


if __name__ == "__main__":
    main()
