# -*- coding: utf-8 -*-
"""
确定性诊断：同一个体、同一个种子，连跑两次，逐位比对。
目的：排除"评估时实例被重新生成"或"仿真器有隐藏随机源"两类 bug。

用法：python diag_determinism.py
"""
import sys
import random
import gp_core as gp
from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import feasible_filter


def run_once(tree, train, mode, label):
    """对一个固定的 tree + 固定的 train 跑一次，返回每实例的 makespan 列表。"""
    policy = gp.make_policy(tree)
    out = []
    for ins in train:
        tl = 3.0 * max(ins.t0) + 5000.0
        try:
            sim = Simulator(ins, policy, filter_=feasible_filter,
                            mode=mode, wait_strategy="stay")
            r = sim.run(time_limit=tl)
            out.append((r.makespan, r.completed_all))
        except DeadlockError:
            out.append((tl * 3.0, False))
    print(f"  [{label}] 逐实例 makespan: {[round(m, 4) for m, _ in out]}")
    return out


def main():
    # 固定 5 个实例（seed 1-5），固定一棵极简树 (tt,)，两个不同决策方式都测
    train = [gen_instance(M=6, N=50, abi_var="L", gamma_level="S",
                          rho=1.0, seed=s) for s in range(1, 6)]

    # 三棵代表性树：极简、中等、含除法
    trees = {
        "sub(gamma, tt) (中等)": ("sub", ("gamma",), ("tt",)),
        "max(gamma, tt) (含 max)": ("max", ("gamma",), ("tt",)),
        "pdiv(gamma, add(q, csz))": ("pdiv", ("gamma",),
                                     ("add", ("q",), ("csz",))),
    }

    for mode in ("agent", "task"):
        print(f"\n=== 决策方式 {mode} ===")
        for name, tree in trees.items():
            print(f"\n树: {name}  source={gp.to_source(tree)}")
            o1 = run_once(tree, train, mode, "run-1")
            o2 = run_once(tree, train, mode, "run-2")
            diff = [(i, a, b) for i, (a, b) in enumerate(zip(o1, o2)) if a != b]
            if not diff:
                print(f"  ✓ 两次逐位完全一致（{len(o1)} 个实例）")
            else:
                print(f"  ✗ 出现不一致：")
                for i, a, b in diff:
                    print(f"    实例 {i}: run-1={a} run-2={b}")

    # 第二步：直接检验"评估 100 次同一棵树"是否每次结果都一样
    # 这模拟 GPHH 一个种子里重复 evaluate 的情形
    print("\n=== 重复评估同一棵树 100 次 ===")
    tree = ("max", ("gamma",), ("tt",))
    policy = gp.make_policy(tree)
    ins = train[0]
    tl = 3.0 * max(ins.t0) + 5000.0
    vals = []
    for k in range(100):
        sim = Simulator(ins, policy, filter_=feasible_filter,
                        mode="agent", wait_strategy="stay")
        r = sim.run(time_limit=tl)
        vals.append(r.makespan)
    uniq = set(vals)
    print(f"  100 次 evaluate 同一棵树同一实例：")
    print(f"  唯一值数: {len(uniq)}（应为 1）")
    print(f"  值: {vals[0]:.6f}")
    if len(uniq) == 1:
        print(f"  ✓ 完全确定")
    else:
        print(f"  ✗ 出现不同值: {sorted(uniq)[:5]}")


if __name__ == "__main__":
    main()
