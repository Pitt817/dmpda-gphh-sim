# -*- coding: utf-8 -*-
"""诊断 tl_of 从有限值改成 INF 后，跨 dump 的 fte_tb 口径是否可比。

背景
----
- 旧 dump (pop40/30) 的 run_gphh.tl_of = 3*max(t0)+5000（有限）；
- 重基线 dump (pop200/50) 的 run_gphh.tl_of = INF；
- gphh.evaluate（GP 进化主循环）两者都用 _time_limit=3*max(t0)+5000，未变。

问题
----
tl_of 只被 eval_rule（基线 + fte_tb）与 mspan_vector（候选向量）使用。
未完成时旧版给有限惩罚 tl*3、新版给 INF，故『相对基线%』不可比；
更关键的是 time_limit 决定仿真熔断，INF 下发散实例会跑满 max_steps。

本脚本做的事
------------
用 **统一口径**（gphh.evaluate 的有限 time_limit）重建实例池，重算两份 dump
里每个种子的 train_best_tree 在测试集上的：完成数 / 纯真实 makespan 均值 /
含有限惩罚的均值。与 dump 里的 fte_tb 对照，量化口径偏差。

只读诊断：不修改任何仿真器/算法代码，不重新进化。
"""
import sys, os, json, math, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import FILTERS
import gp_core as gp
from run_gphh import parse_src

INF = float("inf")
N_TRAIN, N_VAL, N_TEST = 24, 24, 24
SPLIT_SEED = 0
MODE = "agent"
FILT = "feasible"


def build_pool():
    n_pool = N_TRAIN + N_VAL + N_TEST
    pool = [gen_instance(M=6, N=50, abi_var="L", gamma_level="S",
                         rho=1.0, seed=s) for s in range(1, n_pool + 1)]
    idx = list(range(n_pool))
    random.Random(SPLIT_SEED).shuffle(idx)
    return [pool[i] for i in idx]


def finite_tl(ins):
    return 3.0 * max(ins.t0) + 5000.0


def eval_tree(tree, test, filter_):
    """统一有限口径：返回 (完成数, 纯真实均值, 含惩罚均值, 惩罚个数)。"""
    pol = gp.make_policy(tree)
    real, penalized, ok, npn = [], 0.0, 0, 0
    for ins in test:
        tl = finite_tl(ins)
        try:
            sim = Simulator(ins, pol, filter_=filter_, mode=MODE,
                            wait_strategy="stay", realloc_on_deplete=True)
            r = sim.run(time_limit=tl)
            done, ms = r.completed_all, r.makespan
        except DeadlockError:
            done, ms = False, None
        if done and ms is not None and not math.isinf(ms):
            ok += 1
            real.append(ms)
            penalized += ms
        else:
            npn += 1
            penalized += tl * 3.0
    pure = sum(real) / len(real) if real else INF
    return ok, pure, penalized / len(test), npn


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    arts = os.path.join(here, "..", ".workbuddy", "artifacts")
    dumps = [
        ("old40_agent5", os.path.join(arts, "champ_dump_agent.json")),
        ("rebase200_agent5", os.path.join(arts, "champ_dump_rebase_agent.json")),
    ]
    pool = build_pool()
    test = pool[N_TRAIN + N_VAL:]
    filter_ = FILTERS[FILT]
    print("=" * 92)
    print("tl_of 口径可比性诊断（统一有限 time_limit = 3*max(t0)+5000）")
    print("=" * 92)
    print("  实例池 n_pool=72, split_seed=0, M=6/N=50, test=24")
    print("  %-18s %-4s %-11s %-13s %-13s %-11s %-8s" %
          ("dump", "seed", "fte_tb(dump)", "统一口径均值", "纯真实均值",
           "完成数", "惩罚个数"))
    print("  " + "-" * 88)
    agg = {}
    for tag, path in dumps:
        d = json.load(open(path, encoding="utf-8"))
        vals_uni, vals_pure, vals_dump, oks, npens = [], [], [], [], []
        for r in d["runs"]:
            tree = parse_src(r["train_best_src"])
            ok, pure, uni, npn = eval_tree(tree, test, filter_)
            vals_uni.append(uni)
            vals_pure.append(pure if not math.isinf(pure) else float("nan"))
            vals_dump.append(r["fte_tb"])
            oks.append(ok)
            npens.append(npn)
            print("  %-18s %-4s %-11.1f %-13.1f %-13s %-11s %-8s" %
                  (tag, r["seed"], r["fte_tb"], uni,
                   ("%.1f" % pure) if not math.isinf(pure) else "inf",
                   "%d/24" % ok, npn))
        m = lambda xs: sum(xs) / len(xs)
        agg[tag] = (m(vals_uni), m(vals_dump), m(oks))
        print("  %-18s %-4s %-11.1f %-13.1f %-13s %-11s" %
              (tag + " 均值", "-", m(vals_dump), m(vals_uni), "-",
               "%.1f/24" % m(oks)))
        print()
    print("-" * 92)
    a = agg["old40_agent5"]
    b = agg["rebase200_agent5"]
    print("  ① pop 效应（统一有限口径）：%.1f -> %.1f，改善 %.1f%%" %
          (a[0], b[0], (1 - b[0] / a[0]) * 100))
    print("     （dump 原 fte_tb 口径）：%.1f -> %.1f，改善 %.1f%%" %
          (a[1], b[1], (1 - b[1] / a[1]) * 100))
    print("  完成数（统一口径）：旧 %.1f/24 -> 新 %.1f/24" % (a[2], b[2]))
    print("-" * 92)


if __name__ == "__main__":
    main()
