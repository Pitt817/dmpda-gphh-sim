# -*- coding: utf-8 -*-
"""
三层对比分析（Q2(a) 落地）：统一口径重算 + 配对 t 检验
========================================================
背景
----
v3 曾把 run_gphh.tl_of 从 3*max(t0)+5000 改成 INF，导致重基线 dump
(200/50) 的 fte_tb 是"纯真实 makespan"口径，而旧 dump (40/30) 是
"有限惩罚"口径，两者直接比不公平（29.4% vs 真实 24.5%）。
tl_of 现已改回有限值；本脚本对**所有** dump 一律从 train_best_src
还原 GP 树、用统一有限 time_limit = 3*max(t0)+5000（即 gphh.evaluate
训练口径）重算测试集 fte_tb，从根上消除口径差异。

三层对比（严格控制变量：同划分 24/24/24、同 split_seed 0、同种子 0-4、
同 filter feasible、同基线规则集、同 200/50 除旧基线外）
--------------------------------------------------------------
  ① pop 效应     : 旧 40/30 agent  vs 重基线 200/50 agent
                    -> 种群/代数翻 5 倍本身带来多少提升
  ② A/B 边际价值 : 重基线 200/50   vs A/B 200/50
                    -> 联盟构建方式重构的净收益（不与 pop 效应混淆）
  ③ 新旧总提升   : 旧 40/30 agent  vs A/B 200/50
                    -> 整体是否真的有提升

主指标 = fte_tb（训练集最优个体、无冠军选择）。冠军选择已证有害，不用。
基线参考 = 在统一有限口径下重跑 9 条手工规则，取各模式自身的最佳值。
A/B 模式下手工规则表现与旧 agent 模式不同，禁止跨模式硬编码同一基线，
也不能直接读 dump 里被 INF 污染的 baselines。

用法
----
    python analyze_rebase.py                       # 用默认四个 dump
    python analyze_rebase.py --dumps a.json b.json ...
"""
import sys, os, json, math, random, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import FILTERS, POLICIES
import gp_core as gp
from run_gphh import parse_src

INF = float("inf")
T_CRIT_05 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
             6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}

# 默认三层对比所需的四个 dump（相对 artifacts 目录）
ART = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", ".workbuddy", "artifacts")
DEFAULT_DUMPS = [
    ("旧 40/30 agent", os.path.join(ART, "champ_dump_agent.json")),
    ("重基线 200/50", os.path.join(ART, "champ_dump_rebase_agent.json")),
    ("方式 A 200/50", os.path.join(ART, "champ_dump_A.json")),
    ("方式 B 200/50", os.path.join(ART, "champ_dump_B.json")),
    ("双树 A 100+100", os.path.join(ART, "champ_dump_dualA.json")),
    ("CoGP lexicase", os.path.join(ART, "champ_dump_cogp_lex.json")),
    ("CoGP tournament", os.path.join(ART, "champ_dump_cogp_tour.json")),
]


def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def stdev(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def paired_t(a, b):
    """检验 mean(a-b) 是否显著 != 0（a、b 同长度）。"""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n < 2:
        return 0.0, False, n - 1
    s = stdev(d)
    if s < 1e-12:
        return 0.0, False, n - 1
    t = mean(d) / (s / n ** 0.5)
    return t, abs(t) > T_CRIT_05.get(n - 1, 2.0), n - 1


def finite_tl(ins):
    return 3.0 * max(ins.t0) + 5000.0


def build_test(meta):
    """按 dump 的划分重建测试实例；历史 dump 回退 split_seed=0 / 同分布。"""
    ntr, nv, nte = meta["n_train"], meta["n_val"], meta["n_test"]
    # 档位从 dump 的 meta 读取；历史 dump 未记录该字段时按默认 S 重建，
    # 保证旧结果可复现。档位只有 S/M/L 三档，均为 GAMMA_RANGES 现成数值。
    gl = meta.get("gamma_level", "S")
    # 智能体方差档位从 meta 读取；历史 dump 无字段时回退 L（旧默认），
    # 保证旧结果可复现。
    av = meta.get("abi_var", "L")
    # 自定义规模（如 L 档小规模重训）从 meta 读取；历史 dump 无字段时
    # 回退 6/50，保证旧结果可复现。
    m_agents = meta.get("m_agents", 6)
    n_tasks = meta.get("n_tasks", 50)
    # --bigger-test 用 seed 101+ 和独立规模，历史 dump 无字段时回退同分布。
    if bool(meta.get("bigger_test", False)):
        tm = meta.get("te_m", 8)
        tn = meta.get("te_n", 80)
        return [gen_instance(M=tm, N=tn, abi_var=av, gamma_level=gl,
                             rho=1.0, seed=s) for s in range(101, 101 + nte)]
    n_pool = ntr + nv + nte
    pool = [gen_instance(M=m_agents, N=n_tasks, abi_var=av, gamma_level=gl,
                         rho=1.0, seed=s) for s in range(1, n_pool + 1)]
    idx = list(range(n_pool))
    random.Random(meta.get("split_seed", 0)).shuffle(idx)
    pool = [pool[i] for i in idx]
    return pool[ntr + nv:ntr + nv + nte]


def compute_baseline(filt, mode, rod, test, lf=True):
    """在统一有限口径下重跑 9 条手工规则，避免 dump 基线的 INF 污染。"""
    best_name, best_v = None, float("inf")
    for name, pol in POLICIES.items():
        tot = 0.0
        for ins in test:
            tl = finite_tl(ins)
            try:
                sim = Simulator(ins, pol, filter_=filt, mode=mode,
                                wait_strategy="stay", realloc_on_deplete=rod,
                                lose_filter=lf)
                res = sim.run(time_limit=tl)
                tot += res.makespan if res.completed_all else tl * 3.0
            except DeadlockError:
                tot += tl * 3.0
        v = tot / len(test)
        if v < best_v:
            best_name, best_v = name, v
    return best_name, best_v


def recompute(path):
    """统一有限口径重算该 dump 每个种子的 fte_tb + 完成数。"""
    d = json.load(open(path, encoding="utf-8"))
    meta = d["meta"]
    mode = meta["mode"]
    rod = bool(meta.get("realloc_on_deplete", 1))
    # agent_r 的 lose 开关：历史 dump 无该字段时回退 1（旧语义），保证可复现。
    lf = bool(meta.get("lose_filter", 1))
    # gap 终端口径：历史 dump 无该字段时回退 0（旧口径），保证逐位可复现。
    # 设置模块级开关，gp_core._t_gap 读它，与训练侧口径保持一致。
    gp.GAP_SYM = int(meta.get("gap_sym", 0))
    filt = FILTERS[meta.get("filter", "feasible")]
    test = build_test(meta)
    vals, oks, seeds = [], [], []
    arch = meta.get("arch", "single")
    for r in d["runs"]:
        if "train_best_src_p" in r:
            if arch == "cogp":          # CoGP：ASH 智能体级
                pol = (gp.make_policy(parse_src(r["train_best_src_p"]), scope="task"),
                       gp.make_policy(parse_src(r["train_best_src_a"]), scope="agent"))
            else:                       # 旧双树 CCGA：树 A 配对级
                pol = (gp.make_policy(parse_src(r["train_best_src_p"]), scope="task"),
                       gp.make_policy(parse_src(r["train_best_src_a"]), scope="pair"))
        else:
            tree = parse_src(r["train_best_src"])
            pol = gp.make_policy(tree)
        tot, ok = 0.0, 0
        for ins in test:
            tl = finite_tl(ins)
            try:
                sim = Simulator(ins, pol, filter_=filt, mode=mode,
                                wait_strategy="stay", arch=arch,
                                realloc_on_deplete=rod, lose_filter=lf)
                res = sim.run(time_limit=tl)
                if res.completed_all:
                    ok += 1
                    tot += res.makespan
                else:
                    tot += tl * 3.0
            except DeadlockError:
                tot += tl * 3.0
        vals.append(tot / len(test))
        oks.append(ok)
        seeds.append(r["seed"])
    best_name, best_test = compute_baseline(filt, mode, rod, test, lf)
    return {"mode": mode, "pop": meta["pop"], "gen": meta["gen"],
            "seeds": seeds, "vals": vals, "oks": oks, "n_test": len(test),
            "raw_fte": [r["fte_tb"] for r in d["runs"]], "path": path,
            "baseline_name": best_name, "baseline": best_test}


def show_layer(tag, base, new, baseline=None):
    """打印一层对比：new vs base（越小越好）。"""
    a, b = base["vals"], new["vals"]
    if len(a) != len(b):
        print("  [跳过] %s：两组种子数不同 (%s vs %s)" % (tag, len(a), len(b)))
        return
    t, sig, df = paired_t(b, a)
    imp = (1 - mean(b) / mean(a)) * 100
    wins = sum(1 for x, y in zip(b, a) if x < y)
    print("  %s" % tag)
    print("    基准 %-16s 均值 %8.1f  中位 %8.1f  sd %7.1f  完成 %.1f/%d"
          % (base["mode"] + " %d/%d" % (base["pop"], base["gen"]),
             mean(a), median(a), stdev(a), mean(base["oks"]), base["n_test"]))
    print("    新   %-16s 均值 %8.1f  中位 %8.1f  sd %7.1f  完成 %.1f/%d"
          % (new["mode"] + " %d/%d" % (new["pop"], new["gen"]),
             mean(b), median(b), stdev(b), mean(new["oks"]), new["n_test"]))
    print("    改善 %.1f%%   新更优种子 %d/%d   %s"
          % (imp, wins, len(b),
             "配对 t(%d)=%.3f -> %s (临界 %.3f)"
             % (df, t, "显著" if sig else "不显著",
                T_CRIT_05.get(df, 2.0))))
    bn, bv = new.get("baseline_name"), new.get("baseline")
    an, av = base.get("baseline_name"), base.get("baseline")
    if bv and av:
        print("    最佳手工基线：基准 %s %.1f -> %.0f%%  新 %s %.1f -> %.0f%%"
              % (an, av, mean(a) / av * 100,
                 bn, bv, mean(b) / bv * 100))
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", nargs="*", default=None,
                    help="按 旧40/30, 重基线, A, B 顺序给出 dump 路径")
    args = ap.parse_args()
    if args.dumps:
        labels = ["旧 40/30", "重基线 200/50", "方式 A 200/50", "方式 B 200/50"]
        items = list(zip(labels, args.dumps))
    else:
        items = DEFAULT_DUMPS

    print("=" * 92)
    print("三层对比分析（统一有限口径重算 fte_tb，主指标=训练集最优/无冠军选择）")
    print("=" * 92)

    recs = {}
    for label, path in items:
        if not os.path.exists(path):
            print("  [缺失] %-18s -> %s" % (label, path))
            continue
        rec = recompute(path)
        recs[label] = rec
        print("\n  %s  (mode=%s, pop=%d gen=%d, 种子 %s)" %
              (label, rec["mode"], rec["pop"], rec["gen"], rec["seeds"]))
        print("    统一口径 fte_tb : %s" %
              "  ".join("%.1f" % v for v in rec["vals"]))
        print("    dump 原 fte_tb  : %s" %
              "  ".join(("%.1f" % v) if (v is not None and not math.isinf(v))
                       else str(v) for v in rec["raw_fte"]))
        print("    完成数          : %s / %d" %
              ("/".join(str(o) for o in rec["oks"]), rec["n_test"]))
        if rec["baseline"]:
            print("    本模式最佳基线  : %s %.1f" %
                  (rec["baseline_name"], rec["baseline"]))
        print("    均值 %.1f  中位 %.1f  sd %.1f" %
              (mean(rec["vals"]), median(rec["vals"]), stdev(rec["vals"])))

    print("\n" + "=" * 92)
    print("三层对比")
    print("=" * 92)
    old = recs.get("旧 40/30 agent") or recs.get("旧 40/30")
    reb = recs.get("重基线 200/50")
    a = recs.get("方式 A 200/50")
    b = recs.get("方式 B 200/50")

    if old and reb:
        show_layer("① pop 效应：旧 40/30 agent -> 重基线 200/50 agent",
                   old, reb)
    else:
        print("  [跳过] ① 缺旧基线或重基线 dump\n")

    for nm, x in (("A", a), ("B", b)):
        if reb and x:
            show_layer("② %s 边际价值：重基线 200/50 -> 方式 %s 200/50"
                       % (nm, nm), reb, x)
            show_layer("③ %s 新旧总提升：旧 40/30 agent -> 方式 %s 200/50"
                       % (nm, nm), old, x)
        else:
            print("  [跳过] 方式 %s：实验尚未完成（dump 未生成）\n" % nm)

    # ---- 双树对照（2026-11-29 方案）：唯一变量 = 单树 vs 双树+新终端 ----
    dual = recs.get("双树 A 100+100")
    if a and dual:
        show_layer("④ 双树边际价值：单树 A 200/50 -> 双树 A 100+100"
                   "（每代评估预算相同）", a, dual)
    elif dual and reb:
        show_layer("④ 双树 vs 重基线 200/50 agent", reb, dual)
    else:
        print("  [跳过] ④ 双树：实验尚未完成（dump 未生成）\n")

    # ---- CoGP（2026-11-30）：⑤ 相对旧机制 / ⑥ Lexicase vs Tournament ----
    cogp_l = recs.get("CoGP lexicase")
    cogp_t = recs.get("CoGP tournament")
    if reb and cogp_l:
        show_layer("⑤ CoGP lexicase vs 重基线 200/50 agent（相对最开始机制）",
                   reb, cogp_l)
    if dual and cogp_l:
        show_layer("⑤ CoGP lexicase vs 双树 CCGA（ASH 智能体级 vs 配对级）",
                   dual, cogp_l)
    if cogp_t and cogp_l:
        show_layer("⑥ Lexicase vs Tournament（同 CoGP 架构，仅选择算子不同）",
                   cogp_t, cogp_l)
    if not (cogp_l and cogp_t):
        print("  [跳过] ⑤⑥ CoGP：实验尚未完成（dump 未生成）\n")


if __name__ == "__main__":
    main()
