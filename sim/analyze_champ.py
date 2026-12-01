# -*- coding: utf-8 -*-
"""
冠军选择的离线分析器（“一次进化，多次复算”）
============================================

为什么需要它
------------
`run_gphh.py --dump` 会把每个候选个体的**逐实例 makespan 向量**存下来。
有了这些向量，换冠军策略（改验证集大小、改训练集预筛位数 K）就只需要
重新做一次加权平均，**完全不用重新进化**——否则每试一组配置就是一整轮
GP（几十分钟），根本做不了参数扫描。

它回答两个问题
--------------
1. 验证集挑冠军到底有没有用？和"直接用训练集最优"比，差多少？
2. 赢家诅咒有多严重？随验证集大小 V 怎么变？（bootstrap 抽样子集）

三条参照线
----------
    oracle  用测试集挑冠军（作弊上界，永远最好）
    worst   用测试集挑最差（作弊下界）
    中间区域越窄，说明这一批候选个体本身差异越小。

用法
----
    python analyze_champ.py champ_dump.json
    python analyze_champ.py champ_dump.json --boot 200 --vsizes 2,4,8,16
"""

import argparse
import json
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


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


# 双尾 α=0.05 的 t 临界值，键为自由度
T_CRIT_05 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
             6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
             11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
             16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def paired_t(a, b):
    """配对 t 检验：检验 mean(a-b) 是否显著 ≠ 0。"""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n < 2:
        return 0.0, False, n - 1
    s = stdev(d)
    if s < 1e-12:
        return 0.0, False, n - 1
    t = mean(d) / (s / n ** 0.5)
    return t, abs(t) > T_CRIT_05.get(n - 1, 2.0), n - 1


class Bank:
    """某个种子的候选个体库：候选按训练集适应度升序存放（索引 0 = 训练集最优）。"""

    def __init__(self, rec, ntr, nv):
        self.cands = rec["cands"]
        self.ntr, self.nv = ntr, nv
        self.test_idx = list(range(ntr + nv, len(self.cands[0]["mspan"])))

    def test_of(self, c):
        return mean([c["mspan"][i] for i in self.test_idx])

    def pick(self, k, vsize=None, rng=None):
        """按冠军策略挑一个个体，返回它在测试集上的 makespan。

        k=0 且 vsize=None  -> 直接用训练集最优（无冠军选择）
        k>0                -> 先按训练集取前 k 个
        vsize=None         -> 用全部验证实例
        vsize=n<nv         -> bootstrap 抽 n 个验证实例（衡量赢家诅咒）
        """
        cands = self.cands[:k] if k else self.cands[:1]
        # 没有验证集时无法做冠军选择，直接取训练集顺序最优；
        # 否则 mean([]) 会 ZeroDivisionError（--n-val 0 是 run_gphh 默认值）。
        if self.nv <= 0:
            return self.test_of(cands[0])
        if vsize is None:
            val_idx = list(range(self.ntr, self.ntr + self.nv))
        else:
            val_idx = rng.sample(range(self.ntr, self.ntr + self.nv),
                                 min(vsize, self.nv))
        best = min(cands, key=lambda c: mean([c["mspan"][i] for i in val_idx]))
        return self.test_of(best)

    def oracle(self):
        return min(self.test_of(c) for c in self.cands)

    def worst(self):
        return max(self.test_of(c) for c in self.cands)


def summarize(vals):
    return mean(vals), median(vals), stdev(vals), max(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--boot", type=int, default=200,
                    help="每个 (K,V) 组合的 bootstrap 重抽样次数")
    ap.add_argument("--vsizes", default="",
                    help="要扫描的验证集大小，逗号分隔；缺省自动挑几个")
    ap.add_argument("--ks", default="", help="要扫描的预筛位数 K，逗号分隔")
    args = ap.parse_args()

    with open(args.dump, encoding="utf-8") as f:
        d = json.load(f)
    meta = d["meta"]
    ntr, nv = meta["n_train"], meta["n_val"]
    banks = [Bank(r, ntr, nv) for r in d["runs"] if r["cands"]]
    if not banks:
        print("落盘里没有候选数据（是不是忘了 --dump？）")
        return
    n_cand = min(len(b.cands) for b in banks)

    ks = [int(x) for x in args.ks.split(",") if x] or \
        [k for k in (1, 3, 5, 10, n_cand) if k <= n_cand]
    ks = sorted(set(ks))
    vs = [int(x) for x in args.vsizes.split(",") if x]
    if not vs:
        vs = sorted({v for v in (2, 4, 8, 16, 32, nv) if v <= nv}) or [nv]

    print("=" * 96)
    print("冠军选择离线分析（一次进化，多次复算）")
    print("=" * 96)
    print(f"  来源 {args.dump}")
    print(f"  训练 {ntr} / 验证 {nv} / 测试 {meta['n_test']}，"
          f"种群 {meta['pop']} 代数 {meta['gen']}，方式 {meta['mode']}")
    print(f"  种子 {len(banks)} 个，每种子的候选（已按训练集适应度升序）"
          f"最少 {n_cand} 个，进化耗时 {meta['elapsed']:.0f}s")
    if nv == 0:
        print("  注意：本 dump 无验证集；B 行与两项扫描退化为训练集最优，"
              "不能用于评价冠军选择。")

    # ---------------- 三条参照线 ---------------- #
    orc = [b.oracle() for b in banks]
    wrs = [b.worst() for b in banks]
    base = [b.test_of(b.cands[0]) for b in banks]     # 无冠军选择 = 训练集最优
    bm, bmed, bsd, bmx = summarize(base)
    print()
    print(f"  参照：训练集最优（无冠军选择） 均值 {bm:.1f}  中位数 {bmed:.1f}")
    print(f"       oracle（用测试集挑）      均值 {mean(orc):.1f}")
    print(f"       worst （用测试集挑最差）  均值 {mean(wrs):.1f}")
    print("        -> 候选池本身的上下界，实际策略应落在两者之间")

    # ---------------- 对基线的显著性（论文真正要用的一行） ---------------- #
    bname, bval = min(d["baselines"].items(), key=lambda kv: kv[1]["test"])
    bs = bval["test"]
    bvec = [b.pick(n_cand) for b in banks]          # B：验证集挑冠军
    print()
    print("-" * 96)
    print(f"对最佳手工基线 {bname}（测试 {bs:.1f}）的显著性检验")
    print("-" * 96)
    print(f"  {'冠军挑法':<22}{'均值':>11}{'中位数':>10}{'标准差':>10}"
          f"{'相对基线':>10}{'胜出种子':>10}{'配对 t 检验':>22}")
    print("  " + "-" * 88)
    for tag, vec in (("A 训练集最优", base), ("B 验证集挑冠军", bvec)):
        t, sig, df = paired_t(vec, [bs] * len(vec))
        wins = sum(1 for x in vec if x < bs)
        verdict = "显著" if sig else "不显著"
        tstr = "t(%d)=%.3f %s" % (df, t, verdict)
        print("  %-20s%11.1f%10.1f%10.1f%9.0f%%%10s%22s"
              % (tag, mean(vec), median(vec), stdev(vec),
                 mean(vec) / bs * 100, "%d/%d" % (wins, len(vec)), tstr))

    # ---------------- 全验证集：预筛位数 K 的扫描 ---------------- #
    print()
    print("-" * 96)
    print("扫描 1：用全部验证实例挑冠军，改变训练集预筛位数 K")
    print("-" * 96)
    print(f"  {'K':>5}{'候选数占比':>11}{'测试均值':>12}{'中位数':>11}"
          f"{'标准差':>10}{'最差':>12}{'相对无选择':>12}")
    print("  " + "-" * 73)
    for k in [0] + ks:
        vals = [b.pick(k) for b in banks]
        m, md, sd, mx = summarize(vals)
        rel = (1 - m / bm) * 100 if bm else 0
        tag = "无选择" if k == 0 else f"{k / n_cand * 100:.0f}%"
        print(f"  {k:>5}{tag:>11}{m:>12.1f}{md:>11.1f}{sd:>10.1f}"
              f"{mx:>12.1f}{rel:>11.1f}%")

    # ---------------- 赢家诅咒：验证集大小 V 的扫描 ---------------- #
    print()
    print("-" * 96)
    print(f"扫描 2：赢家诅咒 vs 验证集大小 V（每格 {args.boot} 次 bootstrap 抽样）")
    print("-" * 96)
    print("  K=不限（最容易踩坑的设置）；越小 V 越容易选到'运气好'的平庸个体")
    print()
    print(f"  {'V':>5}{'测试均值':>12}{'中位数':>11}{'抽样标准差':>12}"
          f"{'相对无选择':>12}{'选中训练集最优的比例':>22}")
    print("  " + "-" * 74)
    rng = random.Random(0)
    for v in vs:
        draws = []
        same = 0
        for b in banks:
            for _ in range(args.boot):
                res = b.pick(n_cand, vsize=v, rng=rng)
                draws.append(res)
                # 是否和"直接用训练集最优"选中同一个个体
                tb = b.test_of(b.cands[0])
                if abs(res - tb) < 1e-9:
                    same += 1
        m, md, sd, _ = summarize(draws)
        rel = (1 - m / bm) * 100 if bm else 0
        print(f"  {v:>5}{m:>12.1f}{md:>11.1f}{sd:>12.1f}{rel:>11.1f}%"
              f"{same / len(draws) * 100:>21.1f}%")

    print()
    print("  判读：V 很小时若均值明显**高于**'无选择'基线（相对无选择为正），")
    print("        就是赢家诅咒——验证集太小，挑出来的是抽样噪声而非真本事；")
    print("        随 V 增大该值转负并收敛，说明验证集够大，冠军选择开始起正作用。")


if __name__ == "__main__":
    main()
