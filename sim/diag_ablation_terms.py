"""终端消融配对分析：paper_ext(19,含4余剂终端) vs paper(15,不含)。

两组都在带灭火剂条件下训练、filter=none、200/50、同种子的训练/测试实例。
唯一变量 = 那 4 个余剂终端(grem/t_rem/cover/refill_cost)。

公平评测：把两组各 5 棵冠军树放到【同一批带灭火剂实例】上比
makespan / 完成率 / 耗尽次数 / 补给次数 / 联盟规模，做同种子配对。
不能直接比训练适应度——终端集不同=搜索空间不同，best_fit 不可比。

区分两种可能：
  - 终端真有用：paper_ext 冠军在带灭火剂实例上明显更好、耗尽更少；
  - GP 没学会用：冠军树里余剂终端出现频率低，或频率高但表现无差异。

只读结果 json，不改核心代码、不改灭火剂参数。
"""
import json, math, re, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import build_filter
import gp_core as gp

PAPER = list(gp.PAPER_TERM_NAMES)          # 15
PAPER_EXT = list(gp.PAPER_EXT_TERM_NAMES)  # 19
NS = {'add': gp.add, 'sub': gp.sub, 'mul': gp.mul, 'pdiv': gp.pdiv,
      'max': max, 'min': min}
ART = '../.workbuddy/artifacts/'


def mkpolicy(src, terms):
    """用树自己的终端名单重建 policy——两组名单不同，必须各自重建。"""
    fn = eval(f"lambda {', '.join(terms)}: {src}", NS)
    def pol(sim, k, j, t):
        return gp.scores_of(fn, sim, k, j, t, terms)
    return pol


def load_trees():
    a = []
    for p in ['gp_coalition_res_200x50.json', 'gp_ablation_paperext_s45.json']:
        d = json.load(open(ART + p, encoding='utf-8'))
        assert d.get('term_set') == 'paper_ext', (p, d.get('term_set'))
        for r in d['results']:
            a.append((r['seed'], r['src']))
    b = []
    d = json.load(open(ART + 'gp_ablation_paper_s15.json', encoding='utf-8'))
    assert d.get('term_set') == 'paper', d.get('term_set')
    for r in d['results']:
        b.append((r['seed'], r['src']))
    return sorted(a), sorted(b)


def tl_of(ins):
    return 3.0 * max(ins.t0) + 5000.0


# 同一批带灭火剂实例：训练 seed1-6 + 测试 seed7-8，两组树都跑这 8 个
EVAL = [gen_instance(M=20, N=30, abi_var='S', gamma_level='L',
                     rho=1.0, seed=s) for s in range(1, 9)]
FILTER = build_filter('none')


def eval_policy(pol):
    oks, spans, deps, refs, coals = 0, [], 0, 0, []
    for ins in EVAL:
        tl = tl_of(ins)
        sim = Simulator(ins, pol, filter_=FILTER, mode='agent',
                        wait_strategy='stay', phi=10, paper_fail=True)
        try:
            r = sim.run(time_limit=tl)
        except DeadlockError:
            spans.append(tl * 3)
            continue
        if r.completed_all:
            oks += 1
        spans.append(r.makespan if r.completed_all else tl * 3)
        deps += r.n_deplete
        refs += r.n_refill
        if r.collab_sizes:
            coals.append(st.mean(r.collab_sizes))
    return dict(ok=oks, mean_ms=round(st.mean(spans), 1),
                dep=deps, ref=refs,
                coal=round(st.mean(coals), 2) if coals else 0)


def term_freq(src, terms):
    return {n: len(re.findall(r'\b' + re.escape(n) + r'\b', src))
            for n in terms}


def _betacf(a, b, x):
    """正则不完全 beta 的连分数（Numerical Recipes），用于算 t 分布 p 值。"""
    MAXIT, EPS, FPMIN = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN: d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS: break
    return h


def _betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1 - x) / b


def t_pvalue_two_sided(t, df):
    """t 分布双侧 p 值。"""
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def paired_t(diffs):
    """配对 t：返回 (均值差, t, 双侧p, Cohen_dz)。"""
    n = len(diffs)
    if n < 2:
        return float('nan'), float('nan'), float('nan'), float('nan')
    m = st.mean(diffs)
    sd = st.stdev(diffs)
    if sd == 0:
        return m, float('inf') if m != 0 else 0.0, 0.0, float('inf')
    t = m / (sd / math.sqrt(n))
    return m, t, t_pvalue_two_sided(t, n - 1), t / math.sqrt(n)


def main():
    a, b = load_trees()
    print(f'A组(paper_ext) 种子: {[s for s, _ in a]}')
    print(f'B组(paper)     种子: {[s for s, _ in b]}')
    common = sorted(set(s for s, _ in a) & set(s for s, _ in b))
    print(f'可配对种子: {common}')

    ares, bres = {}, {}
    print('\n=== 逐种子评测（同一批8个带灭火剂实例，失败按3×时限惩罚）===')
    for seed, src in a:
        r = eval_policy(mkpolicy(src, PAPER_EXT))
        ares[seed] = r
        print(f'  A paper_ext s{seed}: ok={r["ok"]}/8 ms={r["mean_ms"]:>8} '
              f'dep={r["dep"]:>4} ref={r["ref"]:>4} coal={r["coal"]}')
    for seed, src in b:
        r = eval_policy(mkpolicy(src, PAPER))
        bres[seed] = r
        print(f'  B paper     s{seed}: ok={r["ok"]}/8 ms={r["mean_ms"]:>8} '
              f'dep={r["dep"]:>4} ref={r["ref"]:>4} coal={r["coal"]}')

    if not common:
        print('\nB组未跑完，配对分析待续。')
        return

    print('\n=== 同种子配对差（A − B，负数=A更好）===')
    stats_out = {}
    for key in ['mean_ms', 'dep', 'ref', 'coal', 'ok']:
        diffs = [ares[s][key] - bres[s][key] for s in common]
        m, t, p, dz = paired_t(diffs)
        stats_out[key] = (diffs, m, t, p, dz)
        sig = '显著' if p < 0.05 else '不显著'
        print(f'  {key:8s}: 配对差 {" ".join(f"{d:+.1f}" for d in diffs)} '
              f'| 均值={m:+.2f} sd={st.stdev(diffs) if len(diffs)>1 else 0:.2f} '
              f't={t:.2f} p={p:.3f} dz={dz:.2f} [{sig}]')

    print('\n=== 组间均值±标准差 ===')
    for key in ['mean_ms', 'dep', 'ref', 'coal', 'ok']:
        av = [ares[s][key] for s in common]
        bv = [bres[s][key] for s in common]
        print(f'  {key:8s}: A={st.mean(av):.2f}±{st.stdev(av) if len(av)>1 else 0:.2f}  '
              f'B={st.mean(bv):.2f}±{st.stdev(bv) if len(bv)>1 else 0:.2f}')

    print('\n=== 余剂终端出现频率（A组冠军树 src）===')
    extra = PAPER_EXT[len(PAPER):]
    src_by_seed = dict(a)
    for seed in sorted(src_by_seed):
        f = term_freq(src_by_seed[seed], PAPER_EXT)
        used = {k: v for k, v in f.items() if v > 0}
        ex = {k: used.get(k, 0) for k in extra}
        print(f'  s{seed}: 用{len(used)}种终端, 余剂4终端={ex}, '
              f'余剂合计={sum(ex.values())}')

    plot_results(stats_out, ares, bres, common, extra, src_by_seed)


def plot_results(stats_out, ares, bres, common, extra, src_by_seed):
    """两张图：配对差(含0线) + 余剂终端出现频率堆叠柱状图。"""
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 图1：四指标配对差，每对种子用线连，均值用点
    metrics = ['mean_ms', 'dep', 'ref', 'coal']
    labels = ['平均makespan', '耗尽次数', '补给次数', '联盟规模']
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, key, lab in zip(axes, metrics, labels):
        diffs, m, t, p, dz = stats_out[key]
        x = list(range(1, len(diffs) + 1))
        ax.axhline(0, color='gray', ls='--', lw=1)
        ax.plot(x, diffs, 'o-', color='#4C72B0', label='配对差(A−B)')
        ax.axhline(m, color='#C44E52', ls='-', lw=1.5, label=f'均值={m:+.1f}')
        ax.set_title(f'{lab}\np={p:.3f} {"不显著" if p>=0.05 else "显著"}', fontsize=11)
        ax.set_xticks(x)
        ax.set_xlabel('种子')
        ax.legend(fontsize=8)
    fig.suptitle('终端消融配对差（负数=paper_ext更好，5种子）', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(ART + '终端消融_配对差.png', dpi=130)
    plt.close(fig)

    # 图2：A组冠军树余剂终端出现次数（堆叠）
    seeds = sorted(src_by_seed)
    xpos = list(range(len(seeds)))
    bottom = [0] * len(seeds)
    colors = ['#4C72B0', '#DD8452', '#55A868', '#8172B3']
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, color in zip(extra, colors):
        vals = []
        for seed in seeds:
            f = term_freq(src_by_seed[seed], PAPER_EXT)
            vals.append(f.get(name, 0))
        ax.bar(xpos, vals, bottom=bottom, label=name, color=color)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(xpos)
    ax.set_xticklabels([f'种子{s}' for s in seeds])
    ax.set_ylabel('冠军树中出现次数')
    ax.set_title('paper_ext 冠军树中 4 个余剂终端的使用频率')
    ax.legend()
    fig.tight_layout()
    fig.savefig(ART + '终端消融_余剂终端频率.png', dpi=130)
    plt.close(fig)
    print('\n图已保存: 终端消融_配对差.png / 终端消融_余剂终端频率.png')


if __name__ == '__main__':
    main()
