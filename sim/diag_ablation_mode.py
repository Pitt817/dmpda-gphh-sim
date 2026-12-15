"""决策机制消融配对分析：paper(15)+带灭火剂条件下 agent_r vs agent。

两组都用 paper 终端、都 filter=none、都带灭火剂、都 200/50、6 训练+2 测试、种子1-5。
唯一变量 = 决策机制 agent(任务完成才决策) vs agent_r(额外受控局部改派)。

公平评测：把两组各 5 棵冠军树放到【同一批带灭火剂实例】上，
各自用自己练出来的机制评测(agent_r 树走 agent_r 模式, agent 树走 agent 模式)——
比的是"整套方案"的真实表现。统计 makespan/完成率/耗尽/补给/联盟规模/改派次数。
不比训练适应度——搜索空间不同(改派改变可达策略集)，best_fit 不可直接比。

只读结果 json，不改核心代码、不改灭火剂参数。
"""
import json, math, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import build_filter
import gp_core as gp

PAPER = list(gp.PAPER_TERM_NAMES)          # 15
NS = {'add': gp.add, 'sub': gp.sub, 'mul': gp.mul, 'pdiv': gp.pdiv,
      'max': max, 'min': min}
ART = '../.workbuddy/artifacts/'


def mkpolicy(src):
    fn = eval(f"lambda {', '.join(PAPER)}: {src}", NS)
    def pol(sim, k, j, t):
        return gp.scores_of(fn, sim, k, j, t, PAPER)
    return pol


def load_trees():
    ar, ag = [], []
    d = json.load(open(ART + 'gp_ablation_paper_agent_r_s15.json', encoding='utf-8'))
    assert d.get('term_set') == 'paper' and d.get('mode') == 'agent_r'
    for r in d['results']:
        ar.append((r['seed'], r['src']))
    d = json.load(open(ART + 'gp_ablation_paper_s15.json', encoding='utf-8'))
    assert d.get('term_set') == 'paper', d.get('term_set')
    for r in d['results']:
        ag.append((r['seed'], r['src']))
    return sorted(ar), sorted(ag)


def tl_of(ins):
    return 3.0 * max(ins.t0) + 5000.0


EVAL = [gen_instance(M=20, N=30, abi_var='S', gamma_level='L',
                     rho=1.0, seed=s) for s in range(1, 9)]
FILTER = build_filter('none')


def eval_policy(pol, mode):
    oks, spans, deps, refs, coals, reds = 0, [], 0, 0, [], 0
    for ins in EVAL:
        tl = tl_of(ins)
        sim = Simulator(ins, pol, filter_=FILTER, mode=mode,
                        wait_strategy='stay', phi=10, paper_fail=True,
                        lose_filter=(mode == 'agent_r'))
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
        reds += getattr(r, 'n_redirect', 0)
        if r.collab_sizes:
            coals.append(st.mean(r.collab_sizes))
    return dict(ok=oks, mean_ms=round(st.mean(spans), 1),
                dep=deps, ref=refs,
                coal=round(st.mean(coals), 2) if coals else 0,
                redirect=reds)


def _betacf(a, b, x):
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
    ar, ag = load_trees()
    print(f'A组(agent_r) 种子: {[s for s, _ in ar]}')
    print(f'B组(agent)   种子: {[s for s, _ in ag]}')
    common = sorted(set(s for s, _ in ar) & set(s for s, _ in ag))
    print(f'可配对种子: {common}')

    ares, bres = {}, {}
    print('\n=== 逐种子评测（同一批8个带灭火剂实例，各用自己的机制，失败按3×时限惩罚）===')
    for seed, src in ar:
        r = eval_policy(mkpolicy(src), 'agent_r')
        ares[seed] = r
        print(f'  A agent_r s{seed}: ok={r["ok"]}/8 ms={r["mean_ms"]:>8} '
              f'dep={r["dep"]:>4} ref={r["ref"]:>4} coal={r["coal"]:>5} redirect={r["redirect"]:>5}')
    for seed, src in ag:
        r = eval_policy(mkpolicy(src), 'agent')
        bres[seed] = r
        print(f'  B agent   s{seed}: ok={r["ok"]}/8 ms={r["mean_ms"]:>8} '
              f'dep={r["dep"]:>4} ref={r["ref"]:>4} coal={r["coal"]:>5} redirect={r["redirect"]:>5}')

    if not common:
        print('\n配对失败：无共同种子。')
        return

    print('\n=== 同种子配对差（A − B，负数=agent_r更好）===')
    stats_out = {}
    for key in ['mean_ms', 'dep', 'ref', 'coal', 'ok', 'redirect']:
        diffs = [ares[s][key] - bres[s][key] for s in common]
        m, t, p, dz = paired_t(diffs)
        stats_out[key] = (diffs, m, t, p, dz)
        sig = '显著' if p < 0.05 else '不显著'
        print(f'  {key:8s}: 差 {" ".join(f"{d:+.1f}" for d in diffs)} '
              f'| 均值={m:+.2f} sd={st.stdev(diffs) if len(diffs)>1 else 0:.2f} '
              f't={t:.2f} p={p:.3f} dz={dz:.2f} [{sig}]')

    print('\n=== 组间均值±标准差 ===')
    for key in ['mean_ms', 'dep', 'ref', 'coal', 'ok', 'redirect']:
        av = [ares[s][key] for s in common]
        bv = [bres[s][key] for s in common]
        print(f'  {key:8s}: agent_r={st.mean(av):.2f}±{st.stdev(av) if len(av)>1 else 0:.2f}  '
              f'agent={st.mean(bv):.2f}±{st.stdev(bv) if len(bv)>1 else 0:.2f}')

    plot_results(stats_out, ares, bres, common)


def plot_results(stats_out, ares, bres, common):
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    metrics = ['mean_ms', 'dep', 'ref', 'coal', 'redirect']
    labels = ['平均makespan', '耗尽次数', '补给次数', '联盟规模', '改派次数']
    fig, axes = plt.subplots(1, 5, figsize=(19, 4))
    for ax, key, lab in zip(axes, metrics, labels):
        diffs, m, t, p, dz = stats_out[key]
        x = list(range(1, len(diffs) + 1))
        ax.axhline(0, color='gray', ls='--', lw=1)
        ax.plot(x, diffs, 'o-', color='#4C72B0')
        ax.axhline(m, color='#C44E52', ls='-', lw=1.5, label=f'均值={m:+.1f}')
        ax.set_title(f'{lab}\np={p:.3f} {"不显著" if p>=0.05 else "显著"}', fontsize=11)
        ax.set_xticks(x)
        ax.set_xlabel('种子')
        ax.legend(fontsize=8)
    fig.suptitle('决策机制消融配对差（负数=agent_r更好，5种子）', fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(ART + '机制消融_配对差.png', dpi=130)
    plt.close(fig)

    # 改派次数逐种子对比柱状图
    seeds = common
    x = list(range(len(seeds)))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([i - w/2 for i in x], [ares[s]['redirect'] for s in seeds], w,
           label='agent_r', color='#4C72B0')
    ax.bar([i + w/2 for i in x], [bres[s]['redirect'] for s in seeds], w,
           label='agent', color='#DD8452')
    ax.set_xticks(x)
    ax.set_xticklabels([f'种子{s}' for s in seeds])
    ax.set_ylabel('8个实例的改派总次数')
    ax.set_title('受控局部改派是否真的触发（agent_r vs agent）')
    ax.legend()
    fig.tight_layout()
    fig.savefig(ART + '机制消融_改派次数.png', dpi=130)
    plt.close(fig)
    print('\n图已保存: 机制消融_配对差.png / 机制消融_改派次数.png')


if __name__ == '__main__':
    main()
