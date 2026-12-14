"""从带灭火剂 200/50 结果画收敛曲线 + 终端使用频率图。

只读结果 JSON，不改核心代码、不重跑实验。
输出三张 PNG 到 .workbuddy/artifacts/：
  1. 收敛曲线_带灭火剂_sofar.png   —— 三种子 so_far 历史最优下降
  2. 进化适应度_带灭火剂_best_mean_worst.png —— 每代 best/mean/worst
  3. 终端使用频率_带灭火剂.png —— 三种子最终冠军树终端频率
"""
import json, re, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gp_core as gp

gp.TERM_SET = 'paper_ext'
gp.GAP_SYM = 1
gp.REL_SYM = 1
names = gp.active_term_names()

OUT = '../.workbuddy/artifacts'
os.makedirs(OUT, exist_ok=True)
d = json.load(open('../.workbuddy/artifacts/gp_coalition_res_200x50.json', encoding='utf-8'))
results = d['results']

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
COLORS = ['#d62728', '#1f77b4', '#2ca02c']  # 红/蓝/绿

# 图1：so_far 收敛曲线
fig, ax = plt.subplots(figsize=(9, 5.5))
for r, c in zip(results, COLORS):
    h = r['history']
    gens = [x[0] for x in h]
    sofar = [x[4] for x in h]
    ax.plot(gens, sofar, '-o', color=c, ms=3, lw=1.8, label=f"种子 {r['seed']}")
ax.set_xlabel('进化代数', fontsize=12)
ax.set_ylabel('历史最优适应度（越小越好）', fontsize=12)
ax.set_title('带灭火剂 GP 收敛曲线（so_far，200/50）', fontsize=14)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
p1 = f'{OUT}/收敛曲线_带灭火剂_sofar.png'
fig.savefig(p1, dpi=150)
plt.close(fig)

# 图2：每代 best/mean/worst（三个子图）
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=False)
for ax, r, c in zip(axes, results, COLORS):
    h = r['history']
    gens = [x[0] for x in h]
    best = [x[1] for x in h]
    mean = [x[2] for x in h]
    worst = [x[3] for x in h]
    ax.plot(gens, best, '-', color='#d62728', lw=1.8, label='best')
    ax.plot(gens, mean, '-', color='#1f77b4', lw=1.5, label='mean')
    ax.plot(gens, worst, '-', color='#888888', lw=1.2, label='worst')
    ax.set_title(f"种子 {r['seed']}", fontsize=12)
    ax.set_xlabel('代数', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
axes[0].set_ylabel('适应度（makespan，越小越好）', fontsize=11)
fig.suptitle('带灭火剂 GP 每代适应度分布（best/mean/worst）', fontsize=14)
fig.tight_layout()
p2 = f'{OUT}/进化适应度_带灭火剂_best_mean_worst.png'
fig.savefig(p2, dpi=150)
plt.close(fig)

# 图3：终端使用频率（三种子分组柱状）
freq = {}
for r in results:
    src = r['src']
    cnt = {n: len(re.findall(r'\b' + re.escape(n) + r'\b', src)) for n in names}
    freq[r['seed']] = cnt
used = [n for n in names if any(freq[r['seed']][n] > 0 for r in results)]
used.sort(key=lambda n: -sum(freq[r['seed']][n] for r in results))
x = range(len(used))
w = 0.26
fig, ax = plt.subplots(figsize=(13, 5.5))
for i, (r, c) in enumerate(zip(results, COLORS)):
    vals = [freq[r['seed']][n] for n in used]
    ax.bar([j + (i - 1) * w for j in x], vals, w, color=c, label=f"种子 {r['seed']}")
ax.set_xticks(list(x))
ax.set_xticklabels(used, rotation=45, ha='right', fontsize=10)
ax.set_ylabel('冠军树中该终端出现次数', fontsize=12)
ax.set_title('带灭火剂 200/50 冠军树终端使用频率（三种子）', fontsize=14)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
p3 = f'{OUT}/终端使用频率_带灭火剂.png'
fig.savefig(p3, dpi=150)
plt.close(fig)

# 收敛论证量化输出
print('=== 收敛量化指标 ===')
for r in results:
    h = r['history']
    sofar = [x[4] for x in h]
    best = [x[1] for x in h]
    mean = [x[2] for x in h]
    c = r['convergence']
    plateau_start = h[c['hit_gen_first_best'] - 1][0] if c['hit_gen_first_best'] else 1
    print(f"种子{r['seed']}: 首代best={best[0]:.0f} 末代best={best[-1]:.0f} "
          f"首代mean={mean[0]:.0f} 末代mean={mean[-1]:.0f} "
          f"sofar终值={sofar[-1]:.1f} 首次最优代={c['hit_gen_first_best']} "
          f"平台长={c['plateau_len']} 末10代改善={c['tail_improve_rel']:.4%} "
          f"不同适应度值={c['n_distinct_sofar']} 收敛={c['converged_lt1pct']}")

print('\n=== 终端覆盖 ===')
for r in results:
    cnt = freq[r['seed']]
    used_n = [n for n in names if cnt[n] > 0]
    res_terms = [n for n in used_n if n in ('grem', 't_rem', 'cover', 'refill_cost')]
    print(f"种子{r['seed']}: 用到 {len(used_n)}/19 种终端，其中余剂终端 {res_terms}")

print('\nimages:', p1, p2, p3, sep='\n  ')
