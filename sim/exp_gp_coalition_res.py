"""验证：带灭火剂资源约束时，GP 能否学到聚联盟 + 余剂管理撑起大场景。

与 exp_gp_coalition_none.py 的唯一机制差异：灭火剂开（用原始 B/r/tau），
终端集改 paper_ext（原文15 + grem/t_rem/cover/refill_cost 四个余剂终端），
让 GP 能看到余剂、学会补给决策。其余配置完全相同，构成单变量对照：
- 过滤器：none（identity），不用 feasible 抹平。
- 灭火剂：开，B∈[80,120] r∈[0.08,0.20] τ∈[5,15]，真实触发 DEPLETE/REFILL。
- 终端集：paper_ext（19 个终端，含 4 个余剂终端）。

判据（老师批语 v3 口径）：收敛后再看冠军树的多样性与迁移完成率。
必须做证伪：手工规则若与冠军树同结果，则不是 GP 学到的。
每个种子跑完立即增量写盘，避免长跑中断丢失全部结果。

终端消融（2026-12-15 新增 --term-set）：paper(15) vs paper_ext(19) 在同样
带灭火剂配置下各跑 5 种子，检验 4 个余剂终端是否真有用。两组唯一变量是终端集，
其余（灭火剂/filter/规模/实例/种子）全同，可配对比较。

策略对照（2026-12-15 新增 --mode）：paper(15)+带灭火剂下 agent_r（受控局部改派）
vs agent（论文基线），唯一变量是策略模式，其余全同，可与 B 组(paper+agent)配对。
agent_r 是单树模式；paper 集无 lose 终端，故 lose_filter 固定 True（模板硬过滤），
保持历史语义，不把失守判断交给 GP。
"""
import sys, os, time, json, argparse, statistics
sys.path.insert(0, '.')
from dmpda_instance import gen_instance
from dmpda_sim import Simulator, DeadlockError
from policies import build_filter, fifo, nearest, min_projected_ct, max_gap
import gp_core as gp
from gphh import GPHH, GPHHConfig


def tl_of(ins):
    return 3.0 * max(ins.t0) + 5000.0


def make_instances(n_train, n_test):
    """带灭火剂：直接用原始实例（B/r/tau 为默认区间），不做任何放大。"""
    return [gen_instance(M=20, N=30, abi_var='S', gamma_level='L',
                         rho=1.0, seed=s)
            for s in range(1, n_train + n_test + 1)]


def eval_policy(pol, instances, filter_, phi=10, mode='agent'):
    """返回 (完成数, 平均makespan[未完成按tl*3], 平均联盟规模, 逐实例makespan)。"""
    ok = 0
    spans, coal, detail = [], [], []
    for ins in instances:
        tl = tl_of(ins)
        sim = Simulator(ins, pol, filter_=filter_, mode=mode,
                        wait_strategy='stay', phi=phi, paper_fail=True)
        try:
            r = sim.run(time_limit=tl)
        except DeadlockError:
            spans.append(tl * 3.0)
            detail.append(round(tl * 3.0, 2))
            continue
        ms = r.makespan if r.completed_all else tl * 3.0
        if r.completed_all:
            ok += 1
        spans.append(ms)
        detail.append(round(ms, 2))
        coal.append(statistics.mean(r.collab_sizes) if r.collab_sizes else 0)
    return ok, statistics.mean(spans), (statistics.mean(coal) if coal else 0), detail


def eval_tree(tree, instances, filter_, phi=10, mode='agent'):
    return eval_policy(gp.make_policy(tree), instances, filter_, phi, mode)


def convergence(history, tail=10):
    if not history:
        return {}
    sofar = [h['so_far'] for h in history]
    n = len(sofar)
    k = min(tail, n)
    tail_vals = sofar[-k:]
    first, last = tail_vals[0], tail_vals[-1]
    improve = first - last
    rel = improve / first if first else 0.0
    final = sofar[-1]
    hit = next((i + 1 for i, v in enumerate(sofar) if v <= final + 1e-6), n)
    return {
        'gens': n, 'tail': k,
        'tail_first_sofar': round(first, 2),
        'tail_last_sofar': round(last, 2),
        'tail_improve': round(improve, 2),
        'tail_improve_rel': round(rel, 6),
        'converged_lt1pct': bool(rel < 0.01),
        'hit_gen_first_best': hit,
        'plateau_len': n - hit,
        'n_distinct_sofar': len(set(round(v, 6) for v in sofar)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', type=int, default=200)
    ap.add_argument('--gen', type=int, default=50)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--n-train', type=int, default=6)
    ap.add_argument('--n-test', type=int, default=2)
    ap.add_argument('--test-ns', type=int, nargs='+', default=[30, 100, 300, 500])
    ap.add_argument('--out', default='../.workbuddy/artifacts/gp_coalition_res_200x50.json')
    ap.add_argument('--seed-start', type=int, default=1)
    ap.add_argument('--term-set', choices=['paper', 'paper_ext'], default='paper_ext',
                    help='paper=原文15终端(无余剂), paper_ext=原文15+4个余剂终端。'
                         '终端消融实验唯一变量，其余配置必须相同。')
    ap.add_argument('--mode', default='agent', choices=['agent', 'agent_r'],
                    help='策略模式：agent=论文基线, agent_r=agent+受控局部改派。'
                         '策略对照唯一变量，其余配置必须相同。')
    args = ap.parse_args()

    gp.TERM_SET = args.term_set
    gp.GAP_SYM = 1
    gp.REL_SYM = 1
    filter_ = build_filter('none')   # 关键：去掉 feasible 抹平

    out = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    def flush(results):
        json.dump({'config': vars(args), 'term_set': args.term_set, 'nores': False,
                   'filter': 'none', 'mode': args.mode, 'results': results},
                  open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    results = []
    pool = make_instances(args.n_train, args.n_test)
    train = pool[:args.n_train]
    test = pool[args.n_train:args.n_train + args.n_test]

    for sd in range(args.seed_start, args.seed_start + args.seeds):
        t0 = time.time()
        cfg = GPHHConfig(pop_size=args.pop, generations=args.gen, mode=args.mode,
                         seed=sd, filter_phi=10, champ_top=3, lose_filter=True)
        g = GPHH(train=train, test=test, filter_=filter_, cfg=cfg)
        res = g.run(verbose=False)
        champ = res.best_tree

        tr_ok, tr_span, tr_coal, tr_detail = eval_tree(champ, train, filter_, mode=args.mode)
        te_ok, te_span, te_coal, te_detail = eval_tree(champ, test, filter_, mode=args.mode)
        full_hist = [[h['gen'], h['best'], h['mean'], h['worst'], h['so_far']]
                     for h in res.history]
        conv = convergence(res.history)

        # 证伪：手工规则，看是否与冠军树同结果。若逐实例 makespan 完全一致，
        # 说明策略打分仍被抹平，不能认定 GP 学到了聚联盟。
        falsify = {'champ': tr_detail}
        for tag, pol in [('fifo', fifo), ('nearest', nearest),
                         ('minprojct', min_projected_ct), ('maxgap', max_gap)]:
            _, _, _, d = eval_policy(pol, train, filter_, mode=args.mode)
            falsify['manual_' + tag] = d

        rec = {
            'seed': sd,
            'pop': args.pop, 'gen': args.gen, 'train_n': args.n_train,
            'best_fit': res.best_fitness, 'test_fit': res.test_fitness,
            'train_ok': tr_ok, 'train_span': tr_span, 'train_coal': tr_coal,
            'test_ok': te_ok, 'test_span': te_span, 'test_coal': te_coal,
            'infix': gp.to_infix(champ), 'src': gp.to_source(champ),
            'history': full_hist,
            'convergence': conv,
            'falsify_train_detail': falsify,
            'n_eval': res.n_eval,
            'sec': time.time() - t0,
            'transfer': {},
        }
        for N in args.test_ns:
            big = [gen_instance(M=20, N=N, abi_var='S', gamma_level='L',
                                rho=1.0, seed=s) for s in range(1, 3)]
            b_ok, b_span, b_coal, _ = eval_tree(champ, big, filter_, mode=args.mode)
            rec['transfer'][f'N{N}'] = {'ok': f'{b_ok}/2',
                                        'span': round(b_span, 1),
                                        'coal': round(b_coal, 2)}
        results.append(rec)
        flush(results)
        print(f"[seed {sd}] train {tr_ok}/{args.n_train} test {te_ok}/{args.n_test} "
              f"coal={tr_coal:.2f} fit={res.best_fitness:.1f} "
              f"conv={conv.get('converged_lt1pct')} rel={conv.get('tail_improve_rel')} "
              f"distinct={conv.get('n_distinct_sofar')} "
              f"transfer=" + ' '.join(f"N{k}:{v['ok']}" for k, v in rec['transfer'].items())
              + f" ({rec['sec']:.0f}s)", flush=True)

    print('saved:', out, flush=True)


if __name__ == '__main__':
    main()
