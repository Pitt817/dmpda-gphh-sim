# CoGP 架构改造方案 v1（2026-11-30 已实施）

## 1. 目标与来源

把 2026-11-29 的双树 CCGA 对齐到 Yu et al. 2025 FITEE 的 CoGP：

> Yu J., et al. "Cooperative genetic programming for large-scale dynamic
> multi-aircraft task allocation", Front Inform Technol Electron Eng,
> 26(12):2440-2454, 2025, DOI 10.1631/FITEE.2500540.

论文原文关键点（核对 `.workbuddy/artifacts/cogp_yu2025.md` 90-100, 508-645, 704 行）：

- 两个种群：PT 进化 TPH（task prioritizing heuristic），PA 进化 ASH
  （aircraft selection heuristic）；
- TPH 只看任务状态，ASH 只看智能体状态（论文终端 AX/AY/CAP/EAP/DX/DY）；
- 低层启发式模板两阶段：`j* = argmax_j π^TS_tj`，`k* = argmax_k π^AS_tk`；
- 父本选择用 **Lexicase Selection**（Algorithm 1），不是锦标赛。

## 2. 本实现的三处落地决策

1. **ASH 改为纯智能体级**（与旧双树树 A 的本质区别）
   - 新增 `AGENT_TERMINALS`（9 个）：`u, grem, ontask, busy, aband, lose,
     prog, one, zero`，全部只接收 k 自身状态，不读候选火点 j。
   - `ontask`/`busy`/`aband`/`lose`/`prog` 由配对级改派代价终端重定义成
     "抽走这个智能体会损失什么"的智能体自身属性：
     - `ontask` = k 有在身任务（TRAVEL/WORK）
     - `busy` = k 正作业（WORK）
     - `aband` = k 当前任务剩余火势
     - `lose` = 抽走 k 后原联盟 `U−u_k ≤ γ` 则为 1
     - `prog` = k 已投入当前任务的时长
   - `make_policy(..., scope="agent")` → `(sim, rob, t) -> float`。

2. **保留 `U>γ` 硬下界与全量重排触发框架**（用户拍板的 Q3，不动）
   - 论文模板是"每次取全局 argmax 任务 + 全局 argmax 智能体"逐对指派，
     这会丢掉硬可行性下界。这里改为：任务按 TPH 降序冻结，每个任务从
     剩余池按 ASH 降序吸纳，累加名义 `u` 到 `U>γ`；池空不达标则归还。
   - 触发仍为 `new_task/complete/idle/refill/deplete` 五类外部事件；
     `DEPLETE` 受 `--realloc-on-deplete` 开关控制。

3. **Lexicase 用逐实例向量**
   - 新增 `GPHH.evaluate_pair_vec`，缓存逐训练实例 makespan（未完成按
     `3×T_limit` 罚），与标量评估共享 `n_eval` 计数。
   - `_lexicase`：随机排列 case，在当前池里保留该 case 最优者，池缩到 1
     或用完 case 即止；平局全留（不引入 epsilon，保证可复现）。
   - `--selection lexicase|tournament` 可做受控对比；CoGP 论文默认 lexicase。

## 3. 对照设计

| 架构 | 个体表示 | ASH/树A 粒度 | 父本选择 | dump |
|---|---|---|---|---|
| 单树 agent | 1 棵 `(k,j)` | — | tournament | `champ_dump_rebase_agent.json` |
| 双树 CCGA | TPH + 配对树 A | `(k,j)` | tournament | `champ_dump_dualA.json`（旧版） |
| CoGP | TPH + ASH | **仅 k** | lexicase / tournament | `champ_dump_cogp*.json` |

- 评估预算：每代 `pop_task + pop_assign = 200`，与单树 `pop=200` 相同。
- 同划分（split_seed=0）、同种子（0-4）、同 24/24/24、
  `champ-top 0`、`dump-top 40`、`realloc-on-deplete 1`。
- 主指标仍为 `fte_tb`（训练集最优个体、无冠军选择），统一有限口径复算。

## 4. 自检结果（2026-11-30）

- 编译：全部 OK。
- 旧 agent/task 路径：**108 行逐位比对 DIFF=0**。
- 旧 dual 确定性：3 种子 × 2 次 mismatch=0。
- cogp 确定性：3 种子 × 2 次 mismatch=0；`run_cogp` 两种选择算子
  同种子两次进化结果逐位一致。
- ASH 语义验证：k=0 对 T={0} 与 T={1} 打分完全相同（35.593/35.593），
  证明 ASH 不看 j；旧 dual 对 j=0/j=1 打分不同（0.014/0.016）。
- 空闲/在役两态 9 个 ASH 终端全部有限且无 j 依赖。
- `--arch cogp --selection tournament|lexicase` quick 全链路冒烟通过，
  dump 结构含 `best_src_p/best_src_a` 与候选 `mspan`。

## 5. 已知风险

- 快速冒烟里 ASH 学到 `lose`/`max(grem,busy−one)`，说明改派代价终端确实
  被用上，但 10 代玩具规模不足以判断有效性。
- 论文 ASH 终端含空间坐标，本实现 ASH 无位置/距离类终端（因原问题用
  `tt` 配对旅行时间，而 ASH 只看 k）；这是场景差异，需在论文如实说明。
- Lexicase 无 epsilon 版本在大量平局时会退化为随机选择；如出现收敛停滞，
  可引入 epsilon（按 makespan 标准差自适应），但那会改变方法定义。
