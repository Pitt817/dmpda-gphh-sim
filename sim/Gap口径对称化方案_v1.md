# 受控改派中 `gap` 终端的口径对称化 建模方案 v1

日期：2026-12-01（叙事修订 2026-12-02）
状态：方案已拍板，代码按本文实现（见 §5.2；`--gap-sym` 开关默认 0）
目标：修正 `agent_r` 改派判定中 `gap` 终端的口径不对称，使"留守 vs 改派"在同一把尺子下比较。

---

## 0. 机制定性（先说清楚它"是什么"，避免夸大）

`agent_r` **不是整体优化算法**。经过逐实例核实，必须先把定性说准：

- **规则同构**：分配与改派用同一棵 GP 树 `f(k,j,t)`、同一种"取最高分"的动作。改派就是 `f(k,j_new)>f(k,j_old)`，没有第二套规则、没有联盟求解、没有全局协调。
- **差别只在候选集与触发**：分配在**全部未完成任务** `T^un` 上 argmax，且只对 idle；改派只在 `{j_old} ∪ {刚检测到的新火点}` 这个小集里二选一，且只对 WORK/TRAVEL、只在检测到新火点之后。
- **实证**（seed1 树仅 `gap/tt`，T0 实例 r2：T3→T0）：全场排序 #1 是 T6(1.212)、#2 才是 T0(−1.411)、#6 是当前 T3(−2.464)。改派只跟当前比，不跟全场最高比——T6 分更高却不在候选集里。

**因此准确定性：`agent_r` = agent + 一次针对新火点的局部重指派机会。** 论文与报告一律用"局部重指派"，不写"整体观/整体优化/全局最优重选"，避免夸大机制。

本文要修的不是"整体观失效"，而是**这把打分尺子本身不公平**：同一个 `gap`，在"留"和"去"两侧口径不一致，系统性偏向离开。

---

## 1. 结论先行

`agent_r` 的改派收益定义为 `Δ_k = f(k, j_new, t) − f(k, j_old, t)`，其中 `f` 是**同一棵 GP 树**。`f` 用到的 `gap` 终端定义为 `γ_j − U_j^{proj}(t)`，而 `U_j^{proj}` 含在途能力 `pending_u`。这导致：

- **分配时**：k 是 IDLE，不在任何火点的能力里 → 所有候选的 `gap` 都不含 `u_k`，比较公平。
- **改派时**：k 已在 `j_old` 上，`U_{j_old}^{proj}` 含 `u_k`，而 `U_{j_new}^{proj}` 不含 → **"留"的分数被自己压低**，制造了一个虚假的"该走"动机。

反事实验证（T6 seed0，r1 从 T9 改派到 T0）：把 `u_k` 从"留"的能力里排除后，`Δ_k` 从 **+6.02 翻转为 −24.15**，这次改派在公平口径下根本不该发生。

**修改方案**：把 `gap` 终端改成"自排除"口径——当且仅当所评估的火点恰好是 `k` 当前目标时，从能力里扣除 `u_k`。不改树结构、不改收益公式、不改 `lose` 闸门。

---

## 2. 符号表

### 2.1 实例与状态量

| 符号 | 定义 | 代码对应 | 量纲 |
|---|---|---|---|
| $M$ | 智能体（机器人）总数 | `ins.M` | 个 |
| $N$ | 火点（任务）总数 | `ins.N` | 个 |
| $k \in \{0,\dots,M-1\}$ | 智能体索引 | `k` | — |
| $j \in \{0,\dots,N-1\}$ | 火点索引 | `j` | — |
| $t$ | 仿真时钟 | `self.t` | 秒 |
| $u_k$ | 智能体 $k$ 的灭火能力（单位时间压制量） | `ins.u[k]` | 火势/秒 |
| $s_k$ | 智能体 $k$ 的行驶速度 | `ins.s[k]` | 距离/秒 |
| $b_k$ | 智能体 $k$ 的灭火剂余量 | `self.b[k]` | 剂量 |
| $r_k$ | 智能体 $k$ 的灭火剂消耗率 | `ins.r[k]` | 剂量/秒 |
| $G_k^{\mathrm{rem}}(t)$ | 剩余可压制总量 $=u_k b_k(t)/r_k$ | `remaining_budget(k)` | 火势 |
| $\gamma_j$ | 火点 $j$ 的火势增长速率 | `ins.gamma[j]` | 火势/秒 |
| $q_j(t)$ | 火点 $j$ 在 $t$ 时刻的火势 | `self.q[j]` | 火势 |
| $t_{0,j}$ | 火点 $j$ 被检测的时刻 | `ins.t0[j]` | 秒 |
| $d_{ij}$ | 智能体 $k$ 当前位置 $i$ 到火点 $j$ 的距离 | `rob_pos[k]` 与 `task_loc[j]` 欧氏距离 | 距离 |
| $\tau_k(j,t)$ | 行驶时间 $=d_{ij}/s_k$ | `travel_time(k,j)` | 秒 |
| $ct_j$ | 火点 $j$ 的扑灭时刻 | `self.ct[j]` | 秒 |

### 2.2 联盟与能力

| 符号 | 定义 | 代码对应 |
|---|---|---|
| $C_j(t)$ | 已抵达火点 $j$、正在作业的智能体集合（联盟） | `coalition[j]` |
| $P_j(t)$ | 已指派但仍在途、目标为 $j$ 的智能体集合 | 由 `rob_target[k]` 反推 |
| $U_j^{\mathrm{coal}}(t)$ | 已抵达联盟能力 $=\sum_{k\in C_j(t)} u_k$ | `_coalition_power(j)` |
| $U_j^{\mathrm{pend}}(t)$ | 在途能力 $=\sum_{k\in P_j(t)} u_k$ | `pending_u[j]` / `_pending_power(j)` |
| $U_j^{\mathrm{proj}}(t)$ | **预期联盟能力** $=U_j^{\mathrm{coal}}+U_j^{\mathrm{pend}}$ | `projected_power(j)` |
| $\hat U_j^{\mathrm{proj}}(k,t)$ | **自排除预期能力**（本文新定义，见 §5.1） | 待新增 |
| $\mathbf{1}[\cdot]$ | 指示函数，条件成立为 1，否则为 0 | — |

### 2.3 决策与终端

| 符号 | 定义 | 代码对应 |
|---|---|---|
| $f(k,j,t)$ | GP 树对配对 $(k,j)$ 的打分（pair scope，18 终端） | `self.policy(sim,k,j,t)` |
| $g_j(t)$ | **现状** `gap` 终端 $=\gamma_j-U_j^{\mathrm{proj}}(t)$ | `_t_gap` |
| $\hat g_j(k,t)$ | **修改后**自排除 `gap` 终端（见 §5.1） | 待实现 |
| $j_{\mathrm{old}}$ | 智能体 $k$ 当前目标火点 | `rob_task[k]` |
| $j_{\mathrm{new}}$ | 本轮待评估的新火点 | `new_tasks_since_decision` 中元素 |
| $\Delta_k$ | 改派净收益 $=f(k,j_{\mathrm{new}},t)-f(k,j_{\mathrm{old}},t)$ | `gain` |
| $\varepsilon$ | 数值容差 | `EPS` |
| $\mathcal{S}_k(t)$ | 智能体 $k$ 的状态：IDLE/TRAVEL/WORK/BACK/FILLING | `rob_state[k]` |
| $T^{\mathrm{un}}(t)$ | 已检测且未扑灭的火点集合 | `T_un()` |
| $\mathrm{MS}$ | 完工时间 $=\max_j ct_j$ | `makespan` |

> 说明：TRAVEL 状态下 $k\in P_{j_{\mathrm{old}}}$，WORK 状态下 $k\in C_{j_{\mathrm{old}}}$。两种状态下 $U_{j_{\mathrm{old}}}^{\mathrm{proj}}$ **都包含** $u_k$，这是本文问题的根源。

---

## 3. 现状形式化

### 3.1 火势动力学

事件驱动推进，两个检测时刻之间火势按净增长率演化：

$$
q_j(t')=\max\!\left(0,\ q_j(t)+\big(\gamma_j-U_j^{\mathrm{coal}}(t)\big)(t'-t)\right)
\tag{1}
$$

对应 `_advance()`。`U^{coal}` 只含已抵达者，在途者不计入实际压制——这是正确的物理语义。

### 3.2 联盟能力与在途登记

$$
U_j^{\mathrm{proj}}(t)=\underbrace{\sum_{k\in C_j}u_k}_{U^{\mathrm{coal}}}+\underbrace{\sum_{k\in P_j}u_k}_{U^{\mathrm{pend}}}
\tag{2}
$$

`pending_u[j]` 由三条路径增量维护，并配 `check_invariants()` 逐点对账：

- `_dispatch` / `_redispatch`：$U_j^{\mathrm{pend}}\mathrel{+}=u_k$
- `_clear_target` / `_on_arrive`：$U_j^{\mathrm{pend}}\mathrel{-}=u_k$

### 3.3 `gap` 终端（现状）

$$
g_j(t)=\gamma_j-U_j^{\mathrm{proj}}(t)
\tag{3}
$$

语义："火点 $j$ 的能力缺口"，$g_j>0$ 表示按当前预期压不住。设计意图是让后决策者看到先决策者的指派，从而**避免过度集中**——这个意图本身是对的。

### 3.4 决策规则

**分配**（`_decide`，k 为 IDLE）：

$$
j^{*}=\arg\max_{j\in T^{\mathrm{un}}(t)} f(k,j,t)
\tag{4}
$$

**改派**（`_try_redirect`，k 为 WORK/TRAVEL）：

先过物理闸门：

$$
\text{lose}(k)=\mathbf{1}\!\left[U_{j_{\mathrm{old}}}^{\mathrm{proj}}(t)-u_k\le\gamma_{j_{\mathrm{old}}}+\varepsilon\right]
\tag{5}
$$

`lose=1` 则跳过（硬过滤开启时）。再算收益：

$$
\Delta_k=f(k,j_{\mathrm{new}},t)-f(k,j_{\mathrm{old}},t)
\tag{6}
$$

$\Delta_k>0$ 才执行改派。

> **关键对照**：式 (5) 的闸门里已经写了 $U^{\mathrm{proj}}-u_k$——它知道要**扣掉 k 自己**才是"抽走后的能力"。只有式 (3) 的 `gap` 终端忘了扣。这不是设计取舍，是同一物理量在两处的口径不一致。

---

## 4. 问题诊断：口径不对称

### 4.1 形式化

把式 (6) 的两个打分拆开看 `gap` 的输入：

$$
g_{j_{\mathrm{old}}}(t)=\gamma_{j_{\mathrm{old}}}-U_{j_{\mathrm{old}}}^{\mathrm{proj}}(t)
=\gamma_{j_{\mathrm{old}}}-\big(U_{j_{\mathrm{old}}}^{\mathrm{proj}}-u_k\big)-u_k
\tag{7a}
$$

$$
g_{j_{\mathrm{new}}}(t)=\gamma_{j_{\mathrm{new}}}-U_{j_{\mathrm{new}}}^{\mathrm{proj}}(t)
\qquad (k\notin P_{j_{\mathrm{new}}},\ k\notin C_{j_{\mathrm{new}}})
\tag{7b}
$$

式 (7a) 含 $-u_k$，式 (7b) 不含。于是：

- 分配时 $j_{\mathrm{old}}=\varnothing$（IDLE，$rob\_task=-1$），对所有候选 $j$ 都不含 $u_k$ → 式 (4) 的比较**口径对称**，各候选在同一把尺子下比较。
- 改派时 $j_{\mathrm{old}}$ 含 $u_k$ → 式 (6) 的"留"一侧被系统性压低，$\Delta_k$ 被**人为抬高**。

设树对 `gap` 的偏导为 $\alpha=\partial f/\partial g$（在给定树、给定状态下为常数），则偏置量：

$$
\Delta_k^{\mathrm{bias}}=\alpha\cdot u_k
\tag{8}
$$

只要 $\alpha>0$（"缺口越大越想去"，符合避扎堆意图），偏置就恒为正——**恒指向"离开"**。

### 4.2 实证反事实

T6 实例 seed0，冠军树 $f_0$，时刻 $t=0$，智能体 r1（$u_k=0.0381$），$j_{\mathrm{old}}=9$，$j_{\mathrm{new}}=0$：

| 量 | 现状（式 3） | 排除 k 自己（式 9） |
|---|---|---|
| $g_{j_{\mathrm{old}}}$ | $\gamma_9-U_9^{\mathrm{proj}}=-0.1532$ | $-0.1151$ |
| $g_{j_{\mathrm{new}}}$ | $\gamma_0-U_0^{\mathrm{proj}}=-0.1236$ | $-0.1236$（不变） |
| $f(k,j_{\mathrm{old}},t)$ | $-403.875$ | $-373.700$ |
| $f(k,j_{\mathrm{new}},t)$ | $-397.850$ | $-397.850$ |
| $\Delta_k$ | **+6.0249 → 改派** | **−24.1502 → 不改派** |

该树表达式（摘自 dump）：

```
add(mul(nun, sub(gamma, tt)),
    mul(add(sub(age, sub(gamma, nun)), mul(tt, grem)),
        min(gap, mul(sub(zero, prog), add(gap, tt)))))
```

因 `prog=0`，`min(gap, 0·(gap+tt)) = min(gap,0) = gap`（`gap<0`），故

$$
\alpha=\frac{\partial f}{\partial g}= \mathrm{age}-\gamma+\mathrm{nun}+\tau\cdot G^{\mathrm{rem}}
\approx 0-0.0743+10+28.32\times27.6439\approx 792.6
\tag{9}
$$

反事实差值验证：

$$
\Delta^{\mathrm{bias}}=6.0249-(-24.1502)=30.1751,\qquad
\frac{\Delta^{\mathrm{bias}}}{u_k}=\frac{30.1751}{0.0381}\approx792.0
$$

**与式 (9) 的 $\alpha\approx792.6$ 吻合到 0.1%**。这证明偏置确由 $u_k$ 被算进"留"的一侧产生，不是噪声。

### 4.3 后果（与已有实验对齐）

- 少数改派时，偏置恰好指向真正缺人的火点 → 有效（T3 seed0 改派 2 次，赢 486 秒）。
- 改派次数一多，偏置持续把人往"看起来更缺人"的地方赶 → 联盟被拆碎，后段清场变慢（T2 seed2 改派 69 次，输 642 秒）。
- r_lose1 三棵冠军树的终端集：

| seed | 用到的终端 | 代价类终端 |
|---|---|---|
| 0 | age/gamma/**gap**/grem/nun/prog/tt/zero | 仅 prog（$t=0$ 时为 0） |
| 1 | **gap**/tt | 无 |
| 2 | aband/gamma/grem/nidle/q/tt/zero | 仅 aband |

`--lose-filter 1` 的硬闸门替 GP 挡掉了"抽走会失守"的样本，GP 没动机学 `aband/lose/busy/ontask`，改派几乎全靠带偏的 `gap` 单独驱动。

---

## 5. 修改方案

### 5.1 新定义：自排除预期能力

$$
\hat U_j^{\mathrm{proj}}(k,t)=U_j^{\mathrm{proj}}(t)-u_k\cdot\mathbf{1}\big[j=rob\_task[k]\big]
\tag{10}
$$

$$
\hat g_j(k,t)=\gamma_j-\hat U_j^{\mathrm{proj}}(k,t)
\tag{11}
$$

**性质**：

1. 分配时 $rob\_task[k]=-1$，$\mathbf{1}[\cdot]=0$ → $\hat g_j=g_j$，**分配行为完全不变**。
2. 改派"留"一侧 $j=rob\_task[k]=j_{\mathrm{old}}$ → $\hat g_{j_{\mathrm{old}}}=g_{j_{\mathrm{old}}}+u_k$，补回被自己压低的部分。
3. 改派"去"一侧 $j=j_{\mathrm{new}}\ne rob\_task[k]$ → $\hat g_{j_{\mathrm{new}}}=g_{j_{\mathrm{new}}}$，不变。
4. WORK 与 TRAVEL 统一处理：两种状态下 `projected_power` 都含 $u_k$，式 (10) 都能正确扣除。

改后收益：

$$
\hat\Delta_k=f_{( \hat g )}(k,j_{\mathrm{new}},t)-f_{(\hat g)}(k,j_{\mathrm{old}},t)
\tag{12}
$$

此时两个方向的 `gap` 都不含 $k$ 自身的能力，比较口径对称。

### 5.2 实现伪代码

只动 `gp_core.py` 的 `_t_gap` 一处：

```python
def _t_gap(sim, k, j, t):
    U = sim.projected_power(j)
    if k >= 0 and sim.rob_task[k] == j:
        U -= sim.ins.u[k]          # 自排除：只排除 k 自己，不动其他人
    return sim.ins.gamma[j] - U
```

**不改**的内容：

- 树结构、终端集、终端数量（仍是 18 个）
- 式 (4) 分配规则、式 (5) `lose` 硬过滤、式 (6)/(12) 收益门槛
- `pending_u` 的登记/扣减路径与 `check_invariants()`
- `projected_power()` 本身（避免影响 `_t_rel` 等其它消费者的现有语义，见 §5.3）
- 仿真动力学、事件优先级、时限与惩罚

### 5.3 关于 `rel` 终端的配套问题（待拍板）

`_t_rel` 现状：

$$
\mathrm{rel}=\tau_k(j)+\frac{q_j(t+\tau)}{\max\big(U_j^{\mathrm{proj}}+u_k-\gamma_j,\ \epsilon\big)}
\tag{13}
$$

$+u_k$ 表示"k 加入后"的能力，在**分配时**正确。但在**改派评估 $f(k,j_{\mathrm{old}})$** 时，$U_{j_{\mathrm{old}}}^{\mathrm{proj}}$ 已含 $u_k$，再加一次变成**双算**——这是同一类口径问题，方向与 `gap` 相反（"留"的释放时刻被算得过短）。

- 当前 r_lose1 冠军树**均未使用 `rel`**，故对已完成的 L20 实验无影响。
- 若追求彻底对称，建议同步改为 `U = U^{proj} - u_k·1[j=rob_task[k]] + u_k`，即把式 (10) 代入。
- **本文主方案不含此项**，以免一次改动两个终端、无法归因。列为 §9 待拍板项。

### 5.4 与 `lose` 闸门的关系

`lose` 判定（式 5）已经是"抽走后"口径，与新 `gap` 一致：

- `lose=1` → 物理上会失守，硬闸门直接拦掉，轮不到 `gap` 说话。
- `lose=0` → 物理上安全，此时由新 `gap` 判断"值不值得去"。

两者从"物理可行性"和"经济合理性"两个层面串联，不重复、不冲突。

---

## 6. 影响面与兼容性

### 6.1 受影响的模式

`_t_gap` 属于 pair scope 终端，凡调用 `f(k,j,t)` 的路径都会受影响：

| 模式 | 是否受影响 | 说明 |
|---|---|---|
| `agent` | 否（行为等价） | 只对 IDLE 决策，$rob\_task=-1$ → $\hat g=g$ |
| `agent_r` | **是（目标）** | 改派时"留"一侧补回 $u_k$ |
| `task` / `dual` / `cogp` | 需核实 | 这些模式若用 pair 树评估在役者会受影响；若只用 task/agent scope 树则不受影响 |
| `A` / `B` 重分配 | 需核实 | 走 `_run_realloc`，用 `rob_task` 判定目标，需单独确认 |

### 6.2 历史结果可复现性（重要）

历史 dump 里若冠军树用了 `gap`，在**新定义下重新评估**会得到不同分数，导致：

- 旧 dump 的 `test_fit` 无法与新评估直接对比；
- 旧 `cross_eval` 结果失效。

**建议加开关** `--gap-sym {0,1}`，默认 `0`（旧行为），保证历史结果逐位可复现；新实验显式 `--gap-sym 1`。开关需记录进 `meta`，并在 `analyze_rebase.py::build_test` 回读（缺省回退 0）。

> 这是设计决策，见 §9 待拍板项 2。若不加开关，则所有历史实验需标注"新旧口径不可比"。

---

## 7. 验证方案

按顺序执行，任何一步失败即停止：

**V1 · 语法与逐位回归**

- `python -m py_compile sim/*.py` 通过。
- `--gap-sym 0` 下，现有历史 dump 的离线评估逐位一致（9/9 既有回归用例）。
- `check_invariants()` 全部通过。

**V2 · 单点反事实（必过）**

- T6 seed0、`--gap-sym 1`，r1 的改派应从 `+6.02` 变为 `−24.15`，即**该次改派不再发生**。
- 同一实例的 `n_redirect` 应下降（具体数值不作硬断言）。

**V3 · 分配不变性**

- agent 模式在 `--gap-sym 0/1` 下，`makespan`、扑灭序、`n_decisions` **逐位一致**。
- agent_r 的 $t=0$ 分配阶段（改派前）日志逐行一致。

**V4 · 三组对照重训（与主配置同口径）**

- 配置：`γ=L + abi_var=S + M20/N30`，3 seeds，8-0-8，`pop60×gen30`，`filter=none`，`split_seed=0`。
- 组：agent（基线，沿用旧结果）/ agent_r+lose1 `--gap-sym 1` / agent_r+lose0 `--gap-sym 1`。
- 与旧 `champ_dump_L20_avS_*.json` 做**同 seed 配对**，检验对角线差异。

**V5 · 判定标准**

- 若 agent_r+lose1 配对均值优于 agent 且 `|t|>4.303`（df=2）→ 方案有效。
- 若仅打平但未显著变差，且 `n_redirect` 明显下降、反弹 `n_rebound` 下降 → 视为"机制更干净"，可保留但需说明。
- 若显著变差 → 回退，说明偏置本身承担了部分有效功能，需另寻方案。

---

## 8. 风险与边界

1. **偏置未必全是坏**：偏置恒指向"离开"，在"确实该走"的实例上它放大了正确信号。对称化后可能连正确的改派也被一起削弱。V5 的"显著变差"分支就是为这个风险准备的。
2. **GP 会重新适配**：训练信号变了，冠军树会重新进化，不能拿旧树在新口径下评估来推断训练后的效果。V2 只验证机制，不预测最终结果。
3. **统计量不足**：正式对角线只有 3 个 seed，配对 t 检验 df=2，临界值 4.303，很难达到显著。V5 中"打平"是可接受结果。
4. **不改物理层**：本文只动终端定义，不动火势动力学、`pending_u` 记账、事件优先级——这些已经通过多轮回归，不在本次范围。
5. **`rel` 未同步**：若后续树学到 `rel`，同类偏置会重现。需在论文中说明，或按 §9 拍板一并处理。

---

## 9. 待拍板事项

1. **是否同步修 `rel` 终端**（§5.3）？主方案只修 `gap`，便于归因；同步修更彻底，但一次动两个终端。
2. **是否加 `--gap-sym` 开关**（§6.2）？加则历史结果可复现；不加则所有旧实验需标注口径不可比。
3. **V5 的判定阈值**：以"显著优于 agent"为成功，还是以"打平但机制更干净"为可接受？这决定后续论文表述。

---

## 10. 附：关键代码位置索引

| 内容 | 文件 | 行号 |
|---|---|---|
| `_t_gap` 现状定义 | `sim/gp_core.py` | 118-124 |
| `_t_rel` 现状定义 | `sim/gp_core.py` | 98-111 |
| 代价终端 `ontask/busy/aband/lose/prog` | `sim/gp_core.py` | 135-180 |
| `_decide` 分配 | `sim/dmpda_sim.py` | 433-451 |
| `_try_redirect` 改派与 `gain` | `sim/dmpda_sim.py` | 453-514 |
| `lose` 硬过滤 | `sim/dmpda_sim.py` | 488-491 |
| `projected_power` / `pending_u` | `sim/dmpda_sim.py` | 250-300 |
| `check_invariants` | `sim/dmpda_sim.py` | 273-296 |
| CLI 档位与 meta | `sim/run_gphh.py` | — |
| 历史结果回读 | `sim/analyze_rebase.py` | 90-115 |
