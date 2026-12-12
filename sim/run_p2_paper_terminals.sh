#!/usr/bin/env bash
# P2 主实验驱动：R0(原文15终端) vs R1(+灭火剂4终端) × 2机制 × 5 GP 种子
# 方案：.workbuddy/artifacts/老师批语实验设计评审稿_v3_收敛版.md 第 4 节
# 配置：pop200/gen50, M20/N30, γ-L/abi-S, 8+8, split_seed=0,
#       gap_sym=1, rel_sym=1, filter=none；agent_r 沿既定惯例 lose_filter=1
# 用法：bash run_p2_paper_terminals.sh
set -u
cd "$(dirname "$0")"

ART="../.workbuddy/artifacts"
LOG="$ART/p2_paper_terminals_run.log"
mkdir -p "$ART"

COMMON="--pop 200 --gen 50 --m-agents 20 --n-tasks 30 \
  --gamma-level L --abi-var S --n-train 8 --n-test 8 --split-seed 0 \
  --filter none --gap-sym 1 --rel-sym 1 \
  --seeds 5 --seed 1 --jobs 5 --dump-top 0"

run_one() {
  local tag="$1"; shift
  echo "===== $(date '+%F %T') START $tag =====" | tee -a "$LOG"
  python run_gphh.py $COMMON "$@" \
      --dump "$ART/p2_${tag}.json" >> "$LOG" 2>&1
  local rc=$?
  echo "===== $(date '+%F %T') END   $tag rc=$rc =====" | tee -a "$LOG"
  return $rc
}

FAIL=0
run_one paper_agent      --term-set paper      --mode agent                        || FAIL=1
run_one paper_agent_r    --term-set paper      --mode agent_r --lose-filter 1     || FAIL=1
run_one paper_ext_agent  --term-set paper_ext  --mode agent                       || FAIL=1
run_one paper_ext_agent_r --term-set paper_ext --mode agent_r --lose-filter 1     || FAIL=1

echo "===== $(date '+%F %T') ALL DONE fail=$FAIL =====" | tee -a "$LOG"
exit $FAIL
