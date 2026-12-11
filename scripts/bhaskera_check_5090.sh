#!/bin/bash
# Checks before re-running training with the Bhaskera Stack (no row in gpu_budget.csv: these are not graded runs).
# Run on the RTX 5090 from /data-store/rupinderk/Final_Project with the Bhaskera environment active:
#     source /data-store/rupinderk/.venv-bhaskera/bin/activate
#     bash scripts/bhaskera_check_5090.sh 2>&1 | tee logs/bhaskera_check.log
set -euo pipefail
mkdir -p logs runs/bhcheck
echo "=== 1. equivalence on CPU: Bhaskera-built policy vs plain transformers + PEFT ==="
python tests/test_bhaskera_equiv.py

echo "=== 2. CPU smoke tests (brief: no GPU job before its smoke test), all through Bhaskera ==="
python train/prepass.py  --rollouts rollouts/round0_scored.jsonl --out runs/bhcheck/dry_pre.jsonl --dry-run
python train/train_pg.py --data rollouts/round0_scored.jsonl,runs/bhcheck/dry_pre.jsonl --out runs/bhcheck/dry_b2 --dry-run
python train/train_pg.py --naive --data rollouts/round0_scored.jsonl,runs/bhcheck/dry_pre.jsonl --out runs/bhcheck/dry_naive --dry-run
python train/train_dpo.py --pairs rollouts/pairs_round0.jsonl --rollouts rollouts/round0_scored.jsonl --out runs/bhcheck/dry_dpo --dry-run

echo "=== 3. real 1B model on the GPU, NF4: Bhaskera vs plain stack, same environment ==="
python train/prepass.py --stack bhaskera --rollouts rollouts/round0_scored.jsonl --out runs/bhcheck/pre_bhaskera.jsonl
python train/prepass.py --stack plain    --rollouts rollouts/round0_scored.jsonl --out runs/bhcheck/pre_plain.jsonl
python tests/compare_prepass.py runs/bhcheck/pre_bhaskera.jsonl runs/bhcheck/pre_plain.jsonl

echo "=== 4. Bhaskera QLoRA training step on the GPU (step-0 check: pi_theta vs pi_old ~ 0) ==="
python train/train_pg.py --data rollouts/round0_scored.jsonl,runs/bhcheck/pre_bhaskera.jsonl --out runs/bhcheck/b2_3steps --max-steps 3
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "all Bhaskera checks finished"
