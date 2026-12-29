#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH=/home/cameron/cuda-env/lib64:${LD_LIBRARY_PATH:-}

DATA_DIR=/home/cameron/quartz_data/tinystories_bytes_v1
RUN_DIR=/home/cameron/quartz_runs/exp126_byte_tinystories
ZELLER=/mnt/z/model1-recipe/zeller/zig-out/bin/zeller
QUARTZ=/mnt/z/model1-recipe/zeller/build/quartz_v7_train
SPEC_DENSE=/mnt/z/model1-recipe/experiments/quartz_byte_tinystories/baseline_6l_byte_dense_6p7m.json
SPEC_MOE=/mnt/z/model1-recipe/experiments/quartz_byte_tinystories/baseline_6l_byte_moe_6p7m.json

mkdir -p "$RUN_DIR"

run_zeller_wsd_3200() {
  local NAME=$1
  local SPEC=$2
  local EXTRA_FLAGS=$3
  local C="$RUN_DIR/${NAME}_ckpt.safetensors"
  local O="$RUN_DIR/${NAME}_optim.safetensors"
  local LOG="$RUN_DIR/${NAME}_3200.log"
  rm -f "$C" "$O" "$LOG"
  echo "=== [$(date +%H:%M:%S)] START $NAME (3200 steps = 52.43M bytes, 6-stage WSD) ===" | tee -a "$LOG"
  "$ZELLER" --arch-spec "$SPEC" --data-dir "$DATA_DIR/train" --batch 8 --seq 2048 --warmup 0 --steps 80   --lr 0.55e-3 --wd 0.05 $EXTRA_FLAGS --save-ckpt "$C" --save-optim-path "$O" | tee -a "$LOG"
  "$ZELLER" --arch-spec "$SPEC" --data-dir "$DATA_DIR/train" --batch 8 --seq 2048 --warmup 0 --steps 80   --lr 1.10e-3 --wd 0.05 $EXTRA_FLAGS --load-ckpt "$C" --load-optim "$O" --save-ckpt "$C" --save-optim-path "$O" | tee -a "$LOG"
  "$ZELLER" --arch-spec "$SPEC" --data-dir "$DATA_DIR/train" --batch 8 --seq 2048 --warmup 0 --steps 2080 --lr 2.20e-3 --wd 0.05 $EXTRA_FLAGS --load-ckpt "$C" --load-optim "$O" --save-ckpt "$C" --save-optim-path "$O" | tee -a "$LOG"
  "$ZELLER" --arch-spec "$SPEC" --data-dir "$DATA_DIR/train" --batch 8 --seq 2048 --warmup 0 --steps 320  --lr 1.40e-3 --wd 0.05 $EXTRA_FLAGS --load-ckpt "$C" --load-optim "$O" --save-ckpt "$C" --save-optim-path "$O" | tee -a "$LOG"
  "$ZELLER" --arch-spec "$SPEC" --data-dir "$DATA_DIR/train" --batch 8 --seq 2048 --warmup 0 --steps 320  --lr 0.70e-3 --wd 0.05 $EXTRA_FLAGS --load-ckpt "$C" --load-optim "$O" --save-ckpt "$C" --save-optim-path "$O" | tee -a "$LOG"
  "$ZELLER" --arch-spec "$SPEC" --data-dir "$DATA_DIR/train" --batch 8 --seq 2048 --warmup 0 --steps 320  --lr 0.22e-3 --wd 0.05 $EXTRA_FLAGS --load-ckpt "$C" --load-optim "$O" --save-ckpt "$C" --save-optim-path "$O" | tee -a "$LOG"
  echo "--- Full Held-Out Val Eval (252 batches = 4,128,768 bytes) ---" | tee -a "$LOG"
  "$ZELLER" --arch-spec "$SPEC" --val-dir "$DATA_DIR/val" --batch 8 --seq 2048 --eval-only --eval-steps 252 $EXTRA_FLAGS --load-ckpt "$C" --load-optim "$O" | tee -a "$LOG"
  echo "=== [$(date +%H:%M:%S)] DONE $NAME ===" | tee -a "$LOG"
}

# 1. Control 1: Byte-6L Dense WSD Transformer (6.721M params, 25.89 MFLOP/byte, 6144 B/byte KV)
run_zeller_wsd_3200 "byte_6l_dense_6p7m" "$SPEC_DENSE" ""

# 2. Control 2: Byte-6L Fine MoE WSD Transformer (6.747M params, E=17 Top-4 d_exp=64, 18.28 MFLOP/byte, 6144 B/byte KV)
run_zeller_wsd_3200 "byte_6l_moe_6p7m" "$SPEC_MOE" "--fp8-moe 1"

# 3. Arm 1: Byte-Quartz v0.7 null_softmax (k_bind2=2, target=4.5 -> pops as early as Tick 2!)
echo "=== [$(date +%H:%M:%S)] START byte_quartz_null_kb2 (3200 steps = 52.43M bytes) ===" | tee "$RUN_DIR/byte_quartz_null_kb2_3200.log"
"$QUARTZ" --data-dir "$DATA_DIR" \
  --vocab 256 --seq 2048 --batch 8 \
  --window-size 64 --landmark-stride 32 --landmark-top-m 16 \
  --n-experts 20 --top-k-exp 2 --d-exp 320 --d-shared 128 \
  --k-bind 1 --k-bind2 2 --target-ticks 4.50 \
  --ep-mode null_softmax --precision fp8 --graph 1 \
  --steps 3200 --warmup 160 --lr 2.2e-3 --wd 0.05 --lr-schedule wsd \
  --eval-every 800 --log-every 400 \
  --log-jsonl "$RUN_DIR/byte_quartz_null_kb2_3200.jsonl" \
  --save-ckpt "$RUN_DIR/byte_quartz_null_kb2_3200.qrtz" \
  --eval-proofs 2>&1 | tee -a "$RUN_DIR/byte_quartz_null_kb2_3200.log"

# 4. Arm 2: Byte-Quartz v0.7 null_softmax (k_bind2=3, target=5.05 -> exact Hero BPE halting schedule)
echo "=== [$(date +%H:%M:%S)] START byte_quartz_null_kb3 (3200 steps = 52.43M bytes) ===" | tee "$RUN_DIR/byte_quartz_null_kb3_3200.log"
"$QUARTZ" --data-dir "$DATA_DIR" \
  --vocab 256 --seq 2048 --batch 8 \
  --window-size 64 --landmark-stride 32 --landmark-top-m 16 \
  --n-experts 20 --top-k-exp 2 --d-exp 320 --d-shared 128 \
  --k-bind 1 --k-bind2 3 --target-ticks 5.05 \
  --ep-mode null_softmax --precision fp8 --graph 1 \
  --steps 3200 --warmup 160 --lr 2.2e-3 --wd 0.05 --lr-schedule wsd \
  --eval-every 800 --log-every 400 \
  --log-jsonl "$RUN_DIR/byte_quartz_null_kb3_3200.jsonl" \
  --save-ckpt "$RUN_DIR/byte_quartz_null_kb3_3200.qrtz" \
  --eval-proofs 2>&1 | tee -a "$RUN_DIR/byte_quartz_null_kb3_3200.log"

# 5. Arm 3: Byte-Quartz v0.7 relu2 (100% Zero-Softmax, k_bind2=2, target=4.5)
echo "=== [$(date +%H:%M:%S)] START byte_quartz_relu2_kb2 (3200 steps = 52.43M bytes) ===" | tee "$RUN_DIR/byte_quartz_relu2_kb2_3200.log"
"$QUARTZ" --data-dir "$DATA_DIR" \
  --vocab 256 --seq 2048 --batch 8 \
  --window-size 64 --landmark-stride 32 --landmark-top-m 16 \
  --n-experts 20 --top-k-exp 2 --d-exp 320 --d-shared 128 \
  --k-bind 1 --k-bind2 2 --target-ticks 4.50 \
  --ep-mode relu2 --precision fp8 --graph 1 \
  --steps 3200 --warmup 160 --lr 2.2e-3 --wd 0.05 --lr-schedule wsd \
  --eval-every 800 --log-every 400 \
  --log-jsonl "$RUN_DIR/byte_quartz_relu2_kb2_3200.jsonl" \
  --save-ckpt "$RUN_DIR/byte_quartz_relu2_kb2_3200.qrtz" \
  --eval-proofs 2>&1 | tee -a "$RUN_DIR/byte_quartz_relu2_kb2_3200.log"

echo "=== [$(date +%H:%M:%S)] PHASE A COMPLETE ==="
