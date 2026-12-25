#!/usr/bin/env bash
# Run on each P800 host with all 16 devices available and ../model/config.json in place.
# NODE_RANK=0 MASTER_ADDR=<host0> MASTER_PORT=29934 bash examples/llm_pretrain/qwen/run_qwen4_p800_32x8192.sh
# Use NODE_RANK=1 on host 1. Set GLOO_SOCKET_IFNAME and BKCL_SOCKET_IFNAME for your network.
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}"
: "${NODE_RANK:?Set NODE_RANK to 0 or 1}"
[[ "$NODE_RANK" == 0 || "$NODE_RANK" == 1 ]] || { echo "Invalid NODE_RANK" >&2; exit 1; }
[[ -r ../model/config.json ]] || { echo "Missing ../model/config.json" >&2; exit 1; }

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEMO_TE_EMBEDDING_CHUNK_ROWS="${NEMO_TE_EMBEDDING_CHUNK_ROWS:-1048576}"
export QWEN_ACT_OFFLOAD=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
[[ ${#devices[@]} == 16 ]] || { echo "Expected 16 visible P800 devices per host" >&2; exit 1; }

# Preserve the global rank, exposing just one physical card per XAV worker.
exec torchrun --nnodes=2 --node-rank="$NODE_RANK" --nproc-per-node=16 \
    --master-addr="$MASTER_ADDR" --master-port="${MASTER_PORT:-29934}" --no-python bash -c '
    set -eu
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    export CUDA_VISIBLE_DEVICES="${devices[$LOCAL_RANK]}"
    export LOCAL_RANK=0
    exec automodel "$1" --dataset.seq_len 8192 --step_scheduler.max_steps 3 \
        --step_scheduler.local_batch_size 1 --dist_env.backend cpu:gloo,cuda:gloo \
        --checkpoint.checkpoint_dir "$2"
' _ examples/llm_pretrain/qwen/qwen4_35b_a3b_p800.yaml "${OUTPUT_DIR:-../outputs/qwen4-32x8192}"
