#!/usr/bin/env bash
# One continual-learning run in TreeLoRA's framework on O-LoRA's task sequences, on one GPU.
#   scripts/llm/run_treelora.sh <method> <order 1-6> [data dir] [output root]
# method: HAM, lora (SeqLoRA), O_LoRA, Tree_LoRA, Hide_LoRA, ... (TreeLoRA's --CL_method names)
# Hyperparameters are TreeLoRA's scripts/O_LoRA_Dataset ones (lr 1e-4, batch 1, 1 epoch, prompt
# 1024 / answer 512 tokens, seed 1234). Their runs used 4 GPUs x 8 accumulation steps; on one GPU,
# 32 accumulation steps keep the effective batch at 32. Gradient checkpointing (same gradients, less
# memory) keeps every method within the memory cap.
# Environment: GPU (default 1), GPU_MEM_CAP_GB (default 9), MODEL (default Qwen2.5-1.5B-Instruct).
set -euo pipefail
method=${1:?method}; order=${2:?order 1-6}
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root/third_party/TreeLoRA"
data=${3:-./data/LLM-CL-Benchmark/LLM-CL-Benchmark_500}
out_root=${4:-$root/results/llm/treelora}
gpu=${GPU:-1}
model_name=${MODEL:-Qwen2.5-1.5B-Instruct}
export GPU_MEM_CAP_GB=${GPU_MEM_CAP_GB:-9}
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation under the cap
# TreeLoRA caches its own tokenized datasets with torch.save; torch >= 2.6 needs this to load them.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# DeepSpeed reads the CUDA version from $CUDA_HOME/bin/nvcc at start-up; see third_party/cuda_stub.
export CUDA_HOME="$root/third_party/cuda_stub"
export PATH="$root/.venv-treelora/bin:$PATH"

case $order in
  1) tasks=dbpedia,amazon,yahoo,agnews ;;
  2) tasks=dbpedia,amazon,agnews,yahoo ;;
  3) tasks=yahoo,amazon,agnews,dbpedia ;;
  4) tasks=MNLI,CB,WiC,COPA,QQP,BoolQA,RTE,IMDB,yelp,amazon,SST-2,dbpedia,agnews,MultiRC,yahoo ;;
  5) tasks=MultiRC,BoolQA,WiC,MNLI,CB,COPA,QQP,RTE,IMDB,SST-2,dbpedia,agnews,yelp,amazon,yahoo ;;
  6) tasks=yelp,amazon,MNLI,CB,COPA,QQP,RTE,IMDB,SST-2,dbpedia,agnews,yahoo,MultiRC,BoolQA,WiC ;;
  *) echo "order must be 1-6"; exit 1 ;;
esac
n=$(echo "$tasks" | tr ',' '\n' | wc -l)
epochs=$(printf '1%.0s,' $(seq "$n")); epochs=${epochs%,}
out=$out_root/$model_name/order$order/$method
mkdir -p "$out"
port=$((25000 + RANDOM % 4000))
extra=()
[[ $method == Tree_LoRA ]] && extra+=(--reg 0.5)

echo "$(date '+%F %T') train $method order $order ($n tasks) on GPU $gpu -> $out"
deepspeed --include=localhost:$gpu --master_port $port training/main.py \
    --data_path "$data" --dataset_name "$tasks" --model_name_or_path ./PTM/$model_name \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --max_prompt_len 1024 --max_ans_len 512 --learning_rate 1e-4 --weight_decay 0. \
    --num_train_epochs "$epochs" --gradient_accumulation_steps 32 --lr_scheduler_type cosine \
    --num_warmup_steps 0 --seed 1234 --zero_stage 2 --deepspeed --print_loss --gradient_checkpointing \
    --CL_method "$method" --output_dir "$out" "${extra[@]}" > "$out/train.log" 2>&1

infer() {   # infer <model dir> <first round> <predictions dir>
  python inference/infer_multi_command.py --gpus $gpu --master_port $port --data_path "$data" \
      --inference_tasks "$tasks" --model_name_or_path ./PTM/$model_name --inference_model_path "$1" \
      --inference_batch 1 --max_prompt_len 1024 --max_ans_len 512 --seed 1234 --CL_method "$method" \
      --start_round "$2" --inference_output_path "$3"
  [[ $2 == 0 ]] && python inference/collect_results.py --inference_tasks "$tasks" --data_path "$3"
  python "$root/scripts/llm/collect_treelora.py" "$3" "$tasks" --json "$3/../summary.json"
}
echo "$(date '+%F %T') infer $method order $order"
infer "$out" 0 "$out/predictions" > "$out/infer.log" 2>&1
if [[ $method == HAM ]]; then   # each final merge, scored on every task after the last round
  for d in "$out"/final_*; do
    m=$(basename "$d")
    infer "$d" $((n - 1)) "$d/predictions" > "$d/infer.log" 2>&1 || echo "FAIL $m"
  done
fi
echo "$(date '+%F %T') done $method order $order"
