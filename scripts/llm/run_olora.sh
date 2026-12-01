#!/usr/bin/env bash
# One continual-learning run in O-LoRA's code (T5-large) on one GPU, one process per task as in
# O-LoRA's scripts.
#   scripts/llm/run_olora.sh <method> <order 1-6> [output root]
# method: O_LoRA   O-LoRA (lamda_1 / lamda_2 as in O-LoRA's scripts)
#         IncLoRA  same code with lamda_1 = lamda_2 = 0: a new LoRA per task, earlier ones frozen
#         HAM      Hierarchical Adapters Merging (src/ham), same LoRA size and placement
# Settings follow O-LoRA's scripts: lr 1e-3, constant schedule, 1 epoch (2 for MNLI in the long
# orders), source 512 / target 50 tokens, effective batch 64 (their 8 GPUs x 8; here 2 x 32
# accumulation steps, to fit in a shared GPU). stage2_torch_adam.config is their stage2.config with
# PyTorch's AdamW, no CPU offload, and small buckets without overlap (one GPU, nothing to overlap). Their DeepSpeed config enables bf16 through the legacy
# "bfloat16": {"enabled": "auto"} key, which Hugging Face does not resolve and DeepSpeed reads as on. Orders 1-3 and 6 use O-LoRA's configs; orders 4-5 use configs generated the
# same way (configs/long_order{4,5}_configs). In the long orders, lamda_1 follows the task position
# (0 / 0.5 for tasks 2-9 / 5 for tasks 10-15) and lamda_2 and epochs follow the dataset, as in
# O-LoRA's long.sh; O-LoRA did not publish per-task values for orders 4 and 5.
# Environment: GPU (default 1), GPU_MEM_CAP_GB (default 9), EVAL_BS (default 32; O-LoRA used 128 per GPU), EXTRA_ARGS (appended to
# every task's command, e.g. "--max_train_samples 64 --max_predict_samples 32" for a smoke test).
set -euo pipefail
method=${1:?method}; order=${2:?order 1-6}
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root/third_party/O-LoRA"
out_root=${3:-$root/results/llm/olora}
gpu=${GPU:-1}
eval_bs=${EVAL_BS:-32}
export GPU_MEM_CAP_GB=${GPU_MEM_CAP_GB:-9}
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation under the cap
export CUDA_HOME="$root/third_party/cuda_stub"   # DeepSpeed reads the CUDA version at start-up
export PATH="$root/.venv-olora/bin:$PATH"

case $order in
  1) tasks="dbpedia amazon yahoo agnews"; cfg=configs/order1_configs ;;
  2) tasks="dbpedia amazon agnews yahoo"; cfg=configs/order2_configs ;;
  3) tasks="yahoo amazon agnews dbpedia"; cfg=configs/order3_configs ;;
  4) tasks="MNLI CB WiC COPA QQP BoolQA RTE IMDB yelp amazon SST-2 dbpedia agnews MultiRC yahoo"; cfg=configs/long_order4_configs ;;
  5) tasks="MultiRC BoolQA WiC MNLI CB COPA QQP RTE IMDB SST-2 dbpedia agnews yelp amazon yahoo"; cfg=configs/long_order5_configs ;;
  6) tasks="yelp amazon MNLI CB COPA QQP RTE IMDB SST-2 dbpedia agnews yahoo MultiRC BoolQA WiC"; cfg=configs/long_configs ;;
  *) echo "order must be 1-6"; exit 1 ;;
esac
read -r -a T <<< "$tasks"; n=${#T[@]}
out=$out_root/order$order/$method
mkdir -p "$out"

declare -A L2=( [COPA]=0.1 [QQP]=0.1 [RTE]=0.3 [SST-2]=0.1 [yahoo]=0.1 [BoolQA]=0.1 [WiC]=0.3 )
prev=""
for i in "${!T[@]}"; do
  task=${T[$i]}; k=$((i + 1)); dir=$out/$k-$task
  if [[ -f $dir/all_results.json || -f $dir/predict_results.json ]]; then prev=$dir; echo "skip $k-$task (done)"; continue; fi
  epochs=1; l1=0.5; l2=0
  if (( order >= 4 )); then
    [[ $task == MNLI ]] && epochs=2
    if (( k == 1 )); then l1=0; elif (( k <= 9 )); then l1=0.5; else l1=5; fi
    l2=${L2[$task]:-0}
  fi
  args=()
  case $method in
    O_LoRA)  model=${prev:+$prev/adapter}; model=${model:-initial_model/t5-large}; args+=(--lamda_1 $l1 --lamda_2 $l2) ;;
    IncLoRA) model=${prev:+$prev/adapter}; model=${model:-initial_model/t5-large}; args+=(--lamda_1 0 --lamda_2 0) ;;
    HAM)     model=initial_model/t5-large
             args+=(--ham True --ham_task_id $i --ham_num_tasks $n --lamda_1 0 --lamda_2 0)
             [[ -n $prev ]] && args+=(--ham_prev_dir "$prev") ;;
    *) echo "unknown method $method"; exit 1 ;;
  esac
  port=$((25000 + RANDOM % 4000))
  echo "$(date '+%F %T') $method order $order task $k/$n $task (epochs $epochs, lamda_1 $l1, lamda_2 $l2) on GPU $gpu"
  mkdir -p "$dir"
  deepspeed --include=localhost:$gpu --master_port $port src/run_uie_lora.py \
     --do_train --do_predict --predict_with_generate \
     --model_name_or_path "$model" --data_dir CL_Benchmark --task_config_dir "$cfg/$task" \
     --instruction_file configs/instruction_config.json --instruction_strategy single \
     --output_dir "$dir" --per_device_train_batch_size 2 --per_device_eval_batch_size $eval_bs \
     --gradient_accumulation_steps 32 --learning_rate 1e-03 --num_train_epochs $epochs \
     --deepspeed configs/ds_configs/stage2_torch_adam.config --run_name ${method}_order${order}_$k \
     --max_source_length 512 --max_target_length 50 --generation_max_length 50 \
     --add_task_name True --add_dataset_name True --overwrite_output_dir --overwrite_cache \
     --lr_scheduler_type constant --warmup_steps 0 --logging_strategy steps --logging_steps 10 \
     --evaluation_strategy no --save_strategy no --report_to none --seed 42 "${args[@]}" ${EXTRA_ARGS:-} \
     > "$dir/train.log" 2>&1
  prev=$dir
done
echo "$(date '+%F %T') done $method order $order"
