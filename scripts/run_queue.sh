#!/usr/bin/env bash
# Run a queue of experiments one at a time on one GPU. Each line of the queue file is one job:
#   vision   <config.yaml> <seed>   -> results/seeds/<config name>/seed<N>/
#   frozen   <config.yaml> <seed>   -> results/frozen_ranpac/<config name>/seed<N>/  (control: frozen backbone + RanPAC head)
#   olora    <method> <order>       -> results/llm/olora/order<k>/<method>/          (scripts/llm/run_olora.sh)
#   treelora <method> <order>       -> results/llm/treelora/<model>/order<k>/<method>/ (scripts/llm/run_treelora.sh)
# The queue file is read again before every job, so lines can be added, removed or reordered while
# it runs. A job is claimed by creating STATUS in its result folder (running, then done or failed);
# claimed jobs are skipped, so several copies of this script can share one queue on different GPUs.
# To rerun a job, delete its STATUS file (olora runs resume after their last finished task).
# To stop after the current job, create results/STOP; delete it before starting again.
#   GPU=1 MEM_GB=9 scripts/run_queue.sh scripts/queue.txt
set -u
queue=$(realpath "${1:?usage: GPU=<index> MEM_GB=<cap> scripts/run_queue.sh <queue file>}")
gpu=${GPU:-1}
mem=${MEM_GB:-9}
cd "$(dirname "$0")/.."   # the repository root

log() { echo "$(date '+%F %T') $*"; }

out_dir() {   # out_dir <kind> <a> <b>: the job's result folder
  case $1 in
    vision)   echo "results/seeds/$(basename "$2" .yaml)/seed$3" ;;
    frozen)   echo "results/frozen_ranpac/$(basename "$2" .yaml)/seed$3" ;;
    olora)    echo "results/llm/olora/order$3/$2" ;;
    treelora) echo "results/llm/treelora/${MODEL:-Qwen2.5-1.5B-Instruct}/order$3/$2" ;;
    *) return 1 ;;
  esac
}

claim() {   # print the first unclaimed job of the queue as "<kind> <a> <b> <folder>" and claim it
  local kind a b out
  while read -r kind a b _; do
    [[ -z ${kind} || ${kind} == \#* ]] && continue
    out=$(out_dir "${kind}" "${a}" "${b}") || { log "skipping bad queue line: ${kind} ${a} ${b}" >&2; continue; }
    mkdir -p "${out}"
    if (set -C; echo running > "${out}/STATUS") 2>/dev/null; then
      echo "${kind} ${a} ${b} ${out}"
      return 0
    fi
  done < "${queue}"
  return 1
}

run() {   # run <kind> <a> <b> <folder>
  case $1 in
    vision|frozen)
      local method=(); [[ $1 == frozen ]] && method=(--method frozen_ranpac)
      CUDA_VISIBLE_DEVICES=${gpu} HF_HUB_OFFLINE=1 OMP_NUM_THREADS=32 PYTHONUNBUFFERED=1 \
        .venv/bin/python main.py --config "$2" --seed "$3" --device 0 "${method[@]}" \
        --gpu_memory_limit_gb "${mem}" --results_path "$4" > "$4/train.log" 2>&1 ;;
    olora)    GPU=${gpu} GPU_MEM_CAP_GB=${mem} scripts/llm/run_olora.sh "$2" "$3" > "$4/run.log" 2>&1 ;;
    treelora) GPU=${gpu} GPU_MEM_CAP_GB=${mem} scripts/llm/run_treelora.sh "$2" "$3" > "$4/run.log" 2>&1 ;;
  esac < /dev/null
}

while true; do
  if [[ -e results/STOP ]]; then log "results/STOP found, stopping"; exit 0; fi
  job=$(claim) || break
  read -r kind a b out <<< "${job}"
  log "start  ${kind} ${a} ${b} on GPU ${gpu}"
  start=${SECONDS}
  if run "${kind}" "${a}" "${b}" "${out}"; then status=done; else status=failed; fi
  echo "${status}" > "${out}/STATUS"
  log "${status} ${kind} ${a} ${b} after $(( (SECONDS - start) / 60 )) min (${out})"
done
log "queue finished on GPU ${gpu}"
