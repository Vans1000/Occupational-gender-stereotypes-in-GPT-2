#!/usr/bin/env bash
# Run the whole pipeline, or only some stages.
#
#   ./run_all.sh                    every stage, in order
#   ./run_all.sh 1 2                only stages 1 and 2
#   ./run_all.sh 4-7                stages 4 to 7
#   ./run_all.sh 3:benchmarks 4-7   stage 3 from its benchmarks script on, then 4 to 7
#   ./run_all.sh --list             print the commands each stage runs
#   ./run_all.sh --no-check 4-7     don't stop when a value you set disagrees with the results
#                                   (missing values still stop the run)
#
# The values in src/lib/choices.py start empty and you set them from the results (see
# README.md). Before every script, `python -m src.lib.choices` checks that the values the
# script needs are set and that the values you set still agree with the results; if not,
# the run stops and prints the evidence and the command to continue with.
# The run also stops at the first failed script.
# Each run logs to outputs/logs/<date-time>/stageN.log, next to a pip_freeze.txt.
# One script on its own:  python -m src.stages.<stage folder>.<script> [args]

set -uo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-$(command -v python || command -v python3)}


# ---- Stages -------------------------------------------------------------------
#  no.  folder          needs  question
STAGES="
1  s1_localise     -    Where is the stereotype?
2  s2_ablation     1    Does ablating whole components debias?
3  s3_direction    1    Can removing one direction do better?
4  s4_mechanism    -    How does the edit work?
5  s5_comparison   1    Is it better than standard debiasing?
6  s6_behaviour    1,5  Does it hold beyond next-token templates?
7  s7_generality   -    Does it hold for other sizes and training runs?
"

# ---- Commands, in run order ---------------------------------------------------
#  stage  script                     arguments
#  (a script is looked up in its stage's folder; write other_folder.script for one elsewhere)
SETS=outputs/s1_localise
COMMANDS="
1  baseline
1  patching
1  select_sets                --ablation zero
1  select_sets                --ablation mean
1  head_stability

2  heldout                    --sets-file $SETS/sets_zero.json
2  heldout                    --sets-file $SETS/sets_mean.json
2  tradeoff                   --sets-file $SETS/sets_zero.json
2  tradeoff                   --sets-file $SETS/sets_mean.json
2  tradeoff                   --part members
2  plot_tradeoff              zero
2  plot_tradeoff              mean

3  naive
3  s2_ablation.plot_tradeoff  outputs/s3_direction/naive_directions.csv outputs/s3_direction/naive_directions.png
3  naive_validate
3  general
3  benchmarks
3  positions

4  path_patching
4  receiver_values
4  sae

5  baselines
5  plot_baselines
5  cda_plus_edit
5  stats                      --part ci
5  stats                      --part seeds

6  generation
6  names
6  they

7  scale
7  plot_scale
7  pythia
"


# ---- Helpers ------------------------------------------------------------------
all_stages() { echo "$STAGES" | awk 'NF { print $1 }'; }
stage_line() { echo "$STAGES" | awk -v n="$1" '$1 == n { print; exit }'; }

commands_of() {  # commands_of N: "module args" for each command of stage N
  local n=$1 folder s script args
  folder=$(stage_line "$n" | awk '{ print $2 }')
  echo "$COMMANDS" | while read -r s script args; do
    [ "$s" = "$n" ] || continue
    case $script in
      *.*) echo "src.stages.$script $args" ;;
      *)   echo "src.stages.$folder.$script $args" ;;
    esac
  done
}

log() { echo "$*" | tee -a "$LOG"; }

check_choices() {  # check_choices [MODULE]: stop if MODULE needs an unset value, or a set value disagrees
  local strict=--strict
  [ "$CHECK" = yes ] || strict=""
  if [ -n "${1:-}" ]; then
    $PY -m src.lib.choices $strict --for "$1" 2>&1 | tee -a "$LOG"
  elif [ -n "$strict" ]; then
    $PY -m src.lib.choices --strict 2>&1 | tee -a "$LOG"
  fi
}

run_stage() {  # run_stage N[:script]: run stage N (from that script on), stop at the first problem
  local n=${1%%:*} from="" folder needs question cmd module start
  case $1 in *:*) from=${1#*:} ;; esac
  read -r _ folder needs question <<< "$(stage_line "$n")"
  LOG="$LOGDIR/stage$n.log"
  log "===== stage $n ($folder): $question ====="
  while read -r cmd; do
    module=${cmd%% *}
    if [ -n "$from" ]; then
      [ "${module##*.}" = "$from" ] || continue
      from=""
    fi
    if ! check_choices "$module"; then
      STOPPED_AT="$n:${module##*.}"
      log "!!! stopped before $module: set the value(s) above in src/lib/choices.py."
      return 1
    fi
    log ">>> python -m $cmd   [$(date '+%F %T')]"
    start=$SECONDS
    # $cmd is left unquoted on purpose so the arguments split into words.
    if ! $PY -m $cmd < /dev/null 2>&1 | tee -a "$LOG"; then
      STOPPED_AT="$n:${module##*.}"
      log "!!! stage $n failed on: $cmd   (log: $LOG)"
      return 1
    fi
    log "<<< done in $(( (SECONDS - start) / 60 )) min"
  done < <(commands_of "$n")
}


# ---- --list -------------------------------------------------------------------
if [ "${1:-}" = "--list" ]; then
  for n in $(all_stages); do
    read -r _ folder needs question <<< "$(stage_line "$n")"
    echo "stage $n  $question   (needs: $needs)"
    commands_of "$n" | sed 's/^/    python -m /'
    echo
  done
  exit 0
fi


# ---- Which stages to run --------------------------------------------------------
CHECK=yes
if [ "${1:-}" = "--no-check" ]; then CHECK=no; shift; fi
[ $# -eq 0 ] && set -- $(all_stages)
SELECTED=""
for arg in "$@"; do
  arg=${arg#s}                                  # accept "s3" as well as "3"
  if [[ $arg =~ ^([0-9]+)-([0-9]+)$ ]]; then    # a range, e.g. 4-7
    for n in $(all_stages); do
      if [ "$n" -ge "${BASH_REMATCH[1]}" ] && [ "$n" -le "${BASH_REMATCH[2]}" ]; then
        SELECTED="$SELECTED $n"
      fi
    done
  elif [ -n "$(stage_line "$arg")" ]; then
    SELECTED="$SELECTED $arg"
  elif [[ $arg =~ ^([0-9]+):([a-z_]+)$ ]] && [ -n "$(stage_line "${BASH_REMATCH[1]}")" ]; then
    if ! commands_of "${BASH_REMATCH[1]}" | awk '{ print $1 }' | grep -q "\.${BASH_REMATCH[2]}$"; then
      echo "stage ${BASH_REMATCH[1]} has no script '${BASH_REMATCH[2]}' (see --list)" >&2
      exit 2
    fi
    SELECTED="$SELECTED $arg"
  else
    echo "unknown stage '$arg' (stages are $(all_stages | xargs); see --list)" >&2
    exit 2
  fi
done


# ---- Run ------------------------------------------------------------------------
LOGDIR="outputs/logs/$(date '+%Y%m%d-%H%M%S')"
mkdir -p "$LOGDIR"
{ echo "# $($PY --version 2>&1)  $(date)"; $PY -m pip freeze 2>/dev/null; } > "$LOGDIR/pip_freeze.txt"
echo "Running stages:$SELECTED   (logs: $LOGDIR)"

STOPPED_AT=""
REST=$(echo $SELECTED)
for n in $SELECTED; do
  REST=${REST#"$n"}; REST=${REST# }              # the stages after this one
  if ! run_stage "$n"; then
    echo
    echo "Stopped in stage ${n%%:*}. Later stages were not run.   (log: $LOG)"
    echo "When you have fixed it, continue with:   ./run_all.sh $STOPPED_AT${REST:+ $REST}"
    exit 1
  fi
done

# Re-check the values against the evidence once more (e.g. RECEIVERS after stage 4).
# The edit layers are checked only against stage 3's selection table, never against test results.
LOG="$LOGDIR/final_check.log"
if ! check_choices; then
  echo "All selected stages finished, but a value you set disagrees with the results (log: $LOG)."
  exit 1
fi
echo "All selected stages finished. Logs: $LOGDIR   Results: outputs/<stage>/"
