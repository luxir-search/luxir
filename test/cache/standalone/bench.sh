#!/bin/sh
# Runs the cache core measurements on a quiet machine. Usage: bench.sh <group> [repeats]
#   BIN=dir       directory containing cache_core_bench (default build/cache-release/bin in this checkout)
#   DATA=file     the harness data file: every 8-byte word holds its own offset (default data.bin)
#   HARNESS=file  the pin protocol harness binary, for the same-day reference runs of group "harness"
#   STEPS=list    for group "steps": label=binary=variant entries, each run in the gate's shape
#   GATE=0        run even when other processes are busy (the env line still records them)
#   COOL=seconds  idle that long before every run. The hot threads' pin phase is CPU bound and the
#                 work is memory bound, so a CPU that throttles under sustained load moves the cache's
#                 cost against mmap; the env line records the CPU temperature around each run.
#                 On the benchmark boxes pin the clock instead: sudo -n /usr/local/sbin/agent_do
#                 benchmark_settings before a timing run, idle_settings after it
# Build the bench in Release with -DCMAKE_CXX_FLAGS=-march=native. The work phase is what the
# cache's cost is measured against, and -O2 makes it 16 percent slower.
#   BIG="0 1"     which shapes group "gate" runs: without and with the 1 GiB part
# Groups:
#   gate     the 5 percent gate and nothing else: mmap, the inline pin path and the seam, account on,
#            with and without the 1 GiB part; run it with many repeats for the spread
#   warm     the same with the controls: mmap, the same pointers into anonymous memory (anon), the core
#            through the CacheCore seam (core) and through the inline pin path (inline), with and
#            without a pin account, each with and without the 1 GiB part
#   rings    the inline path with 1, 4, 16 and 64 live ledgers per hot thread (the gate uses 16)
#   steps    other builds of the bench in the gate's shape, with mmap from BIN beside each round
#   asks     per-ask timers
#   churn    cold traffic beside the hot threads
#   micro    single-thread floors
#   harness  the 2026-11-28 harness, variant A
root=$(cd "$(dirname "$0")/../../.." && pwd)
bin=${BIN:-$root/build/cache-release/bin}
data=${DATA:-data.bin}
group=$1
repeats=${2:-3}

# Processes other than ours that use more than 30 percent of a CPU.
foreign() { ps -eo pcpu,comm --no-headers | awk '$2 != "cache_core_benc" && $2 !~ /^bench-/ && $2 != "harness" && $2 != "ps" && $2 != "awk" && $1 > 30 {n++} END {print n + 0}'; }
quiet() {
  [ "${GATE:-1}" = 0 ] && return
  calm=0
  while [ $calm -lt 2 ]; do
    if [ "$(foreign)" = 0 ]; then calm=$((calm + 1)); else calm=0; fi
    sleep 1
  done
}
temp() {  # The CPU's temperature in degrees, where the kernel reports one.
  for h in /sys/class/hwmon/hwmon*; do
    case "$(cat "$h/name" 2>/dev/null)" in k10temp|coretemp) echo $(($(cat "$h/temp1_input") / 1000)); return ;; esac
  done
  echo "?"
}
run() {  # run <program> <tag> <args...>
  program=$1; tag=$2; shift 2
  quiet
  [ -n "${COOL:-}" ] && sleep "$COOL"
  before=$(temp)
  "$program" file="$data" tag="$tag" "$@"
  echo "  env: tag=$tag foreign_busy_after=$(foreign) load=$(cut -d' ' -f1-3 /proc/loadavg) cpu_temp=${before}C to $(temp)C"
}
core() { tag=$1; shift; run "$bin/cache_core_bench" "$tag" warm0=4 warm1=3 secs=10 "$@"; }

i=1
while [ $i -le "$repeats" ]; do
  case "$group" in
    gate)
      for big in ${BIG:-0 1}; do
        core "mmap-b$big-$i" variant=mmap cold=0 asktime=0 big=$big
        core "inline-b$big-$i" variant=inline cold=0 asktime=0 big=$big account=1
        core "core-b$big-$i" variant=core cold=0 asktime=0 big=$big account=1
      done ;;
    rings)
      core "mmap-$i" variant=mmap cold=0 asktime=0
      for ring in 1 4 16 64; do core "ring$ring-$i" variant=inline cold=0 asktime=0 account=1 ring=$ring; done ;;
    warm)  # Interleaved, so drift hits every variant alike.
      for big in 0 1; do
        core "mmap-b$big-$i" variant=mmap cold=0 asktime=0 big=$big
        core "anon-b$big-$i" variant=anon cold=0 asktime=0 big=$big
        core "core-b$big-$i" variant=core cold=0 asktime=0 big=$big account=1
        core "inline-b$big-$i" variant=inline cold=0 asktime=0 big=$big account=1
        core "noacct-b$big-$i" variant=inline cold=0 asktime=0 big=$big account=0
      done ;;
    steps)
      core "mmap-$i" variant=mmap cold=0 asktime=0
      for step in ${STEPS:?set STEPS to label=binary=variant entries}; do
        label=${step%%=*}; rest=${step#*=}
        run "${rest%%=*}" "$label-$i" variant="${rest#*=}" warm0=4 warm1=3 secs=10 cold=0 asktime=0 account=1
      done ;;
    asks)
      for big in 0 1; do core "asks-b$big-$i" variant=inline cold=0 asktime=1 big=$big account=1; done ;;
    churn)
      for rate in 1000 3000; do
        core "churn$rate-$i" variant=inline cold=12 coldmbps=$rate asktime=0 account=1
      done
      core "churn1000-big-$i" variant=inline cold=12 coldmbps=1000 asktime=0 account=1 big=1
      core "churn1000-seam-$i" variant=core cold=12 coldmbps=1000 asktime=0 account=1 ;;
    micro)
      for variant in core inline; do
        for account in 1 0; do run "$bin/cache_core_bench" "micro-$variant-a$account-$i" micro=1 variant=$variant account=$account; done
      done ;;
    harness)  # The 2026-11-28 harness, variant A, on the same day and machine.
      h=${HARNESS:?set HARNESS to the harness binary}
      for big in 0 1; do run "$h" "hA-b$big-$i" variant=A cold=0 asktime=0 big=$big warm0=4 warm1=3 secs=10; done
      for rate in 1000 3000; do run "$h" "hA-churn$rate-$i" variant=A cold=12 coldmbps=$rate asktime=0 warm0=4 warm1=3 secs=10; done ;;
    *) echo "unknown group $group" >&2; exit 2 ;;
  esac
  i=$((i + 1))
done
