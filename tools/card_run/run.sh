#!/bin/bash
# Times a model's proofs on a device, on the machine that has it: SmolLM2's on a rented
# NVIDIA card that holds them, step 6 of docs/DEVICE_COLUMNS.md, or another model's on the
# GPU of a Mac, step 5.6 of docs/METAL_ONE_MEMORY.md. Run from the directory pack.sh's tar
# file unpacks to:
#
#   tar -xf tinystark-card-run.tar && cd tinystark-card-run
#   ./run.sh            every stage in turn, stopping at the first that fails
#   ./run.sh measure    one stage, or several: check build packs tests measure chain collect
#   DEVICES=CUDA:0,CUDA:1 ./run.sh
#                       a machine with several cards, step 4 of docs/MULTI_GPU.md: every
#                       stage but measure, with the chain stage in its place
#
# The stages:
#   check    what the machine is, and whether it has what is needed. Installs nothing: it
#            says what is missing and how it is usually got.
#   build    the Python environment, from the repository's lock file, and the harness.
#   packs    the device's kernel pack for the model, written for this machine's device, and
#            the pack the prover's own tests of a device use. Ten minutes.
#   tests    the prover's tests of a device, on this one, before anything is timed: a pack is
#            compiled for the device of the machine that writes it, and this is another.
#   measure  each segment proved through the device, on the CPU's kernels and on the proof
#            library's own SIMD backend, in turn, which goes first changing each round; each
#            proof held to the one that came with the run, byte for byte. A model that is
#            not a chain is one segment, 0.
#   chain    where DEVICES is set, and the tar file has a whole chain: the chain proved by
#            the prover's own command, with each device named by itself and then with the
#            list, which hands the segments out, as many proofs at once as the list has
#            names. Each time from no proofs, with the seconds it took, every proof held to
#            the run's own byte for byte, and for cards which of them held anything while
#            it ran: each name is to be a card of its own, and the list all of them.
#   collect  results/summary.txt, results/rows.jsonl, and results.tar.gz to bring back.
#
# What may be set:
#   DEVICE      the device, as tinygrad names it: CUDA, or METAL on a Mac. Unset, it is
#               METAL on macOS and CUDA anywhere else.
#   DEVICES     several devices, as the prover reads a list of them: CUDA:0,CUDA:1 for a
#               machine's first two cards. The device's tests are then run on each, and
#               the stages are check build packs tests chain collect unless given
#   LISTS       what the chain stage proves the chain with, each a device or a list of
#               them, with spaces between: unset, each device of DEVICES by itself and then
#               DEVICES. A device named twice in a list has two proofs at once, and CPU is
#               the CPU's kernels, so "CUDA:0 CUDA:0,CUDA:1 CUDA:0,CUDA:0,CUDA:1,CUDA:1 CPU"
#               is one card, two, two proofs on each of two, and no card
#   CHAIN_ROUNDS  how many times the chain is proved with each of them (2)
#   SEGMENTS    the segments to time, by number; all that were packed unless given
#   ROUNDS      proofs of a segment through the device (3); CPU_ROUNDS on the CPU's kernels
#               (2); SIMD_ROUNDS on the SIMD backend (1)
#   PARAMETERS  the proof parameters' name (unreviewed-draft-1)
#   CARD_RUN_PYTHON   a Python that already has tinygrad at the repository's pin and numpy:
#               then no environment is made. (Not PYTHON, which tinygrad reads as its own.)
#   TINYSTARK_DEVICE_MEMORY   as the prover reads it: the bytes of the device that columns
#               may take. Unset, it is what a card has free less 2 GB, and an eighth of what
#               Metal recommends for a process.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$HERE/src; DATA=$HERE/data; OUT=$HERE/results; WORK=$HERE/work
PARAMETERS=${PARAMETERS:-unreviewed-draft-1}
ROUNDS=${ROUNDS:-3}; CPU_ROUNDS=${CPU_ROUNDS:-2}; SIMD_ROUNDS=${SIMD_ROUNDS:-1}
CHAIN_ROUNDS=${CHAIN_ROUNDS:-2}
# A card has held something of a proof's if its memory in use rose by this many MiB.
CARD_USED_MIB=${CARD_USED_MIB:-200}
SEGMENTS=${SEGMENTS:-$(ls "$DATA/model/segments")}
TINYGRAD_PIN=6f87158d77f66a36d5f8bbe915170b24e2acabe8
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
HARNESS=$HERE/harness/target/release/profile
PROVER=$SRC/prover/target/release/tinystark-prover
PACK=$WORK/pack
SYSTEM=$(uname -s)
# The devices of DEVICES, each once and with its number: CUDA is CUDA:0.
NAMES=()
numbered() { case $1 in *:*) echo "$1" ;; *) echo "$1:0" ;; esac; }
if [ -n "${DEVICES:-}" ]; then
  IFS=, read -ra listed <<< "$DEVICES"
  for name in "${listed[@]}"; do
    name=$(numbered "$name")
    case " ${NAMES[*]-} " in *" $name "*) ;; *) NAMES+=("$name") ;; esac
  done
  DEVICE=${NAMES[0]%%:*}
  for name in "${NAMES[@]}"; do
    [ "${name%%:*}" = "$DEVICE" ] || { echo "DEVICES names $name and a $DEVICE: a prover has one kind of device" >&2; exit 1; }
  done
fi
if [ "$SYSTEM" = Darwin ]; then DEVICE=${DEVICE:-METAL}; else DEVICE=${DEVICE:-CUDA}; fi
[ "${#NAMES[@]}" -gt 0 ] || NAMES=("$DEVICE:0")
# The directory of a device's pack, beside the CPU's: its name in small letters.
case $DEVICE in
  CUDA) DIRECTORY=cuda ;;
  METAL) DIRECTORY=metal ;;
  *) echo "no device $DEVICE: it is CUDA or METAL" >&2; exit 1 ;;
esac
TEST_PACK=$SRC/prover/target/tmp/$DIRECTORY-test
mkdir -p "$OUT" "$WORK"
if [ -n "${CARD_RUN_PYTHON:-}" ]; then PY=$CARD_RUN_PYTHON; else PY=$SRC/.venv/bin/python; fi

say() { echo "[$(date +%H:%M:%S)] $*"; }
failed() { say "FAILED: $*"; exit 1; }

check() {
  local missing=0
  {
    echo "date $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "kernel $(uname -sr)"
    echo "device $DEVICE"
    if [ "$SYSTEM" = Darwin ]; then
      echo "system macOS $(sw_vers -productVersion 2>/dev/null)"
      echo "processor $(sysctl -n machdep.cpu.brand_string 2>/dev/null), $(sysctl -n hw.ncpu 2>/dev/null) threads"
      echo "memory $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) >> 30 )) GB"
    else
      echo "processor $(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1), $(nproc) threads"
      echo "memory $(free -g 2>/dev/null | awk '/^Mem:/ {print $2}') GB"
    fi
    if [ "$DEVICE" = CUDA ]; then
      echo "card $(nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader 2>/dev/null | head -1)"
      echo "cards $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)"
      nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader 2>/dev/null | sed 's/^/card of number /'
    fi
    if [ -n "${DEVICES:-}" ]; then
      echo "devices $DEVICES"
      echo "threads for each proof of a list: the prover gives each an equal part${RAYON_NUM_THREADS:+, but RAYON_NUM_THREADS is set to $RAYON_NUM_THREADS and each proof has that many}"
    fi
    cat "$HERE/SOURCE" 2>/dev/null
  } > "$OUT/machine.txt"
  cat "$OUT/machine.txt"
  need() { # what, test, how it is usually got
    if eval "$2" >/dev/null 2>&1; then say "has $1"; else say "MISSING $1: $3"; missing=1; fi
  }
  if [ "$DEVICE" = CUDA ]; then
    need "a card and its driver" "nvidia-smi" "NVIDIA's driver; an image made for CUDA has it"
    # Loaded as the prover and tinygrad load them, by the system's loader.
    need "the driver's library, libcuda.so.1" "python3 -c \"import ctypes; ctypes.CDLL('libcuda.so.1')\"" \
      "it comes with the driver"
    need "NVRTC, the CUDA toolkit's compiler" \
      "python3 -c \"import ctypes, ctypes.util; ctypes.CDLL(ctypes.util.find_library('nvrtc') or 'libnvrtc.so')\"" \
      "the CUDA toolkit: a 'devel' image has it, a 'runtime' image may not. tinygrad writes a card's kernels with it"
  else
    need "macOS on Apple silicon" "[ \"$SYSTEM\" = Darwin ] && [ \"\$(uname -m)\" = arm64 ]" \
      "the prover's Metal loader is built for an Apple-silicon Mac, and for nothing else"
  fi
  # Compiled, not only found: on a Mac `cc` is there before the tools it stands for are.
  need "a C compiler" "echo 'int main(void){return 0;}' | cc -x c - -o \"$WORK/cc-check\"" \
    "apt install build-essential, or on a Mac the Command Line Tools (DEVELOPER_DIR names them, where cc asks for Xcode): the CPU's kernels are C"
  need "cargo, by rustup" "command -v cargo && command -v rustup" \
    "https://rustup.rs: the repository pins a nightly, which rustup fetches by itself"
  if [ -z "${CARD_RUN_PYTHON:-}" ]; then
    need "uv, or Python 3.12 and later" \
      "command -v uv || python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))'" \
      "https://docs.astral.sh/uv, or a Python of 3.12 to 3.14 with venv"
  fi
  need "the model's segments" "ls $DATA/model/segments/*/model.json" "they are in pack.sh's tar file"
  need "a proof to hold each segment's to" "ls $DATA/run0/segments/*/proof.bin" "they are in pack.sh's tar file"
  if [ "$DEVICE" = CUDA ] && [ -n "${DEVICES:-}" ]; then
    local cards; cards=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
    for name in "${NAMES[@]}"; do
      need "the card $name" "[ ${name##*:} -lt $cards ]" "the machine has $cards, numbered from 0"
    done
  fi
  if [ -n "${DEVICES:-}" ]; then
    need "a whole chain" "[ -f $DATA/model/commitment.json ] && [ -f $DATA/run0/proof.bin ]" \
      "pack.sh puts one in when it packs every segment of a chain"
  fi
  if [ "$DEVICE" = CUDA ]; then
    local mib
    mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -n "$mib" ] && [ "$mib" -lt 22000 ]; then
      say "NOTE: the card has $mib MiB. SmolLM2's first segment's columns are 16.9 GB at the most, and"
      say "      the prover leaves 2 GB of the card free: a card of 24 GB holds all three segments measured."
    fi
  fi
  [ "$missing" = 0 ] || failed "the machine lacks something above"
}

build() {
  if [ -z "${CARD_RUN_PYTHON:-}" ]; then
    if command -v uv >/dev/null; then
      (cd "$SRC" && uv sync --locked) > "$OUT/log-python.txt" 2>&1 || failed "uv sync: see results/log-python.txt"
    else
      { python3 -m venv "$SRC/.venv" && "$PY" -m pip install "numpy>=2.0,<3" \
          "tinygrad @ git+https://github.com/tinygrad/tinygrad@$TINYGRAD_PIN"; } > "$OUT/log-python.txt" 2>&1 \
        || failed "the Python environment: see results/log-python.txt"
    fi
  fi
  local arch=cuda_arch
  [ "$DEVICE" = METAL ] && arch=metal_arch
  PYTHONPATH=$SRC/python "$PY" -c "import tinygrad, tinystark.kernels as k; print('tinygrad', k.tinygrad_version(), 'for a $DEVICE device of', k.$arch())" \
    | tee "$OUT/python.txt" || failed "Python cannot import tinygrad and tinystark"
  [ -z "${RUSTFLAGS:-}" ] || say "NOTE: RUSTFLAGS is set, and replaces the repository's own flags for every build here"
  grep -q "target-cpu" "$HERE/harness/.cargo/config.toml" 2>/dev/null \
    || failed "the harness has no .cargo/config.toml with the repository's flags: its timings of the CPU would be wrong"
  say "building the harness: some minutes the first time"
  (cd "$HERE/harness" && cargo build --release --locked) > "$OUT/log-harness.txt" 2>&1 \
    || failed "the harness did not build: see results/log-harness.txt"
  say "built $HARNESS"
}

packs() {
  # Several cards share one pack, compiled for the oldest of them: a card loads kernels
  # compiled for its own kind or an older one.
  local arch=()
  if [ "$DEVICE" = CUDA ] && [ "${#NAMES[@]}" -gt 1 ]; then
    local numbers oldest
    numbers=$(printf '%s,' "${NAMES[@]##*:}")
    oldest=$(PYTHONPATH=$SRC/python "$PY" -c "import tinystark.kernels as k; print(k.oldest_arch(k.cuda_arch(n) for n in [$numbers]))") \
      || failed "asking the cards of DEVICES what they are"
    arch=(--arch "$oldest")
    say "one pack for the cards ${NAMES[*]}, compiled for $oldest"
  fi
  say "writing the model's pack for this device: about five minutes"
  PYTHONPATH=$SRC/python "$PY" -m tinystark kernels "$PACK" --constraints "$DATA/structures.json" --device "$DEVICE" ${arch[@]+"${arch[@]}"} \
    > "$OUT/log-pack.txt" 2>&1 || failed "the model's pack: see results/log-pack.txt"
  tail -n 2 "$OUT/log-pack.txt"
  say "writing the pack of the prover's own tests: about four minutes"
  PYTHONPATH=$SRC/python "$PY" -m tinystark kernels "$TEST_PACK" --device "$DEVICE" --min-log-rows 4 ${arch[@]+"${arch[@]}"} \
    --constraints "$SRC/prover/tests/data/kernels/constraints.json" > "$OUT/log-test-pack.txt" 2>&1 \
    || failed "the tests' pack: see results/log-test-pack.txt"
  tail -n 1 "$OUT/log-test-pack.txt"
}

tests() {
  # On each device named, each in processes of its own: a process has one card. Named with
  # its number only where DEVICES is set, so that a run of one device is as it was.
  local name on status
  : > "$OUT/log-tests.txt"; : > "$OUT/tests.txt"
  for name in "${NAMES[@]}"; do
    on=$name
    [ -n "${DEVICES:-}" ] || on=$DEVICE
    say "the prover's tests of a device, on $on: some minutes to build, two to run"
    echo "== on $on" >> "$OUT/log-tests.txt"
    (cd "$SRC/prover" && TINYSTARK_DEVICE=$on TINYSTARK_DEVICE_PACK=$TEST_PACK/$DIRECTORY \
      cargo test --release --locked --features tinygrad-backend --test kernels_device --test backend_device \
      && TINYSTARK_DEVICE=$on TINYSTARK_DEVICE_PACK=$TEST_PACK/$DIRECTORY \
      cargo test --release --locked --features tinygrad-backend --lib -- backends kernels::) > "$WORK/log-tests-one.txt" 2>&1
    status=$?
    cat "$WORK/log-tests-one.txt" >> "$OUT/log-tests.txt"
    echo "on $on" | tee -a "$OUT/tests.txt"
    grep -E "^test result|FAILED|panicked" "$WORK/log-tests-one.txt" | tee -a "$OUT/tests.txt"
    [ "$status" = 0 ] || failed "a test of the device failed on $on: see results/log-tests.txt. Nothing was timed"
  done
  grep -q "not run" "$OUT/log-tests.txt" && say "NOTE: a test said it was not run: see results/log-tests.txt"
  say "the device's tests pass on ${NAMES[*]}"
}

# The most memory a proof's process held, in GB, as the system's `time` says it, where
# there is one that says: a Mac's footprint, and elsewhere the most that was resident.
most_memory() { # the file `time` wrote
  awk '/peak memory footprint/ {printf "%.2f", $1 / 1e9} /Maximum resident set size/ {printf "%.2f", $NF / 1e6}' "$1" 2>/dev/null
}

one() { # way segment round
  local way=$1 segment=$2 round=$3
  unset TINYSTARK_DEVICE
  export TINYSTARK_BACKEND=tinygrad TINYSTARK_KERNEL_PACK=$PACK
  case $way in
    card) export TINYSTARK_DEVICE=$DEVICE ;;
    cpu) ;;
    simd) export TINYSTARK_BACKEND=simd ;;
  esac
  local proof=$OUT/proofs/$segment-$way.bin name=$segment-$way-$round
  local timed=()
  if [ -x /usr/bin/time ]; then
    if [ "$SYSTEM" = Darwin ]; then timed=(/usr/bin/time -l -o "$OUT/time-$name.txt"); else timed=(/usr/bin/time -v -o "$OUT/time-$name.txt"); fi
  fi
  # (An array that is empty is unset to the bash of a Mac: it is asked for only if it is set.)
  PROOF_OUT=$proof ${timed[@]+"${timed[@]}"} "$HARNESS" "$DATA/model/segments/$segment" "$DATA/run0/segments/$segment" "$PARAMETERS" \
    > "$OUT/$name.txt" 2>&1 || { say "FAILED: segment $segment, $way, round $round"; echo "$segment $way $round failed" >> "$OUT/proofs.txt"; return 1; }
  local memory; memory=$(most_memory "$OUT/time-$name.txt")
  [ -z "$memory" ] || echo "most memory $memory GB" >> "$OUT/$name.txt"
  if [ "$round" != 0 ]; then
    if cmp -s "$proof" "$DATA/run0/segments/$segment/proof.bin"; then
      echo "$segment $way $round same $(wc -c < "$proof" | tr -d ' ')" >> "$OUT/proofs.txt"
    else
      echo "$segment $way $round DIFFERENT" >> "$OUT/proofs.txt"; say "DIFFERENT PROOF: segment $segment, $way, round $round"
    fi
  fi
  say "segment $segment $way $round: $(sed -n 's/^prove  *//p' "$OUT/$name.txt")${memory:+, $memory GB}"
}

measure() {
  [ -x "$HARNESS" ] || failed "no harness: run the build stage"
  [ -f "$PACK/$DIRECTORY/kernels.json" ] || failed "no pack for the device: run the packs stage"
  mkdir -p "$OUT/proofs"; : > "$OUT/proofs.txt"
  # What each pack has kernels for, for the summary: what the device's has not is the host's.
  cp "$PACK/kernels.json" "$OUT/kernels-cpu.json"
  cp "$PACK/$DIRECTORY/kernels.json" "$OUT/kernels-device.json"
  local most=$ROUNDS
  [ "$CPU_ROUNDS" -gt "$most" ] && most=$CPU_ROUNDS
  [ "$SIMD_ROUNDS" -gt "$most" ] && most=$SIMD_ROUNDS
  # Once unmeasured: the C compiler builds the CPU's kernels the first time their pack is
  # opened. And each segment once unmeasured through the device, which reads its files in.
  local first; first=$(echo $SEGMENTS | cut -d' ' -f1)
  one cpu "$first" 0
  local orders=("cpu card simd" "card simd cpu" "simd cpu card")
  for segment in $SEGMENTS; do
    one card "$segment" 0
    for round in $(seq 1 "$most"); do
      # Which way goes first changes each round: a machine is not as quick from one minute
      # to the next, and no way has the same place in every round.
      for way in ${orders[$(( (round - 1) % 3 ))]}; do
        case $way in
          cpu) [ "$round" -le "$CPU_ROUNDS" ] && one cpu "$segment" "$round" ;;
          card) [ "$round" -le "$ROUNDS" ] && one card "$segment" "$round" ;;
          simd) [ "$round" -le "$SIMD_ROUNDS" ] && one simd "$segment" "$round" ;;
        esac
      done
    done
  done
  if grep -q "DIFFERENT\|failed" "$OUT/proofs.txt"; then
    failed "a proof differs from the run's own, or was not made: see results/proofs.txt"
  fi
  say "every proof is the run's own, byte for byte"
}

# The time, in seconds and parts of one. (A Mac's date has no parts of a second, and its
# bash no clock of its own.)
now() {
  if [ -n "${EPOCHREALTIME:-}" ]; then echo "$EPOCHREALTIME"; else perl -MTime::HiRes=time -e 'printf "%.3f\n", time'; fi
}

# Each card's memory in use, MiB, by the number nvidia-smi has for it: "0:567 1:3". That
# number is the order of the machine's slots, and the driver's number for a card, which is
# the one in a device's name, need not be the same.
cards_now() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr ',' ':' | tr '\n' ' '
}

# Whether the cards whose memory rose are the ones a device or a list of them names: right,
# or WRONG. As many cards as the list has devices, each once and but for the CPU; and where
# that is one device, a card that no other device by itself has used. Which card a device
# used is kept, but for the round that is not counted.
cards_of() { # a device or a list of them, the cards whose memory rose, the round
  local list=$1 used=$2 round=$3 wanted=0 name one="" seen=" "
  for name in $(echo "$list" | tr ',' ' '); do
    name=$(numbered "$name")
    case "$seen" in *" $name "*) continue ;; esac
    seen="$seen$name "
    [ "${name%%:*}" = CPU ] || { wanted=$((wanted + 1)); one=$name; }
  done
  [ "$(echo $used | wc -w | tr -d ' ')" = "$wanted" ] || { echo WRONG; return; }
  if [ "$wanted" = 1 ] && [ "$round" != 0 ]; then
    if grep -v "^$one " "$WORK/chain-cards.txt" 2>/dev/null | grep -q " $(echo $used)\$"; then echo WRONG; return; fi
    echo "$one $(echo $used)" >> "$WORK/chain-cards.txt"
  fi
  echo right
}

chain_once() { # round, a device or a list of them
  local round=$1 list=$2
  local label; label=$(echo "$list" | tr ',:' '+-')-$round
  local run=$WORK/chain-run
  rm -rf "$run"; cp -r "$DATA/run0" "$run"; find "$run" -name proof.bin -delete
  local before="" watcher="" host=""
  if [ "$DEVICE" = CUDA ]; then
    before=$(cards_now)
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 250 > "$OUT/chain-$label-cards.csv" 2>/dev/null &
    watcher=$!
  fi
  if [ "$SYSTEM" != Darwin ] && command -v free >/dev/null; then
    free -m -s 1 > "$WORK/chain-host.txt" 2>/dev/null &
    host=$!
  fi
  local began; began=$(now)
  TINYSTARK_BACKEND=tinygrad TINYSTARK_KERNEL_PACK=$PACK TINYSTARK_DEVICE=$list \
    "$PROVER" prove "$DATA/model" "$run" > "$OUT/chain-$label.out" 2> "$OUT/chain-$label.err"
  local status=$? ended; ended=$(now)
  # Only what this function started is stopped, each by its own number.
  [ -z "$watcher" ] || { kill "$watcher" 2>/dev/null; wait "$watcher" 2>/dev/null; }
  [ -z "$host" ] || { kill "$host" 2>/dev/null; wait "$host" 2>/dev/null; }
  local seconds; seconds=$(awk -v a="$began" -v b="$ended" 'BEGIN {printf "%.2f", b - a}')
  local same=0 of=0 proof
  for proof in $(cd "$DATA/run0" && ls proof.bin segments/*/proof.bin); do
    of=$((of + 1))
    if cmp -s "$run/$proof" "$DATA/run0/$proof"; then same=$((same + 1)); else say "DIFFERENT OR MISSING: $proof, with $list, round $round"; fi
  done
  # What each card's memory in use rose by at the most, and the cards where that is more
  # than a proof's process cannot but take.
  local rose="" used="" memory="" cards=""
  if [ -n "$watcher" ]; then
    rose=$(awk -F', *' -v before="$before" '
      BEGIN { n = split(before, each, " "); for (i = 1; i <= n; i++) { split(each[i], part, ":"); was[part[1]] = part[2] } }
      { if ($2 + 0 > most[$1]) most[$1] = $2 + 0 }
      END { for (card in most) printf "%s:%d\n", card, most[card] - was[card] }' "$OUT/chain-$label-cards.csv" | sort -n | tr '\n' ' ')
    used=$(echo $(for card in $rose; do [ "${card##*:}" -ge "$CARD_USED_MIB" ] && echo "${card%%:*}"; done))
  fi
  [ -z "$host" ] || memory=$(awk '/^Mem:/ { if (!seen) { first = $3; seen = 1 } if ($3 > most) most = $3 } END { printf "%.1f", (most - first) / 1024 }' "$WORK/chain-host.txt")
  if [ -n "$watcher" ]; then
    cards=$(cards_of "$list" "$used" "$round")
    [ "$cards" = right ] || say "THE WRONG CARDS: with $list the cards whose memory rose are: ${used:-none}"
  fi
  [ "$status" = 0 ] || say "FAILED: the chain with $list, round $round: see results/chain-$label.err"
  rm -rf "$run"
  if [ "$round" != 0 ]; then
    echo "list=$list round=$round seconds=$seconds same=$same of=$of status=$status cards=${cards:-unwatched}" \
      "rose=$(echo $rose | tr ' ' ',') used=$(echo $used | tr ' ' ',') host=${memory:-} out=chain-$label.out" >> "$OUT/chain.txt"
  fi
  say "the chain with $list, round $round: $seconds s, $same of $of proofs the run's own${used:+, on the card or cards $used}${memory:+, $memory GB more host memory}"
}

chain() {
  [ -n "${DEVICES:-}" ] || failed "the chain stage is for several devices: DEVICES=CUDA:0,CUDA:1 names two cards"
  [ -f "$DATA/model/commitment.json" ] && [ -f "$DATA/run0/proof.bin" ] \
    || failed "no whole chain in the tar file: pack.sh puts one in when it packs every segment of a chain"
  [ -f "$PACK/$DIRECTORY/kernels.json" ] || failed "no pack for the device: run the packs stage"
  say "building the prover's command"
  (cd "$SRC/prover" && cargo build --release --locked --features tinygrad-backend) > "$OUT/log-prover.txt" 2>&1 \
    || failed "the prover did not build: see results/log-prover.txt"
  local lists=${LISTS:-}
  if [ -z "$lists" ]; then
    lists="${NAMES[*]}"
    [ "${#NAMES[@]}" -gt 1 ] || [ "$DEVICES" != "${DEVICES%,*}" ] && lists="$lists $DEVICES"
  fi
  : > "$OUT/chain.txt"; rm -f "$WORK/chain-cards.txt"
  # Once unmeasured: the files are read in, and the C compiler builds the CPU's kernels the
  # first time their pack is opened.
  chain_once 0 "${NAMES[0]}"
  local round list count at several=($lists)
  count=${#several[@]}
  for round in $(seq 1 "$CHAIN_ROUNDS"); do
    # Which goes first changes each round, as in the measure stage.
    for at in $(seq 0 $((count - 1))); do
      chain_once "$round" "${several[$(( (at + round - 1) % count ))]}"
    done
  done
  if grep -qv "status=0 " "$OUT/chain.txt"; then failed "the chain was not proved every time: see results/chain.txt"; fi
  if awk '{ split($4, same, "="); split($5, of, "="); if (same[2] != of[2]) found = 1 } END { exit !found }' "$OUT/chain.txt"; then
    failed "a proof differs from the run's own, or was not made: see results/chain.txt"
  fi
  say "every proof of every chain is the run's own, byte for byte"
  if grep -q "cards=WRONG" "$OUT/chain.txt"; then
    failed "a chain was not on the cards it named: see results/chain.txt"
  fi
  [ "$DEVICE" != CUDA ] || say "each device by itself used one card, no two the same, and each list as many as it names"
}

collect() {
  # The environment's Python if there is one: the system's own may be an old one.
  local python=python3
  [ -x "$PY" ] && python=$PY
  "$python" "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" || failed "the summary"
  cat "$OUT/summary.txt"
  tar -czf "$HERE/results.tar.gz" -C "$HERE" --exclude=proofs results
  say "to bring back: $HERE/results.tar.gz, $(du -h "$HERE/results.tar.gz" | cut -f1)"
}

if [ -n "${DEVICES:-}" ]; then stages=${*:-check build packs tests chain collect}; else stages=${*:-check build packs tests measure collect}; fi
for stage in $stages; do
  case $stage in
    check|build|packs|tests|measure|chain|collect) say "== $stage"; $stage ;;
    *) failed "no stage $stage: they are check build packs tests measure chain collect" ;;
  esac
done
