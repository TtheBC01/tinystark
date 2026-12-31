#!/bin/bash
# Times a model's proofs on a device, on the machine that has it: SmolLM2's on a rented
# NVIDIA card that holds them, step 6 of docs/DEVICE_COLUMNS.md, or another model's on the
# GPU of a Mac, step 5.6 of docs/METAL_ONE_MEMORY.md. Run from the directory pack.sh's tar
# file unpacks to:
#
#   tar -xf tinystark-card-run.tar && cd tinystark-card-run
#   ./run.sh            every stage in turn, stopping at the first that fails
#   ./run.sh measure    one stage, or several: check build packs tests measure collect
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
#   collect  results/summary.txt, results/rows.jsonl, and results.tar.gz to bring back.
#
# What may be set:
#   DEVICE      the device, as tinygrad names it: CUDA, or METAL on a Mac. Unset, it is
#               METAL on macOS and CUDA anywhere else.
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
SEGMENTS=${SEGMENTS:-$(ls "$DATA/model/segments")}
TINYGRAD_PIN=6f87158d77f66a36d5f8bbe915170b24e2acabe8
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
HARNESS=$HERE/harness/target/release/profile
PACK=$WORK/pack
SYSTEM=$(uname -s)
if [ "$SYSTEM" = Darwin ]; then DEVICE=${DEVICE:-METAL}; else DEVICE=${DEVICE:-CUDA}; fi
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
  say "writing the model's pack for this device: about five minutes"
  PYTHONPATH=$SRC/python "$PY" -m tinystark kernels "$PACK" --constraints "$DATA/structures.json" --device "$DEVICE" \
    > "$OUT/log-pack.txt" 2>&1 || failed "the model's pack: see results/log-pack.txt"
  tail -n 2 "$OUT/log-pack.txt"
  say "writing the pack of the prover's own tests: about four minutes"
  PYTHONPATH=$SRC/python "$PY" -m tinystark kernels "$TEST_PACK" --device "$DEVICE" --min-log-rows 4 \
    --constraints "$SRC/prover/tests/data/kernels/constraints.json" > "$OUT/log-test-pack.txt" 2>&1 \
    || failed "the tests' pack: see results/log-test-pack.txt"
  tail -n 1 "$OUT/log-test-pack.txt"
}

tests() {
  say "the prover's tests of a device, on this one: some minutes to build, two to run"
  (cd "$SRC/prover" && TINYSTARK_DEVICE=$DEVICE TINYSTARK_DEVICE_PACK=$TEST_PACK/$DIRECTORY \
    cargo test --release --locked --features tinygrad-backend --test kernels_device --test backend_device \
    && TINYSTARK_DEVICE=$DEVICE TINYSTARK_DEVICE_PACK=$TEST_PACK/$DIRECTORY \
    cargo test --release --locked --features tinygrad-backend --lib -- backends kernels::) > "$OUT/log-tests.txt" 2>&1
  local status=$?
  grep -E "^test result|FAILED|panicked" "$OUT/log-tests.txt" | tee "$OUT/tests.txt"
  [ "$status" = 0 ] || failed "a test of the device failed on this one: see results/log-tests.txt. Nothing was timed"
  grep -q "not run" "$OUT/log-tests.txt" && say "NOTE: a test said it was not run: see results/log-tests.txt"
  say "the device's tests pass on this device"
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

collect() {
  # The environment's Python if there is one: the system's own may be an old one.
  local python=python3
  [ -x "$PY" ] && python=$PY
  "$python" "$HERE/summarize.py" "$OUT" > "$OUT/summary.txt" || failed "the summary"
  cat "$OUT/summary.txt"
  tar -czf "$HERE/results.tar.gz" -C "$HERE" --exclude=proofs results
  say "to bring back: $HERE/results.tar.gz, $(du -h "$HERE/results.tar.gz" | cut -f1)"
}

stages=${*:-check build packs tests measure collect}
for stage in $stages; do
  case $stage in
    check|build|packs|tests|measure|collect) say "== $stage"; $stage ;;
    *) failed "no stage $stage: they are check build packs tests measure collect" ;;
  esac
done
