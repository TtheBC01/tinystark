#!/bin/bash
# Packs what another machine needs to time a model's proofs on its device, into one tar file:
# SmolLM2's on a rented card that holds them, step 6 of docs/DEVICE_COLUMNS.md, or on a
# machine with several cards, step 4 of docs/MULTI_GPU.md, or a model that is one directory,
# for the GPU of a Mac, step 5.6 of docs/METAL_ONE_MEMORY.md.
#
#   tools/card_run/pack.sh [OUT.tar]
#   MODEL=... RUN=... PROOF=... STRUCTURES=... tools/card_run/pack.sh [OUT.tar]
#
# What goes in:
#   src/      the repository as it stands here: every tracked file and every new one that is
#             not ignored. Nothing needs to be committed or pushed. No .git, no builds.
#   harness/  the timing harness, a small crate kept outside the repository: it prints where
#             a proof's time went and what the card was sent and gave back.
#   data/     the model's segments, a run's witnesses and proofs, and the model's constraint
#             structures, for which a card's pack is written.
#   run.sh, summarize.py   what is run there: see run.sh.
#
# Where they are taken from, each with a default that is this machine's:
#   CHAIN     a chain's directory, with model/segments and run0/segments
#   HARNESS   the harness's crate
#   STRUCTURES  the model's constraint structures, as `tinystark-prover symbols` printed them
#   SEGMENTS  the segments to take, by number; all of them unless given. With all of them
#             the chain is packed whole, which run.sh's chain stage needs
# Or, for a model that is not a chain, which is packed as a chain of one segment, 0:
#   MODEL     the model's directory, with model.json. A kernel pack in it is left behind: a
#             pack is written for the machine that runs
#   RUN       a run's directory, with its witness
#   PROOF     the proof of that run to hold every proof to, byte for byte
#   STRUCTURES  as above, and there is no default for it
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:-$PWD/tinystark-card-run.tar}
HARNESS=${HARNESS:-$HOME/.cache/tinystark/profile}
if [ -n "${MODEL:-}" ]; then
  for given in RUN PROOF STRUCTURES; do
    [ -n "${!given:-}" ] || { echo "MODEL is given: $given is needed too" >&2; exit 1; }
  done
  needs=("$MODEL/model.json" "$RUN" "$PROOF")
  SEGMENTS=0
else
  CHAIN=${CHAIN:-$HOME/.cache/tinystark/smollm2/reply/chain2}
  STRUCTURES=${STRUCTURES:-$HOME/.cache/tinystark/kernels/smollm2-structures.json}
  needs=("$CHAIN/model/segments" "$CHAIN/run0/segments")
fi
for needed in "${needs[@]}" "$HARNESS/src/main.rs" "$HARNESS/Cargo.lock" "$STRUCTURES"; do
  [ -e "$needed" ] || { echo "missing: $needed" >&2; exit 1; }
done
[ -n "${MODEL:-}" ] || SEGMENTS=${SEGMENTS:-$(ls "$CHAIN/model/segments")}
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/card-run.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
B=$STAGE/tinystark-card-run
mkdir -p "$B/src" "$B/harness/src" "$B/data/model/segments" "$B/data/run0/segments"

# The repository as it stands.
(cd "$REPO" && git ls-files -co --exclude-standard -z | tar --null -T - -cf - ) | tar -xf - -C "$B/src"
{
  echo "packed $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "head $(git -C "$REPO" rev-parse HEAD) on $(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
  echo "files changed or new since that commit: $(git -C "$REPO" status --porcelain | wc -l)"
  echo "sha256 of the packed source, by file, sorted:"
  (cd "$B/src" && find . -type f | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
} > "$B/SOURCE"

# The harness, with the prover where it is in the bundle.
cp "$HARNESS/src/main.rs" "$B/harness/src/main.rs"
cp "$HARNESS/Cargo.lock" "$REPO/rust-toolchain.toml" "$B/harness/"
# Built as the prover is built in the repository: for the processor of the machine that
# builds it. Without these flags the proof library's SIMD backend runs without AVX2, and the
# CPU's side of every comparison is slower than it is.
mkdir -p "$B/harness/.cargo"
cp "$REPO/.cargo/config.toml" "$B/harness/.cargo/config.toml"
sed 's#path = "[^"]*"#path = "../src/prover"#' "$HARNESS/Cargo.toml" > "$B/harness/Cargo.toml"
grep -q 'path = "../src/prover"' "$B/harness/Cargo.toml" || { echo "the harness does not name the prover by a path" >&2; exit 1; }

# The model, a run of it, and its constraints' structures.
if [ -n "${MODEL:-}" ]; then
  mkdir "$B/data/model/segments/0"
  for part in "$MODEL"/*; do
    [ "$(basename "$part")" = kernels ] || cp -r "$part" "$B/data/model/segments/0/"
  done
  cp -r "$RUN" "$B/data/run0/segments/0"
  cp "$PROOF" "$B/data/run0/segments/0/proof.bin"
else
  for segment in $SEGMENTS; do
    for part in model run0; do
      [ -d "$CHAIN/$part/segments/$segment" ] || { echo "no segment $segment in $CHAIN/$part" >&2; exit 1; }
      cp -r "$CHAIN/$part/segments/$segment" "$B/data/$part/segments/"
    done
  done
  # A chain with every segment is packed whole, with what is the chain's own: its
  # commitment, and the run's statement, its public values and its chain proof. Then the
  # prover's own command proves it there, which is run.sh's chain stage, for several devices.
  if [ "$(ls "$B/data/model/segments" | tr '\n' ' ')" = "$(ls "$CHAIN/model/segments" | tr '\n' ' ')" ]; then
    cp "$CHAIN/model/commitment.json" "$B/data/model/"
    for part in "$CHAIN"/run0/*; do
      [ -d "$part" ] || cp "$part" "$B/data/run0/"
    done
    [ -f "$B/data/run0/proof.bin" ] || { echo "the chain's run has no chain proof: $CHAIN/run0/proof.bin" >&2; exit 1; }
    echo "the chain is packed whole"
  fi
fi
cp "$STRUCTURES" "$B/data/structures.json"
cp "$REPO/tools/card_run/run.sh" "$REPO/tools/card_run/summarize.py" "$B/"
chmod +x "$B/run.sh"

tar -cf "$OUT" -C "$STAGE" tinystark-card-run
echo "wrote $OUT: $(du -h "$OUT" | cut -f1), segments: $(echo $SEGMENTS | tr '\n' ' ')"
cat "$B/SOURCE"
