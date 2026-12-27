#!/bin/bash
# Step 6 of docs/DEVICE_COLUMNS.md, on this machine: packs what a rented machine needs to time
# SmolLM2's proofs on a card that holds them, into one tar file.
#
#   tools/card_run/pack.sh [OUT.tar]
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
#   SEGMENTS  the segments to take, by number; all of them unless given
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:-$PWD/tinystark-card-run.tar}
CHAIN=${CHAIN:-$HOME/.cache/tinystark/smollm2/reply/chain2}
HARNESS=${HARNESS:-$HOME/.cache/tinystark/profile}
STRUCTURES=${STRUCTURES:-$HOME/.cache/tinystark/kernels/smollm2-structures.json}
for needed in "$CHAIN/model/segments" "$CHAIN/run0/segments" "$HARNESS/src/main.rs" "$HARNESS/Cargo.lock" "$STRUCTURES"; do
  [ -e "$needed" ] || { echo "missing: $needed" >&2; exit 1; }
done
SEGMENTS=${SEGMENTS:-$(ls "$CHAIN/model/segments")}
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
for segment in $SEGMENTS; do
  for part in model run0; do
    [ -d "$CHAIN/$part/segments/$segment" ] || { echo "no segment $segment in $CHAIN/$part" >&2; exit 1; }
    cp -r "$CHAIN/$part/segments/$segment" "$B/data/$part/segments/"
  done
done
cp "$STRUCTURES" "$B/data/structures.json"
cp "$REPO/tools/card_run/run.sh" "$REPO/tools/card_run/summarize.py" "$B/"
chmod +x "$B/run.sh"

tar -cf "$OUT" -C "$STAGE" tinystark-card-run
echo "wrote $OUT: $(du -h "$OUT" | cut -f1), segments: $(echo $SEGMENTS | tr '\n' ' ')"
cat "$B/SOURCE"
