"""Command line.

    python -m tinystark check-commitment <commitment.json> <model dir>

Computes the commitment of the model in a directory again, from its
``model.json``, ``weights.npz`` and ``wiring.npz``, and compares it with a
published one. Exit status 0: it is that model's. 1: it is not. 2: there is
no answer, because a file is missing or setup refuses the model.

    python -m tinystark kernels <pack dir> [--device CUDA | --device METAL]

Has tinygrad write the kernels of the prover's tinygrad backend into a kernel
pack: for the CPU, and with ``--device`` for a card as well, beside the
CPU's. See ``tinystark.kernels``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bridge import ProverError, commitment_differences


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tinystark")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check-commitment", help="check that a commitment is the one of a model"
    )
    check.add_argument("commitment", type=Path, help="the published commitment.json")
    check.add_argument("model_dir", type=Path, help="the directory with the model's files")
    kernels = commands.add_parser(
        "kernels",
        help="write the kernels of the prover's tinygrad backend: for the CPU, and with "
        "--device for another device as well",
    )
    kernels.add_argument("pack_dir", type=Path, help="the directory to write the pack into")
    kernels.add_argument(
        "--constraints",
        type=Path,
        help="a file of a model's constraints, as `tinystark-prover symbols` writes it: "
        "the pack then has a kernel for each of them",
    )
    kernels.add_argument(
        "--device",
        default="CPU",
        help="the device to write kernels for, by tinygrad's name for it: CPU; CUDA, whose "
        "pack is written beside the CPU's and needs NVRTC, of the CUDA toolkit; or METAL, "
        "whose pack is written beside the CPU's on a Mac",
    )
    kernels.add_argument(
        "--arch",
        help="for CUDA, the compute capability to compile for, as sm_86; for METAL, the "
        "GPU's family, as Apple9: this machine's own when it is not given",
    )
    kernels.add_argument(
        "--min-log-rows",
        type=int,
        help="write every operation a device has kernels for, for this many rows and more, "
        "as a power of two. That is for tests and for measuring a device: without it the "
        "pack has what reads a column where it lies on a device, for columns of 2^16 values and "
        "more, less what the device is no quicker at than the processor: for METAL, the FFT, "
        "the constraints and a column at a point",
    )
    kernels.add_argument(
        "--max-log-size",
        type=int,
        help="the largest column a device's kernels are for, as a power of two: 24 when it "
        "is not given. A larger column is done with the CPU's kernels",
    )
    args = parser.parse_args(arguments)
    if args.command == "kernels":
        return write_kernels(args)
    try:
        differences = commitment_differences(args.commitment, args.model_dir)
    except (OSError, ValueError, ProverError) as error:
        print(f"no answer: {error}", file=sys.stderr)
        return 2
    if differences:
        print(f"DIFFERENT: not this model's commitment. They differ in: {', '.join(differences)}")
        return 1
    print("SAME: this is the model's commitment.")
    return 0


def write_kernels(args: argparse.Namespace) -> int:
    # tinygrad is read only by the command that needs it.
    from . import kernels

    structures = () if args.constraints is None else kernels.read_structures(args.constraints)
    try:
        most = kernels.DEVICE_MAX_FFT_LOG_SIZE if args.max_log_size is None else args.max_log_size
        pack = kernels.write_pack(
            args.pack_dir, structures, args.device, args.arch, args.min_log_rows, most
        )
    except (ValueError, kernels.NoCompiler) as error:
        print(f"no kernels written: {error}", file=sys.stderr)
        return 2
    manifest = json.loads((pack / kernels.MANIFEST_FILE).read_text())
    print(f"wrote {len(manifest['kernels'])} kernels into {pack}")
    if args.device != kernels.CPU:
        beside = pack / kernels.DEVICE_DIRECTORIES[args.device]
        manifest = json.loads((beside / kernels.MANIFEST_FILE).read_text())
        print(f"wrote {len(manifest['kernels'])} kernels for {args.device} into {beside}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
