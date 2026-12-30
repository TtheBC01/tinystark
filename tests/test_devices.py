"""Which device the tinygrad backend's kernels run on.

`device=` at setup and at prove chooses, or `TINYSTARK_DEVICE` for a prover
run by hand: the CPU, which is what it is when nothing is said, or a CUDA
card (`docs/TINYGRAD_BACKEND.md`, step 8). A device is where a kernel runs.
The commitment and the proof are the same bytes wherever that is.

A card's kernels are written by tinygrad and compiled by NVRTC, of the CUDA
toolkit, and the prover launches them through the card's driver. Continuous
integration has no card and no toolkit: the tests that need either say so
and are skipped where it is missing, which is everywhere but a machine with
a card.
"""

import hashlib
import json

import numpy as np
import pytest
from tinygrad import Tensor

import tinystark as st
from tinystark import kernels
from tinystark import quant as Q


def a_model():
    rng = np.random.default_rng(3)
    hidden = Q.LinearParams(rng.integers(-128, 128, size=(6, 9)).astype(np.int8), np.zeros(6, np.int32), 8)
    last = Q.LinearParams(rng.integers(-128, 128, size=(4, 6)).astype(np.int8), np.zeros(4, np.int32), 7)
    x = rng.integers(-128, 128, size=9).astype(np.int8)
    return (lambda h: st.linear(st.activation(st.linear(h, hidden), st.relu_table()), last)), x


@pytest.fixture(scope="module")
def nvrtc():
    """The compute capability to compile for, where the CUDA toolkit's
    compiler is on this machine."""
    arch = kernels.cuda_arch()
    try:
        kernels._cuda_renderer(arch)
    except kernels.NoCompiler as error:
        pytest.skip(str(error))
    return arch


@pytest.fixture
def card_prover(prover_binary, tmp_path, monkeypatch, nvrtc):
    """The prover's binary, where it was built with the tinygrad backend and
    this machine has a card."""
    for name in ("TINYSTARK_BACKEND", "TINYSTARK_KERNEL_PACK", "TINYSTARK_DEVICE", "TINYSTARK_DEVICE_PACK"):
        monkeypatch.delenv(name, raising=False)
    model, _ = a_model()
    st.export(model, (9,)).write(tmp_path / "probe")
    result = st.Prover(prover_binary, backend="tinygrad").setup(tmp_path / "probe", "insecure-test")
    if "built without the tinygrad backend" in result.stderr:
        pytest.skip("the prover was built without the tinygrad backend")
    import ctypes

    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        pytest.skip("no CUDA driver on this machine")
    if nvrtc == kernels.CUDA_DEFAULT_ARCH and kernels.cuda_arch() == kernels.CUDA_DEFAULT_ARCH:
        from tinygrad.runtime.autogen import cuda

        count = ctypes.c_int()
        if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value < 1:
            pytest.skip("no CUDA card on this machine")
    return prover_binary


def test_a_device_is_named_or_left_out(prover_binary, tmp_path):
    for name in ("cuda", "GPU", "WEBGPU", ""):
        with pytest.raises(ValueError, match="device must be one of"):
            st.Prover(prover_binary, backend="tinygrad", device=name)
        with pytest.raises(ValueError, match="device must be one of"):
            st.prove_chain(tmp_path, tmp_path, prover=st.Prover(prover_binary), backend="tinygrad", device=name)
        with pytest.raises(ValueError, match="device must be one of"):
            kernels.write_pack(tmp_path / "pack", device=name)
    assert not (tmp_path / "pack").exists()
    # Metal is a device a pack is written for, and not yet one a prover runs
    # on: the prover has no loader for it (docs/METAL_LOADER.md).
    assert "METAL" in kernels.DEVICES and "METAL" not in st.bridge.DEVICES
    with pytest.raises(ValueError, match="device must be one of"):
        st.Prover(prover_binary, backend="tinygrad", device="METAL")
    with pytest.raises(ValueError, match="device must be one of"):
        st.prove_chain(tmp_path, tmp_path, prover=st.Prover(prover_binary), backend="tinygrad", device="METAL")
    with pytest.raises(ValueError, match="device must be one of"):
        st.setup(st.export(a_model()[0], (9,)), tmp_path / "model", parameters="insecure-test",
                 prover=st.Prover(prover_binary), backend="tinygrad", device="METAL")  # fmt: skip
    assert not (tmp_path / "model" / "kernels").exists()
    # A device is the tinygrad backend's alone.
    for name in (None, "simd"):
        with pytest.raises(ValueError, match="a device is the tinygrad backend's"):
            st.Prover(prover_binary, backend=name, device="CUDA")
        with pytest.raises(ValueError, match="a device is the tinygrad backend's"):
            st.prove_chain(tmp_path, tmp_path, prover=st.Prover(prover_binary), backend=name, device="CPU")
    # Named, it is the prover's environment's; left out, nothing is said.
    prover = st.Prover(prover_binary, backend="tinygrad", kernels=tmp_path, device="CUDA")
    assert prover.device == "CUDA" and prover._environment()["TINYSTARK_DEVICE"] == "CUDA"
    assert "TINYSTARK_DEVICE_PACK" not in prover._environment()
    left_out = st.Prover(prover_binary, backend="tinygrad", kernels=tmp_path)
    assert left_out.device is None
    assert left_out._environment().get("TINYSTARK_DEVICE") == __import__("os").environ.get("TINYSTARK_DEVICE")
    # A model that was not set up for a device has no kernels for it.
    (tmp_path / "kernels").mkdir()
    (tmp_path / "kernels" / kernels.MANIFEST_FILE).write_text("{}")
    with pytest.raises(st.ProverError, match="no kernels for the device CUDA"):
        st.prove_chain(tmp_path, tmp_path, prover=st.Prover(prover_binary), backend="tinygrad", device="CUDA")


WITHOUT_THE_TOOLKIT = """
import sys
from tinygrad.runtime.support import c

found = c.DLL.findlib
c.DLL.findlib = staticmethod(
    lambda name, paths, extra_paths=(): (
        None if name in ("cuda", "nvrtc") else found(name, paths, list(extra_paths))
    )
)
from tinystark import kernels
from tinystark.__main__ import main

assert kernels.cuda_arch() == kernels.CUDA_DEFAULT_ARCH, kernels.cuda_arch()
try:
    kernels.render_fold_line(16, "CUDA", "sm_80")
except kernels.NoCompiler as error:
    assert "NVRTC, a library of the CUDA toolkit" in str(error), error
else:
    raise AssertionError("a card's kernel was written with no compiler")
asked = ["kernels", sys.argv[1], "--device", "CUDA", "--max-log-size", "5", "--min-log-rows", "4"]
assert main(asked) == 2
print("as it should be")
"""


def test_without_its_compiler_a_cards_pack_is_not_written_and_neither_is_the_cpus(tmp_path):
    """A machine without the CUDA toolkit: tinygrad finds no NVRTC. A card's
    pack is then refused in words, with nothing written, and the card's
    capability is taken to be the one every card of these years has.

    In a process of its own, where tinygrad is kept from finding the two
    libraries: this one may have them open."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    # The package as this process has it, installed or not.
    package = str(Path(kernels.__file__).resolve().parents[1])
    path = os.pathsep.join(filter(None, [package, os.environ.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", WITHOUT_THE_TOOLKIT, str(tmp_path / "pack")],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ, PYTHONPATH=path),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "as it should be"
    assert "no kernels written" in result.stderr and "NVRTC" in result.stderr
    # Not the card's pack, and not the CPU's before it.
    assert not (tmp_path / "pack").exists()


def test_a_devices_pack_has_no_size_it_was_not_asked_for():
    # What is refused before a compiler is looked for.
    for fewest in (3, 21, 0):
        with pytest.raises(ValueError, match="rows at the fewest"):
            kernels.device_log_rows(fewest)
    assert kernels.device_log_rows(4) == kernels.DEVICE_LOG_ROWS
    assert kernels.device_log_rows(16) == (16, 20)
    for most in (4, 25):
        with pytest.raises(ValueError, match="values at the most"):
            kernels.render_device_pack((), "CUDA", "sm_80", None, most)
    with pytest.raises(ValueError, match="a device's pack is for"):
        kernels.render_device_pack((), "CPU")
    # Unasked, a device's pack begins at the FFT of 2^16 values: one for
    # smaller columns alone would be empty, and is not written.
    with pytest.raises(ValueError, match="would have no kernel"):
        kernels.render_device_pack((), "CUDA", "sm_80", None, 15)
    # A lift is by a ratio below its rows, of rows of one word or of eight,
    # and it and the hashing of pairs are a device's alone.
    assert kernels.lift_log_ratios(12) == tuple(range(1, 12))
    for refused in ((12, 12, 1), (12, 0, 1), (12, 3, 4), (13, 3, 1)):
        with pytest.raises(ValueError, match="no lift"):
            kernels.render_lift(*refused, "CUDA", "sm_80")
    with pytest.raises(ValueError, match="no lift"):
        kernels.render_lift(12, 3, 1, "CPU")
    for device, log_rows in (("CPU", 12), ("CUDA", 13)):
        with pytest.raises(ValueError, match="no hashing of"):
            kernels.render_blake2s_compress_pairs(log_rows, device, "sm_80")
        # Nor is a point's weights, or the sum of a column times them in
        # parts: they read what is left on a device.
        with pytest.raises(ValueError, match="no weights of"):
            kernels.render_barycentric_weights(log_rows, device, "sm_80")
        with pytest.raises(ValueError, match="no sum in parts of"):
            kernels.render_inner_product_parts(log_rows, device, "sm_80")
    # A column's neighbouring rows are a row back or a row on, of 2^6 rows
    # and more; and they and the pick of words are a device's alone.
    for refused in ((5, 1), (27, 1), (8, 0), (8, 2)):
        with pytest.raises(ValueError, match="no neighbouring rows"):
            kernels.render_neighbour(*refused, "CUDA", "sm_80")
    with pytest.raises(ValueError, match="no neighbouring rows"):
        kernels.render_neighbour(8, 1, "CPU")
    with pytest.raises(ValueError, match="no pick of words"):
        kernels.render_pick("CPU")
    # A sum is in parts of 2^8 rows, and in sixteen at the fewest.
    assert [kernels.inner_product_parts_of(log_rows) for log_rows in kernels.DEVICE_LOG_ROWS] == [
        16, 16, 16, 256, 4096,
    ]  # fmt: skip
    # The CPU has no kernels of a device's sizes, and a device none of the
    # CPU's alone.
    with pytest.raises(ValueError, match="no fold of 2\\^16 rows"):
        kernels.render_fold_line(16)
    with pytest.raises(ValueError, match="device must be one of"):
        kernels.render_fold_line(16, "GPU")


def test_a_devices_pack_is_beside_the_cpus_and_changes_none_of_it(tmp_path, nvrtc):
    """A pack for a card: its manifest says how each kernel is launched and
    where its image is, and the CPU's pack beside it is the one every pack
    has."""
    texts = kernels.read_structures("prover/tests/data/kernels/constraints.json")[:2]
    pack = kernels.write_pack(tmp_path / "pack", texts, "CUDA", nvrtc, 12, 12)
    source, manifest = kernels.render_pack(tuple(texts))
    assert (pack / kernels.SOURCE_FILE).read_text() == source
    assert (pack / kernels.MANIFEST_FILE).read_text() == manifest

    beside = pack / kernels.DEVICE_DIRECTORIES["CUDA"]
    assert sorted(path.name for path in beside.iterdir()) == ["kernels.json", "kernels.ptx"]
    head = json.loads((beside / kernels.MANIFEST_FILE).read_text())
    records = head.pop("kernels")
    images = (beside / kernels.IMAGE_FILE).read_bytes()
    assert head == {
        "format": kernels.FORMAT,
        "device": "CUDA",
        "language": "PTX",
        "arch": nvrtc,
        "tinygrad": kernels.tinygrad_version(),
        "source": {"file": "kernels.ptx", "blake2s": hashlib.blake2s(images).hexdigest()},
    }
    # Every operation a device has kernels for, at the one size asked for,
    # and no sum.
    by_operation = {}
    for record in records:
        by_operation.setdefault(record["operation"], []).append(record)
    assert {name: len(found) for name, found in by_operation.items()} == {
        "blake2s_compress": 1,
        "blake2s_compress_pairs": 1,
        # By each ratio below the rows, of a column's rows and of a hash's.
        "lift": 22,
        "evaluate_layer": 12,
        "interpolate_layer": 12,
        "scale": 1,
        "accumulate_numerators": 3,
        "combine_quotients": 1,
        "fold_line": 1,
        "fold_circle_into_line": 1,
        "barycentric_weights": 1,
        "inner_product_parts": 1,
        "lookup_fractions": 2,
        # A table's constraints are evaluated on twice its rows, and a
        # column is moved there by a row back and by a row on.
        "neighbour": 2,
        "pick": 1,
        "constraint": 2,
    }
    assert {record["log_size"] for record in records} == {12, 13, 0}
    assert {record["log_size"] for record in by_operation["neighbour"]} == {13}
    assert sorted(record["step"] for record in by_operation["neighbour"]) == [-1, 1]
    assert all("step" not in record for record in records if record["operation"] != "neighbour")
    # The pick of words is of no number of rows: sixteen values, each from a
    # buffer of one.
    (pick,) = by_operation["pick"]
    assert pick["log_size"] == 0
    assert sorted((argument["role"], argument["size"]) for argument in pick["arguments"]) == sorted(
        [("output", 16)] + [(f"word_{word}", 1) for word in range(16)]
    )
    assert {record["structure"] for record in by_operation["constraint"]} == {
        kernels.structure_name(text) for text in texts
    }
    # The images are one after another, each ending with a zero byte, each
    # with its own function in it; and a launch is of threads a card starts.
    at = 0
    for record in records:
        first, length = record["image"]
        assert first == at and length > 1
        image = images[first : first + length]
        assert image[-1] == 0 and 0 not in image[:-1]
        assert image.count(record["function"].encode()) >= 1
        assert len(record["global"]) == len(record["local"]) == 3
        assert all(size >= 1 for size in record["global"] + record["local"])
        assert np.prod(record["local"]) <= 1024
        assert record["arguments"][0]["role"] == "output"
        at += length
    assert at == len(images)
    # A lift says its ratio and the words of a row by its two buffers.
    lifts = {
        (record["arguments"][0]["size"] >> 12, record["arguments"][0]["size"] // record["arguments"][1]["size"])
        for record in by_operation["lift"]
    }
    assert lifts == {(width, 1 << ratio) for width in (1, 8) for ratio in range(1, 12)}
    assert all(len(record["arguments"]) == 2 for record in by_operation["lift"])
    # The hashing of pairs reads a row's sixteen words together.
    (pairs,) = by_operation["blake2s_compress_pairs"]
    assert sorted((argument["role"], argument["size"]) for argument in pairs["arguments"]) == [
        ("output", 8 << 12),
        ("pairs", 16 << 12),
        ("parameters", 2),
        ("state", 8 << 12),
    ]
    # A point's weights are four words a row, from the domain's points and
    # twelve constants; a sum in parts takes them as they were written, and
    # writes a part's four words for each 256 rows.
    (weights,) = by_operation["barycentric_weights"]
    assert sorted((argument["role"], argument["size"]) for argument in weights["arguments"]) == [
        ("constants", 12),
        ("output", 4 << 12),
        ("x", 1 << 12),
        ("y", 1 << 12),
    ]
    (parts,) = by_operation["inner_product_parts"]
    assert [(argument["role"], argument["size"]) for argument in parts["arguments"]] == [
        ("output", 4 * 16),
        ("values", 1 << 12),
        ("weights", 4 << 12),
    ]
    # A kernel of rows is a thread to a row, a warp of them together.
    for name in (
        "fold_line",
        "combine_quotients",
        "barycentric_weights",
        "blake2s_compress",
        "blake2s_compress_pairs",
        "constraint",
    ):
        for record in by_operation[name]:
            threads = np.prod(record["global"]) * np.prod(record["local"])
            assert threads == 1 << 12, (name, record["global"], record["local"])
            assert record["local"] == [kernels.DEVICE_LOCAL, 1, 1], name
    # Written again, it is the same bytes.
    kernels.render_device_pack.cache_clear()
    again, manifest_again = kernels.render_device_pack(tuple(texts), "CUDA", nvrtc, 12, 12)
    assert again == images and manifest_again == (beside / kernels.MANIFEST_FILE).read_text()
    # Unasked, a device's pack is what reads a column where it lies on a
    # device: the FFT of columns that are then left there, their hashing,
    # and what follows a commitment.
    assert kernels.DEVICE_MIN_FFT_LOG_SIZE == 16
    assert kernels.DEVICE_HASH_LOG_ROWS == (16, 20)


def altered_images(beside, into, operation):
    """A copy of a device's pack with one operation's images made wrong, and
    its manifest made to match: one of the hash's constants is one less in
    them, or the field's modulus is."""
    into.mkdir()
    manifest = (beside / kernels.MANIFEST_FILE).read_text()
    images = bytearray((beside / kernels.IMAGE_FILE).read_bytes())
    right = b"1779033703" if operation.startswith("blake2s_compress") else b"2147483647"
    wrong = right[:-1] + bytes([right[-1] - 1])
    changed = 0
    for record in json.loads(manifest)["kernels"]:
        if record["operation"] != operation:
            continue
        first, length = record["image"]
        image = bytes(images[first : first + length])
        assert right in image, record["function"]
        images[first : first + length] = image.replace(right, wrong)
        changed += 1
    assert changed
    old = hashlib.blake2s((beside / kernels.IMAGE_FILE).read_bytes()).hexdigest()
    assert manifest.count(old) == 1
    (into / kernels.IMAGE_FILE).write_bytes(bytes(images))
    (into / kernels.MANIFEST_FILE).write_text(
        manifest.replace(old, hashlib.blake2s(bytes(images)).hexdigest())
    )
    return into


# A minute, on a machine with a card: tinygrad writes four packs.
@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_proof_made_on_a_card_is_the_same_bytes_and_is_the_cards(card_prover, tmp_path, monkeypatch, nvrtc):
    """Set up and proved with `device="CUDA"`, a model has the SIMD
    backend's commitment and proof. And they are the card's work: with a
    pack that sends the card every operation of this small model, and one of
    those made wrong, nothing the prover makes is accepted."""
    model, x = a_model()
    prover = st.Prover(card_prover)
    description = st.export(model, (9,))
    _, witness = st.run(model, Tensor(x), description)

    made = {}
    for name, how in (("simd", {"backend": "simd"}), ("card", {"backend": "tinygrad", "device": "CUDA"})):
        where = tmp_path / name
        commitment = st.setup(description, where / "model", parameters="insecure-test", prover=prover, **how)
        proof = st.prove(description, witness, where / "model", where / "run", prover=prover, **how)
        made[name] = (commitment.read_text(), proof.read_bytes())
    assert made["card"] == made["simd"]
    # Setup wrote the card's pack beside the CPU's: what reads a column
    # where it lies on a card, which for this model's small columns is
    # nothing.
    pack = tmp_path / "card" / "model" / "kernels"
    beside = pack / "cuda"
    unasked = json.loads((beside / kernels.MANIFEST_FILE).read_text())
    assert unasked["device"] == "CUDA" and unasked["arch"] == nvrtc
    assert {record["operation"] for record in unasked["kernels"]} == {
        "evaluate_layer",
        "interpolate_layer",
        "scale",
        "blake2s_compress",
        "blake2s_compress_pairs",
        "lift",
        "accumulate_numerators",
        "combine_quotients",
        "fold_line",
        "fold_circle_into_line",
        "barycentric_weights",
        "inner_product_parts",
        "lookup_fractions",
        "neighbour",
        "pick",
        "constraint",
    }
    assert min(
        record["log_size"] for record in unasked["kernels"] if record["operation"] != "pick"
    ) == kernels.DEVICE_MIN_FFT_LOG_SIZE
    # The model's own constraints are among them, a launch of 2^16 rows.
    assert {
        record["log_size"] for record in unasked["kernels"] if record["operation"] == "constraint"
    } == {kernels.DEVICE_CONSTRAINT_LOG_ROWS}
    # The CPU's pack alone is not a card's: a model set up for the CPU is
    # refused the card, and proved on the CPU as before.
    st.setup(description, tmp_path / "cpu" / "model", parameters="insecure-test", prover=prover,
             backend="tinygrad", device="CPU")  # fmt: skip
    assert not (tmp_path / "cpu" / "model" / "kernels" / "cuda").exists()
    with pytest.raises(st.ProverError, match="no kernels for the device CUDA"):
        st.prove(description, witness, tmp_path / "cpu" / "model", tmp_path / "none", prover=prover,
                 backend="tinygrad", device="CUDA")  # fmt: skip
    proof = st.prove(description, witness, tmp_path / "cpu" / "model", tmp_path / "cpu" / "run",
                     prover=prover, backend="tinygrad", device="CPU")  # fmt: skip
    assert proof.read_bytes() == made["simd"][1]

    # Every operation of the model on the card: a pack for columns of 16
    # values and more, with the model's own constraints.
    result = prover._run("symbols", str(tmp_path / "card" / "model"))
    assert result.returncode == 0, result.stderr
    structures = kernels.parse_structures(result.stdout)
    kernels.write_pack(pack, structures, "CUDA", nvrtc, 4, 12)
    everything = json.loads((beside / kernels.MANIFEST_FILE).read_text())
    assert len(everything["kernels"]) > len(structures) + 100
    proof = st.prove(description, witness, tmp_path / "card" / "model", tmp_path / "all", prover=prover,
                     backend="tinygrad", device="CUDA")  # fmt: skip
    assert proof.read_bytes() == made["simd"][1]
    right = json.loads(made["simd"][0])
    with np.load(tmp_path / "all" / "io.npz") as arrays:
        output = arrays[right["public_output"]["name"]]
    commitment = tmp_path / "card" / "model" / "commitment.json"
    assert st.verify(commitment, public_input=x, public_output=output, proof=proof, prover=prover)

    # One operation's images made wrong, the card's pack named to the prover
    # in place of the right one.
    for operation in (
        "blake2s_compress",
        "blake2s_compress_pairs",
        "evaluate_layer",
        "fold_line",
        "barycentric_weights",
        "inner_product_parts",
        "lookup_fractions",
        "constraint",
    ):
        wrong = altered_images(beside, tmp_path / f"wrong-{operation}", operation)
        monkeypatch.setenv("TINYSTARK_BACKEND", "tinygrad")
        monkeypatch.setenv("TINYSTARK_KERNEL_PACK", str(pack))
        monkeypatch.setenv("TINYSTARK_DEVICE", "CUDA")
        monkeypatch.setenv("TINYSTARK_DEVICE_PACK", str(wrong))
        run = tmp_path / f"run-{operation}"
        witness.write(run, description)
        result = prover.prove(tmp_path / "card" / "model", run, allow_commitment_mismatch=True)
        for name in ("TINYSTARK_BACKEND", "TINYSTARK_KERNEL_PACK", "TINYSTARK_DEVICE", "TINYSTARK_DEVICE_PACK"):
            monkeypatch.delenv(name)
        # It makes a proof that is not accepted, or finds that it cannot
        # make one.
        if result.returncode == 0:
            assert (run / "proof.bin").read_bytes() != made["simd"][1], operation
            assert not st.verify(commitment, public_input=x, public_output=output, proof=run / "proof.bin")
        else:
            assert not (run / "proof.bin").exists(), (operation, result.stderr)


@pytest.mark.filterwarnings("ignore::tinystark.InsecureParametersWarning")
def test_a_device_the_prover_does_not_have_is_refused(card_prover, tmp_path, monkeypatch):
    model, _ = a_model()
    description = st.export(model, (9,))
    st.setup(description, tmp_path / "model", parameters="insecure-test", prover=st.Prover(card_prover),
             backend="tinygrad")  # fmt: skip
    pack = tmp_path / "model" / "kernels"
    prover = st.Prover(card_prover, backend="tinygrad", kernels=pack)
    for name in ("cuda", "METAL", "GPU"):
        monkeypatch.setenv("TINYSTARK_DEVICE", name)
        result = prover.setup(tmp_path / "model", "insecure-test")
        assert result.returncode != 0 and "unknown device" in result.stderr, (name, result.stderr)
        assert "TINYSTARK_DEVICE" in result.stderr
    # A card is asked for, and the model was set up for the CPU alone.
    monkeypatch.setenv("TINYSTARK_DEVICE", "CUDA")
    result = prover.setup(tmp_path / "model", "insecure-test")
    assert result.returncode != 0 and "cuda" in result.stderr, result.stderr
    # The CPU is every prover's.
    monkeypatch.setenv("TINYSTARK_DEVICE", "CPU")
    assert prover.setup(tmp_path / "model", "insecure-test").returncode == 0
