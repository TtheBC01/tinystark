"""A kernel pack for the GPU of a Mac, which tinygrad names `METAL`.

`python -m tinystark kernels <dir> --device METAL` writes one beside the
CPU's (`docs/METAL_LOADER.md`, step 3): tinygrad writes each kernel in
Metal's shading language, and the compiler macOS has makes a Metal library
of it. So a Metal pack is written on a Mac, and anywhere else it is refused
in words with nothing written.

What runs everywhere, continuous integration included: the device's names,
the refusal where there is no Metal, and that tinygrad still writes a kernel
of each kind for Metal, as source, with no compiler. What needs a Mac says
so and is skipped elsewhere: a pack written there, and its kernels launched
on the GPU from the pack's own bytes.

The prover has no loader for Metal yet, so nothing here proves anything.
"""

import hashlib
import importlib.util
import json
import platform
import re
from pathlib import Path

import numpy as np
import pytest
from tinygrad import Tensor

from tinystark import kernels
from tinystark.__main__ import main

P = 2**31 - 1
ON_A_MAC = platform.system() == "Darwin"
on_a_mac = pytest.mark.skipif(not ON_A_MAC, reason="a Metal pack is written on a Mac")
STRUCTURES = "prover/tests/data/kernels/constraints.json"


def test_metal_is_a_device_a_pack_is_written_for():
    assert kernels.METAL == "METAL"
    assert kernels.DEVICES == ("CPU", "CUDA", "METAL")
    # Each device's pack is in a directory of its own beside the CPU's, and
    # says what its kernels are.
    assert kernels.DEVICE_DIRECTORIES == {"CUDA": "cuda", "METAL": "metal"}
    assert kernels.DEVICE_LANGUAGES == {"CUDA": "PTX", "METAL": "MTLB"}
    assert kernels.DEVICE_IMAGE_FILES == {"CUDA": "kernels.ptx", "METAL": "kernels.mtlb"}
    # A card's are as they were.
    assert kernels.IMAGE_FILE == "kernels.ptx"
    # A device with no pack is still refused, and so is the CPU as another
    # device.
    for name in ("metal", "MTL", "WEBGPU", ""):
        with pytest.raises(ValueError, match="device must be one of"):
            kernels.render_fold_line(16, name, "Apple9")
    with pytest.raises(ValueError, match="a device's pack is for"):
        kernels.render_device_pack((), "CPU")


def test_the_language_version_goes_by_macos_as_tinygrads_own_choice_does():
    for macos, version in (
        ("27.1", "metal4.0"),
        ("26.6.2", "metal4.0"),
        ("26.0", "metal4.0"),
        ("15.7.1", "metal3.1"),
        ("14.0", "metal3.1"),
        ("13.6", "metal3.0"),
        ("12.7", "macos-metal2.0"),
    ):
        assert kernels.metal_language_version(macos) == version, macos
    # Where there is no macOS there is no version to say.
    for not_a_mac in ("", "x.1"):
        with pytest.raises(kernels.NoCompiler, match="a Metal pack is written on a Mac"):
            kernels.metal_language_version(not_a_mac)
    # tinygrad does not say which version it chose, so the rule above is a
    # copy of its own. Its module is read as text: loading it needs macOS.
    # If this fails, tinygrad's rule has changed and the copy must follow.
    text = Path(importlib.util.find_spec("tinygrad.runtime.ops_metal").origin).read_text()
    rule = (
        '"metal4.0" if macos_major >= 26 else "metal3.1" if macos_major >= 14 else '
        '"metal3.0" if macos_major >= 13 else "macos-metal2.0"'
    )
    assert rule in text and "-std={metal_version}" in text
    assert "macos_major = int(platform.mac_ver()[0].split('.')[0])" in text
    if ON_A_MAC:
        assert kernels.metal_language_version() == kernels.metal_language_version(
            platform.mac_ver()[0]
        )


def clear_the_kernels_kept():
    """A kernel once written is kept by what it was asked as. One written
    without a compiler must not be handed to a test that has one."""
    for value in vars(kernels).values():
        if callable(getattr(value, "cache_clear", None)):
            value.cache_clear()


# A family no GPU has: what is written for it here is written by nothing else.
NO_FAMILY = "Apple0"


@pytest.fixture
def without_a_compiler(monkeypatch):
    """tinygrad's Metal renderer where macOS's compiler is not: it is made
    without the compiler tinygrad would load, and what it writes is kept as
    it is between the four letters a Metal library begins and ends with."""
    from tinygrad.renderer import Target
    from tinygrad.renderer.cstyle import CStyleLanguage, MetalRenderer

    class Kept:
        # What the compiler makes of a source: a test may say otherwise.
        made = staticmethod(lambda source: b"MTLB" + source.encode() + b"ENDT")

        def compile(self, source: str) -> bytes:
            return self.made(source)

    class Uncompiled(MetalRenderer):
        def __init__(self, target):
            CStyleLanguage.__init__(self, target)
            self.tensor_cores = []
            self.compiler = Kept()

    renderer = Uncompiled(Target(device="METAL", renderer="METAL", arch=NO_FAMILY))
    clear_the_kernels_kept()
    monkeypatch.setattr(kernels, "_metal_renderer", lambda arch: renderer)
    yield renderer.compiler
    clear_the_kernels_kept()


def test_tinygrad_writes_a_kernel_of_each_kind_for_metal(without_a_compiler):
    """Source, and not a compiled kernel: that Apple's compiler takes it and
    the GPU computes with it is seen on a Mac. This is what continuous
    integration can see: that tinygrad, at the version pinned, still writes
    each of a device's kernels in Metal's language, in the shape the pack
    and the prover's loader take."""
    (text,) = kernels.read_structures(STRUCTURES)[:1]
    on = ("METAL", NO_FAMILY)
    made = [
        kernels.render_blake2s_compress(12, *on),
        kernels.render_blake2s_compress_pairs(12, *on),
        kernels.render_lift(12, 3, 8, *on),
        kernels.render_evaluate_layer(12, 0, *on),
        kernels.render_interpolate_layer(12, 0, *on),
        kernels.render_interpolate_layer(12, 11, *on),
        kernels.render_scale(12, *on),
        kernels.render_accumulate_numerators(12, 16, *on),
        kernels.render_combine_quotients(12, *on),
        kernels.render_fold_line(12, *on),
        kernels.render_fold_circle_into_line(12, *on),
        kernels.render_barycentric_weights(12, *on),
        kernels.render_inner_product_parts(12, *on),
        kernels.render_lookup_fractions(12, 2, *on),
        kernels.render_neighbour(13, 1, *on),
        kernels.render_pick(*on),
        kernels.render_constraint(text, 12, *on),
    ]
    # Every operation a device has kernels for.
    assert {kernel.operation for kernel in made} == {
        "blake2s_compress",
        "blake2s_compress_pairs",
        "lift",
        "evaluate_layer",
        "interpolate_layer",
        "scale",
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
    words = re.compile(r"\b(float|double|half|long|ulong|uint|int|bool|char|uchar|short|ushort)\b")
    for kernel in made:
        name, source = kernel.function, kernel.source
        assert kernel.image == b"MTLB" + source.encode() + b"ENDT", name
        # One function of Metal's, by the pack's name for it, that takes its
        # buffers and then where a thread is in the launch.
        assert source.startswith("#include <metal_stdlib>\nusing namespace metal;\n"), name
        assert source.count("kernel void ") == 1 and f"kernel void {name}(" in source, name
        taken = source[source.index(f"kernel void {name}(") :].split(") {", 1)[0]
        assert taken.endswith(
            "uint3 gid [[threadgroup_position_in_grid]], "
            "uint3 lid [[thread_position_in_threadgroup]]"
        ), name
        # Every buffer is of 32-bit words, the output first: Metal binds
        # them by their place, and up to 31 of them.
        buffers = re.findall(r"device uint\* (data(\d+)_\d+)", taken)
        assert [int(place) for _, place in buffers] == list(range(len(kernel.arguments))), name
        assert taken.count("device ") == len(buffers) <= 31, name
        assert kernel.arguments[0].role == "output", name
        assert all(argument.dtype == "uint32" for argument in kernel.arguments), name
        # Whole numbers alone, of 32 bits and of 64.
        assert set(words.findall(source)) <= {"uint", "int", "long", "bool"}, name
        assert "long" not in words.findall(source) or "unsigned long" in source, name
        # A launch of threads a GPU starts: three axes, and no more in a
        # group than Metal allows any pipeline.
        groups, threads = kernel.launch
        assert len(groups) == len(threads) == 3, name
        assert all(size >= 1 for size in groups + threads), name
        assert np.prod(threads) <= 1024, name
    # A kernel of rows is a thread to a row.
    for kernel in made:
        if kernel.operation in ("fold_line", "combine_quotients", "blake2s_compress", "constraint"):
            groups, threads = kernel.launch
            assert np.prod(groups) * np.prod(threads) == 1 << 12, kernel.function
            assert threads == (kernels.DEVICE_LOCAL, 1, 1), kernel.function
    # The field's arithmetic is in 64 bits, which Metal's language has.
    assert "unsigned long" in made[6].source and "2147483647" in made[6].source


def test_what_the_compiler_made_is_looked_at_before_it_is_a_kernel(without_a_compiler):
    """A kernel of a Metal pack is a Metal library with its function in it.
    A compiler that hands back anything else has not compiled the kernel,
    and no pack is made of it."""
    on = ("METAL", NO_FAMILY)
    compiler = without_a_compiler
    # A library of another function.
    compiler.made = lambda source: b"MTLB" + source.replace("tinystark_", "another_").encode() + b"ENDT"
    with pytest.raises(RuntimeError, match="the compiler's output has no tinystark_scale_12"):
        kernels.render_scale(12, *on)
    # The kernel's function, in what does not begin as a Metal library, and
    # in what does not end as one.
    for made in (
        lambda source: b"BLTM" + source.encode() + b"ENDT",
        lambda source: b"MTLB" + source.encode(),
        lambda source: source.encode(),
    ):
        compiler.made = made
        with pytest.raises(RuntimeError, match="tinystark_scale_12 is not a Metal library"):
            kernels.render_scale(12, *on)
    # And as a library it is taken.
    compiler.made = lambda source: b"MTLB" + source.encode() + b"ENDT"
    assert kernels.render_scale(12, *on).image.startswith(b"MTLB#include <metal_stdlib>")


@pytest.mark.skipif(ON_A_MAC, reason="this machine has Metal")
def test_where_there_is_no_metal_no_pack_is_written(tmp_path, capsys):
    with pytest.raises(kernels.NoCompiler, match="a Metal pack is written on a Mac"):
        kernels.metal_arch()
    # With the GPU's family given, it is the compiler that is missing.
    with pytest.raises(kernels.NoCompiler, match="did not find on this machine"):
        kernels.render_fold_line(16, "METAL", "Apple9")
    with pytest.raises(kernels.NoCompiler, match="a Metal pack is written on a Mac"):
        kernels.render_device_pack((), "METAL", "Apple9", 12, 12)
    # Neither the device's pack nor the CPU's before it.
    for arch in (None, "Apple9"):
        with pytest.raises(kernels.NoCompiler, match="a Metal pack is written on a Mac"):
            kernels.write_pack(tmp_path / "pack", (), "METAL", arch, 12, 12)
        assert not (tmp_path / "pack").exists()
    asked = ["kernels", str(tmp_path / "pack"), "--device", "METAL", "--min-log-rows", "12"]
    for more in ([], ["--arch", "Apple9"], ["--max-log-size", "12"]):
        assert main(asked + more) == 2
        said = capsys.readouterr()
        assert "no kernels written" in said.err and "a Metal pack is written on a Mac" in said.err
        assert said.out == ""
        assert not (tmp_path / "pack").exists()
    # A size no device's pack has is refused the same wherever it is asked,
    # before the machine is asked what GPU it has.
    for arch in (None, "Apple9"):
        with pytest.raises(ValueError, match="values at the most"):
            kernels.render_device_pack((), "METAL", arch, None, 25)


# ---------------------------------------------------------------------------
# On a Mac
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def metal_pack(tmp_path_factory):
    """A pack with a Metal pack beside it, of one size, written by the
    command, with the texts of the constraints it was given."""
    texts = kernels.read_structures(STRUCTURES)[:2]
    directory = tmp_path_factory.mktemp("metal") / "pack"
    two = directory.parent / "two.json"
    two.write_text(json.dumps({"format": kernels.STRUCTURES_FORMAT, "structures": list(texts)}))
    if kernels.read_structures(two) != tuple(texts):
        pytest.fail("the two structures were not written as the prover writes them")
    clear_the_kernels_kept()
    asked = ["kernels", str(directory), "--device", "METAL", "--constraints", str(two)]
    assert main(asked + ["--min-log-rows", "12", "--max-log-size", "12"]) == 0
    return directory, texts


@on_a_mac
def test_a_metal_pack_is_beside_the_cpus_and_changes_none_of_it(metal_pack):
    pack, texts = metal_pack
    source, manifest = kernels.render_pack(tuple(texts))
    assert (pack / kernels.SOURCE_FILE).read_text() == source
    assert (pack / kernels.MANIFEST_FILE).read_text() == manifest

    beside = pack / "metal"
    assert sorted(path.name for path in pack.iterdir()) == ["kernels.c", "kernels.json", "metal"]
    assert sorted(path.name for path in beside.iterdir()) == ["kernels.json", "kernels.mtlb"]
    head = json.loads((beside / kernels.MANIFEST_FILE).read_text())
    records = head.pop("kernels")
    images = (beside / "kernels.mtlb").read_bytes()
    family = kernels.metal_arch()
    assert re.fullmatch(r"(Apple|Mac)\d+", family), family
    # A card's head, and the version of Metal's language beside the language.
    assert list(head) == ["format", "device", "language", "language_version", "arch", "tinygrad", "source"]  # fmt: skip
    assert head == {
        "format": kernels.FORMAT,
        "device": "METAL",
        "language": "MTLB",
        "language_version": kernels.metal_language_version(),
        "arch": family,
        "tinygrad": kernels.tinygrad_version(),
        "source": {"file": "kernels.mtlb", "blake2s": hashlib.blake2s(images).hexdigest()},
    }
    # The kernels a card's pack of this size has, and no other.
    counts = {}
    for record in records:
        counts[record["operation"]] = counts.get(record["operation"], 0) + 1
    assert counts == {
        "blake2s_compress": 1,
        "blake2s_compress_pairs": 1,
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
        "neighbour": 2,
        "pick": 1,
        "constraint": 2,
    }
    assert {record["structure"] for record in records if record["operation"] == "constraint"} == {
        kernels.structure_name(text) for text in texts
    }
    # The libraries are one after another with nothing between or after:
    # each as the compiler made it, from its first four letters to its last
    # four, with its own function named in it.
    at = 0
    for record in records:
        first, length = record["image"]
        assert first == at and length > 8, record["function"]
        image = images[first : first + length]
        assert image[:4] == b"MTLB" and image[-4:] == b"ENDT", record["function"]
        assert record["function"].encode() in image, record["function"]
        assert len(record["global"]) == len(record["local"]) == 3
        assert all(size >= 1 for size in record["global"] + record["local"])
        assert np.prod(record["local"]) <= 1024
        assert record["arguments"][0]["role"] == "output"
        assert len(record["arguments"]) <= 31
        at += length
    assert at == len(images)
    # Written again, it is the same bytes: the compiler's libraries too.
    clear_the_kernels_kept()
    again, manifest_again = kernels.render_device_pack(tuple(texts), "METAL", None, 12, 12)
    assert again == images and manifest_again == (beside / kernels.MANIFEST_FILE).read_text()


@on_a_mac
def test_a_metal_packs_kernels_on_the_gpu_are_the_tinygrad_programs(metal_pack):
    """The FFT's layers and `scale`, each loaded from the pack's own bytes
    and launched as its manifest says, by tinygrad's Metal runtime: the
    values are the ones the same program gives as tinygrad runs it on the
    CPU, which `test_kernels.py` holds to the proof library's arithmetic.

    This is not the prover's loader, which is not written yet. It says that
    what is in the file is a library Metal loads, with the function the
    manifest names, and that the manifest's launch is the kernel's."""
    from tinygrad import Device
    from tinygrad.device import TinyELF

    pack, _ = metal_pack
    beside = pack / "metal"
    records = json.loads((beside / kernels.MANIFEST_FILE).read_text())["kernels"]
    images = (beside / "kernels.mtlb").read_bytes()
    gpu = Device["METAL"]
    untouched = 0xDEADBEEF

    def launched(record, given):
        first, length = record["image"]
        program = gpu.runtime(
            TinyELF(
                lib=images[first : first + length],
                name=record["function"],
                target=gpu.renderer.target,
                signature=(),
            )
        )
        sizes = [argument["size"] for argument in record["arguments"]]
        buffers = [gpu.allocator.alloc(4 * size) for size in sizes]
        try:
            out = np.full(sizes[0], untouched, dtype=np.uint32)
            gpu.allocator._copyin(buffers[0], memoryview(out).cast("B"))
            for buffer, argument in zip(buffers[1:], record["arguments"][1:]):
                values = np.ascontiguousarray(given[argument["role"]], dtype=np.uint32)
                assert values.shape == (argument["size"],), record["function"]
                gpu.allocator._copyin(buffer, memoryview(values).cast("B"))
            program(
                *buffers,
                global_size=tuple(record["global"]),
                local_size=tuple(record["local"]),
                wait=True,
            )
            gpu.allocator._copyout(memoryview(out).cast("B"), buffers[0])
        finally:
            for buffer, size in zip(buffers, sizes):
                gpu.allocator.free(buffer, 4 * size)
        return out

    def on_the_cpu(program, *arrays, more=()):
        tensors = [Tensor(array, device="CPU") for array in arrays]
        return program(*tensors, *more).numpy()

    rng = np.random.default_rng(20261230)
    edges = np.array([0, 1, P - 1, P - 2, P], dtype=np.uint32)
    n, done = 1 << 12, 0
    for record in records:
        operation, layer = record["operation"], record.get("layer")
        if record["log_size"] != 12 or operation not in ("evaluate_layer", "interpolate_layer", "scale"):
            continue
        values = rng.integers(0, P, n).astype(np.uint32)
        values[rng.integers(0, n, 64)] = rng.choice(edges, 64)
        if operation == "scale":
            factor = np.array([int(rng.integers(2, P))], dtype=np.uint32)
            want = on_the_cpu(kernels.scale, values, factor)
            got = launched(record, {"values": values, "factor": factor})
        else:
            count = n >> (max(layer, 1) + 1)
            # Doubled, as the proof library's SIMD backend keeps a twiddle.
            doubled = (rng.integers(0, P, count).astype(np.uint64) * 2).astype(np.uint32)
            program = getattr(kernels, operation)
            want = on_the_cpu(program, values, doubled, more=(12, layer))
            got = launched(record, {"values": values, "twiddles": doubled})
        assert got.dtype == np.uint32 and not (got == untouched).all(), record["function"]
        assert got.tolist() == want.tolist(), record["function"]
        done += 1
    # Twelve layers each way, and the one scale.
    assert done == 25
