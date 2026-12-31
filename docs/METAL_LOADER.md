# A loader for Apple's Metal

A second device for [the tinygrad backend](TINYGRAD_BACKEND.md): the GPU of an Apple-silicon
Mac, which tinygrad names `METAL`. That plan left every device after CUDA as "its own loader,
one at a time". This is the plan for the first of them.

Status on 2026-12-30: **approved by the owner on 2026-12-29, with every decision as
recommended. Step 1 is done on both machines, and the owner said to go on.
[Step 2, the seam, is built](#step-2-the-seam): the prover's code no longer names CUDA outside
its loader, and a CUDA proof is the same bytes in the same time.
[Step 3, the Metal pack, is built](#step-3-the-metal-pack): on a Mac,
`python -m tinystark kernels DIR --device METAL` writes a pack of compiled kernels, and
anywhere else it is refused.
[Step 4, the Metal loader, is built](#step-4-the-metal-loader): a prover built on a Mac
loads that pack and keeps a proof's columns on the GPU, every test of a device passes
through Metal, and DeiT-Tiny's proof there is the SIMD backend's byte for byte. It is
slower than the Mac's processor: a quarter to a half slower, 9.2 to 12.3 seconds a proof
against 7.3 to 8.9. The copies between the host's memory and the GPU's, which on a Mac are
one memory, are what step 5 is for. [Step 5 has a design](METAL_ONE_MEMORY.md), approved by
the owner, whose first five steps are built: the FFT left on the processor, which alone was
measured to bring Metal level with it; a proof's copies counted by what they were for; an
allocator that makes the host's large allocations memory Metal can wrap; columns lent to
the GPU with no copy, with which a proof through Metal is ahead of the Mac's processor;
and what the GPU makes written where the host reads it, with which no column is copied
either way and a proof through Metal takes 6.9 seconds where it took 7.4. What a Mac
gains over its processor is measured: timed in turn the three ways are level, 7.7 seconds;
Metal is a tenth ahead in a row of its own and half as slow again for one proof on an idle
machine. On that measurement a Metal pack now leaves the constraints and a column at a
point to the processor too, as it leaves the FFT, and a proof through Metal takes 6.1
seconds against 7.7: a fifth less, timed in turn, with its first proofs from an idle
machine at the processor's 7.7.**
[On this machine](#step-1-the-half-done-here) DeiT-Tiny is proved on the tinygrad backend and
through the 3080, every proof the SIMD backend's. [On the Mac](#step-1-the-half-done-on-the-mac)
the prover builds and every test passes with nothing changed, Apple's compiler takes every
kernel tinygrad writes for Metal, each computes on the GPU what tinygrad's C computes on the
CPU, and DeiT-Tiny's proof with no device is the Linux machine's byte for byte. The GPU is
quicker than the Mac's ten cores at some kernels and slower at others.
What is known below is from reading tinygrad at the pin and from those two readings. **The
model it is measured on is DeiT-Tiny**, on the owner's word, and not SmolLM2.

## The short version

- **What there is.** The prover launches tinygrad's kernels on a CUDA card and keeps a proof's
  columns there ([step 9](DEVICE_COLUMNS.md)). CUDA is the only device it can load a kernel on.
- **What this adds.** The same on a Mac's GPU: tinygrad writes the kernels in Metal's shading
  language and compiles them, and the prover loads and launches them through Apple's Metal
  framework. No kernel is written by hand, and the SIMD backend stays the default.
- **What was found here, without a Mac.** tinygrad's Metal renderer writes every kernel of a
  device's pack: 188 of 188 in the probe, SmolLM2's 110 constraints among them. That is
  source, not a compiled kernel: whether Apple's compiler takes it, and whether the GPU then
  computes what Stwo computes, is not known until it is run on a Mac.
- **What was found on the Mac.** Apple's compiler takes all of them, 894 of a test pack and
  399 of DeiT-Tiny's, in seconds, and every one gives on the GPU the words tinygrad's C gives
  on the CPU. The prover and the package build and pass their tests there as they are.
  [The reading](#step-1-the-half-done-on-the-mac).
- **What it costs.** Three pieces: a seam between the code that keeps columns on a device and
  the CUDA loader it now names directly; a Metal loader of about the CUDA loader's size (900
  lines); and a small change to the Python side. The Metal loader can be type-checked on this
  machine and run only on a Mac.
- **What is proved on the Mac: DeiT-Tiny**, the vision transformer already in the
  repository. One photograph is one proof of 36 tables, the tallest of 2^19 rows, which is
  tall enough to reach the GPU; it takes 8.4 seconds and 13 GB here on the SIMD backend, and
  6.4 seconds through the 3080, so it fits a 24 GB iMac. SmolLM2 does not: two of its ten segments need 23 and 27 GB on any
  backend. [Both are below](#the-model-it-is-measured-on).
- **What is different on Apple hardware.** The GPU's memory is the host's. A column the GPU
  holds need not be copied for the host to read it. The first version copies anyway, as a card
  does, so that step 9's code runs unchanged; removing the copies is
  [a step of its own](#one-memory), taken after it is measured.
- **What it may gain.** Not known for a whole proof, and step 1's reading says not much. Kernel
  for kernel the iMac's GPU is 3 to 9 times its ten cores at hashing, the lookup argument's
  fractions and FRI's quotients, and even or behind at the FFT's layers, the folds and the
  constraints. The 3080 is 5 to 22 times the iMac's GPU at the same kernels, and takes a
  quarter off this proof.

## What is known

### What tinygrad does for Metal, at the pin

From reading `tinygrad/runtime/ops_metal.py`, `renderer/cstyle.py` and
`runtime/support/objc.py` in the installed package.

- **It compiles a kernel into a Metal library**, the bytes Apple's tools call a `metallib` and
  which begin `MTLB`. It does so through a service of macOS's own `MTLCompiler` framework, with
  a request type that tinygrad's source says has no documentation. The language version it asks
  for goes by the macOS version: `metal3.1` from macOS 14, `metal4.0` from macOS 26.
- **It loads one** with `newLibraryWithData:error:`, finds the function by name, and makes a
  compute pipeline of it. These are Metal's public calls.
- **It launches** by making a command buffer, binding each buffer with
  `setBuffer:offset:atIndex:`, and calling `dispatchThreadgroups:threadsPerThreadgroup:` with
  the same two triples of sizes a CUDA launch has. A buffer is bound at an offset, so a kernel
  can be handed part of a buffer, as the prover hands a card an address inside one.
- **It waits** with `waitUntilCompleted` and reads the command buffer's error then. A fault in
  a kernel is reported when it is waited for, not when it is launched: as on a card.
- **Its buffers are in shared storage**: `newBufferWithLength:options:` with
  `MTLResourceStorageModeShared`, and `contents` is a pointer the host reads and writes.
- **It calls Objective-C by hand**, through `objc_msgSend`, with about twenty selectors. No
  binding library is involved, which is the model for doing the same from Rust.
- **Its own note on GitHub's macOS runners**: they have a virtual Metal device, on which
  tinygrad runs kernels one at a time and not through its batching.

### What tinygrad writes for Metal, probed here

A script outside the repository made tinygrad's `MetalRenderer` without its compiler, which
is macOS's, and rendered a device's pack with it: the default pack for columns of up to 2^16
values, with SmolLM2's constraints. It took 84 seconds and wrote nothing into the repository.

| Kernel | How many | Most buffers | Longest source, bytes | A launch: groups × threads |
| --- | --- | --- | --- | --- |
| `constraint` | 110 | 5 | 469,331 | 2048 × 32 |
| `evaluate_layer`, `interpolate_layer` | 16 each | 3 | 3,330 | 1024 × 32 |
| `lift` | 30 | 2 | 660 | 256 × (32, 4) |
| `accumulate_numerators` | 3 | 19 | 10,329 | 2048 × 32 |
| `blake2s_compress` | 1 | 19 | 40,506 | 2048 × 32 |
| `blake2s_compress_pairs` | 1 | 4 | 39,997 | 2048 × 32 |
| `lookup_fractions` | 2 | 5 | 30,335 | 2048 × 32 |
| `barycentric_weights` | 1 | 4 | 23,248 | (2, 1024) × 32 |
| `combine_quotients` | 1 | 9 | 14,612 | 2048 × 32 |
| `fold_line`, `fold_circle_into_line` | 1 each | 7 | 5,510 | 2048 × 32 |
| `neighbour` | 2 | 2 | 2,821 | 2048 × 32 |
| `pick` | 1 | 17 | 3,254 | 1 × 4 |
| `inner_product_parts` | 1 | 3 | 1,342 | (256, 4) × 16 |
| `scale` | 1 | 3 | 1,310 | 512 × 32 |

- **All 188 rendered.** Every kind of kernel a card's pack has is there.
- **The field's products are 64-bit.** The source declares them `unsigned long`, about as often
  as it declares `uint`. Metal's language has 64-bit integers on Apple's GPUs; Apple's forum
  says in buffers from language version 2.3, on GPU family Apple3 and later. No kernel here
  keeps one in a buffer: every buffer is of `uint`. **That Apple's compiler takes
  `unsigned long` and the GPU multiplies it right is step 1's first question.**
- **Nineteen buffers at the most.** Metal binds up to 31 to a function.
- **128 threads in a group at the most.** A pipeline says its own limit when it is made;
  Apple's tables have given 1024 for a Mac's GPU. The loader reads it for each kernel.
- **A constraint's source is up to 469 kB.** How long Apple's compiler takes over it is not
  known.

### What the prover's code ties to CUDA

As it stood when the plan was drafted. [Step 2](#step-2-the-seam) has since cut these ties
but the last, the names on the Python side, which are step 3's.

- **`prover/src/kernels/cuda.rs`, 903 lines, is the whole of what the prover asks of a card**:
  open, hold memory, copy to and from it, copy and fill on it, load a kernel, launch, wait.
  Nothing in it knows what a column is.
- **About a hundred lines outside it name it**, in `resident.rs`, `opening.rs`, `blake2s.rs`,
  `fft.rs`, `constraints.rs`, `lookup.rs` and `kernels.rs`: a session, a buffer, a kernel, an
  address.
- **An address is a number**, the card's own, and the prover adds to it to reach inside a
  buffer. That arithmetic is already in three small functions. Metal has no such number: a
  place in a buffer is the buffer and an offset.
- **The card's budget** is what the card had free when it was opened, less 2 GB, and a refusal
  by the driver to give memory is what makes the prover move a column out.
- **The names**: `TINYSTARK_DEVICE=CUDA`, a pack's directory `cuda`, its manifest's
  `"language": "PTX"`, the tests' file `kernels_cuda.rs`. One test today uses `METAL` as its
  example of a device the prover refuses.

### The model it is measured on

**DeiT-Tiny**, chosen by the owner on 2026-12-29 in place of SmolLM2. It is in the
repository, quantized, at `examples/models/deit_tiny`: 5.7 million weights, twelve blocks,
one photograph of 224 × 224 pixels to a proof. Nothing is downloaded to prove it.

What it is to prove, [measured here](#step-1-the-half-done-here) on 2026-12-29 with the
`unreviewed-draft-1` parameters:

| | DeiT-Tiny, one image |
| --- | --- |
| Tables | 36, by [milestone 21](measurements/m21.jsonl)'s record |
| The tallest table | 2^19 rows |
| Cells of trace | 579 million, in 2,239 columns |
| A proof on the SIMD backend | 8.4 s |
| A proof through the 3080 | 6.4 s |
| The most memory while proving | 13 to 14 GB |

- **It reaches the GPU.** A device's pack has kernels for columns of 2^16 values and more,
  and smaller ones stay the CPU's kernels'. A table of 2^19 rows is extended to 2^21.
- **It fits.** 13 to 14 GB of a Mac's 24, with no device.
- **It is proved on the tinygrad backend**, since [step 1's half here](#step-1-the-half-done-here):
  on the CPU's kernels and through this machine's card, every proof the SIMD backend's.
- **Its kernels render for Metal**: all 399, its 66 kinds of constraint among them. Not
  compiled.
- **What its columns take on a device is more than 7.2 GB, and not known beyond that.** This
  machine's card has room for 7.2 GB of columns and filled it. Until [step 5](#one-memory) a
  column kept on the GPU comes out of the same 24 GB as the host's 13, so on the Mac the
  budget will hold part of the proof on the GPU and move the rest out, as this card does.
- **The photograph.** The repository has none. The measurement uses one image made from a
  fixed seed, so that nothing is fetched and every machine proves the same pixels. What a
  proof takes does not depend on what the picture is of.

**Why not SmolLM2.** Measured here on 2026-12-29: the most memory the timing harness held
while it proved each of SmolLM2's ten segments, on the SIMD backend and on the CPU's
kernels, with no device. Every proof was the one on disk, byte for byte.

| Segment | SIMD backend, GB | The CPU's kernels, GB | On a Mac of 24 GB |
| --- | --- | --- | --- |
| 000 | 26.8 | 26.9 | No |
| 001 | 15.1 | 15.6 | Yes |
| 002 | 15.8 | 16.9 | Yes |
| 003 | 15.3 | 15.9 | Yes |
| 004 | 14.7 | 15.3 | Yes |
| 005 | 14.8 | 15.5 | Yes |
| 006 | 15.4 | 16.1 | Yes |
| 007 | 14.7 | 15.4 | Yes |
| 008 | 10.2 | 10.7 | Yes |
| 009 | 22.7 | 22.5 | Not without swapping: macOS needs some of the 24 |

The first segment and the last, which have the tall tables, do not fit, so a reply cannot be
proved whole on that machine on any backend. SmolLM2 stays the model of
[the measurement on a larger NVIDIA card](DEVICE_COLUMNS.md#step-6-prepared-what-to-take-and-what-to-run).

## The design

### One surface, two loaders

The column code is written against one surface: `Device`, `Session`, `Buffer`, `Address`,
`Kernel`. `cuda.rs` has it today. A new `metal.rs` has the same, and `kernels.rs` picks one
when the prover is built: Metal on macOS, CUDA elsewhere. Everything else says `card::` and
does not know which it has.

- **No trait and no choice at run time.** A Mac has no CUDA driver and no other machine has
  Metal, so one build has one loader. If a later device can share a machine with another, this
  becomes a choice at run time then.
- **An address becomes a type of the loader's.** For CUDA it stays the card's number. For
  Metal it is a buffer and an offset in bytes. The three functions that add to an address
  become methods of it, and nothing else changes.
- **Step 9's code is not rewritten.** Keeping columns on the device, moving them out, the
  drivers for each operation: all of it runs over the surface as it is.

### What a Metal pack holds

As a CUDA pack holds each kernel as the PTX that NVRTC made, a Metal pack holds each as the
library tinygrad's Metal compiler made, one after another in one file, with the manifest
saying where each begins and ends.

- **Written on a Mac only.** The compiler is macOS's. Anywhere else,
  `python -m tinystark kernels DIR --device METAL` says so and writes nothing, as it does for
  CUDA on a machine without NVRTC.
- **The manifest says what it was written for**: the device `METAL`, the language `MTLB`, the
  GPU family tinygrad found (its `arch`, such as `Apple9`), and the Metal language version.
  The prover refuses a pack whose device or language is not its own, and one its GPU does not
  load, with a message that says to write the pack again. It does not fall back in silence.
- **The format's name does not change.** A Metal pack is a new directory beside the CPU's
  pack, `metal`, as `cuda` is. One new field in a device manifest's head, for the language
  version, is the only addition.

### The loader

`metal.rs` opens three of the system's libraries through the system's loader, as `cuda.rs`
opens NVIDIA's driver, and declares what it calls by hand: the Objective-C runtime
(`objc_getClass`, `sel_registerName`, `objc_msgSend`, the autorelease pool's two functions),
Metal's `MTLCreateSystemDefaultDevice`, and `dispatch_data_create`.

| The prover asks | On a CUDA card | On Metal |
| --- | --- | --- |
| Open the device | `cuInit`, a context | The system's default device, a command queue |
| Memory | `cuMemAlloc` | `newBufferWithLength:options:`, shared storage |
| Send to it | `cuMemcpyHtoD` | Wait, then copy into `contents` |
| Fetch from it | `cuMemcpyDtoH` | Wait, then copy from `contents` |
| Copy on it | `cuMemcpyDtoD` | A blit, in order with the launches |
| Fill on it | `cuMemsetD32` | Wait, then the host writes `contents` |
| Load a kernel | `cuModuleLoadData` | `newLibraryWithData:error:`, a function, a pipeline |
| Launch | `cuLaunchKernel` | A command buffer: bind, dispatch, commit |
| Wait | `cuCtxSynchronize` | `waitUntilCompleted` on the last one committed, and its error |
| No memory left | The driver's refusal | No buffer returned, or the budget reached |

- **The host touches a buffer only after waiting.** On a card the driver puts a copy in line
  behind the kernels launched before it. `contents` is plain memory with no such line, so a
  send or a fetch waits first. What those waits cost is measured at step 4.
- **Objects are kept and released by hand**, with an autorelease pool around each session.
  This is where a Metal loader goes wrong quietly, and it gets a test that opens and closes
  many sessions and watches the device's allocated size.
- **A kernel's limits are checked when it is loaded**: that its image begins `MTLB`, that its
  function is in it, that the pipeline allows its threads in a group. Each check has a test
  that fails without it.

### Memory on a Mac

- **There is one memory.** A column kept "on the device" and its copy "in host memory" both
  come out of the Mac's own. On a card a column in both places costs the card once and the
  host once; on a Mac it costs the same memory twice.
- **The budget has to be the prover's.** Metal says what it recommends a process use
  (`recommendedMaxWorkingSetSize`), but giving more than there is does not fail: the system
  swaps. So the registry's own count of what columns hold is the limit, and it is set before
  a proof begins. Unset, `TINYSTARK_DEVICE_MEMORY` is proposed as half of what Metal
  recommends, because the host's part of a proof comes from the same memory. Step 4 measures
  whether half is right.

### One memory

The first version copies between a column's host memory and its Metal buffer, because that is
what step 9's code does and it lets every test of a card run on a Mac unchanged. Then:

- **A fetch could be no copy at all**: the host reads `contents`.
- **A send could be none either**, if a column's host memory were a Metal buffer from the
  start, or were handed to Metal where it lies.

Either changes what a `DeviceColumn` is when it is "in both places", which is step 9's most
careful code. It is a step of its own, after the copies and the doubled memory are measured
on the Mac, and the owner decides on that measurement.

### The Python side

- `METAL` joins `CPU` and `CUDA` as a device, by tinygrad's name for it:
  `python -m tinystark kernels DIR --device METAL`, `st.setup(..., device="METAL")`,
  `Prover(device="METAL")`.
- The one place that picks a renderer by device becomes a table of them.
- `--arch` for Metal is the GPU family, which is the machine's own when not given.

## Steps

Each ends with its tests passing and a report, and none starts without the owner's word.

| # | Step | Where | Done when |
| --- | --- | --- | --- |
| 1 | **The Mac as it is, and a reading.** **Done: [here](#step-1-the-half-done-here) and [on the Mac](#step-1-the-half-done-on-the-mac).** Build the prover and the package on the Mac with no Metal: the Rust tests, the CPU's kernels through them, the light Python tests. Then, from Python with tinygrad's own Metal runtime and no code of ours on the GPU: compile a test pack's kernels with Apple's compiler, run each against the CPU's kernel, and time a few against the CPU. Read the device's limits. **And DeiT-Tiny:** proved here on the CPU's kernels and through the 3080, which has not been done, and on the Mac with no device | Here and the Mac | A list of what did not build or pass on macOS. Whether every kernel compiles and agrees, DeiT-Tiny's constraints among them. Compile times. A first figure for the GPU against the CPU's kernels. DeiT-Tiny's proof, time and memory on both machines. **The owner decides whether to go on** |
| 2 | **The seam.** **[Built](#step-2-the-seam).** `cuda.rs`'s surface becomes the card's; an address becomes a type; the names in tests and messages stop assuming CUDA. No Metal code | Here | Every Rust and Python test passes on the 3080 as before, proofs are byte for byte the same, and a proof takes what it takes today |
| 3 | **The Metal pack.** **[Built](#step-3-the-metal-pack).** Python writes one on a Mac and refuses elsewhere. The manifest's head. A test that runs everywhere: tinygrad still renders one kernel of each kind for Metal | Here and the Mac | A pack written on the Mac, every refusal tested |
| 4 | **The Metal loader.** **[Built](#step-4-the-metal-loader).** `metal.rs`, and the prover reading a Metal pack | The Mac | The card's tests pass through Metal: every kernel bit for bit Stwo's, columns kept on the device with room and with none, whole proofs byte for byte the SIMD backend's. Each new condition removed in turn and caught. Timed |
| 5 | **One memory.** **[Designed, in a document of its own](METAL_ONE_MEMORY.md), which replaces this step and the next with six smaller ones. Approved.** Measure the copies and the doubled memory. Design columns that are not copied, and build them if the measurement says to | The Mac | A measurement and the owner's decision; if built, the same tests and a timing |
| 6 | **What a Mac gains.** **[Measured, as step 5.6 of the design](METAL_ONE_MEMORY.md#step-56-what-a-mac-gains).** DeiT-Tiny on one photograph: through Metal, on the CPU's kernels and on the SIMD backend, in turn, every proof held to step 1's byte for byte. `tools/card_run` takes a device's name and a model other than SmolLM2 | The Mac | The timings beside step 1's for the 3080, and what is still on the host |

Step 4 is the largest. Step 2 is the only one that touches code a CUDA proof runs, so it gets
the whole matrix of card tests here and a timing before and after.

### Tests

- **Every kernel, bit for bit against Stwo**, on Metal: the tests a card has today, run with
  `TINYSTARK_DEVICE=METAL` and a Metal pack. They are not rewritten for the device.
- **Whole proofs byte for byte the SIMD backend's**, with room on the device and with none.
- **Each of the loader's checks has a test that fails without it**, in the same change, and
  each is removed in turn to see that test fail.
- **A CUDA proof is unchanged by the seam**: the card's matrix here, before and after.
- **None of this runs in continuous integration** as the plan stands: see decision 7.

## Step 1, the half done here

Measured on 2026-12-29, on this machine. No code of the repository changed. The two scripts
are outside it, in `~/.cache/tinystark/deit`, with what they wrote.

### DeiT-Tiny on the tinygrad backend

Set up as a user would, with `st.setup(description, model_dir,
parameters="unreviewed-draft-1", backend="tinygrad", device="CUDA")`: 235 seconds, nearly all
of it tinygrad writing kernels and NVRTC compiling them. The CPU's pack has 307 kernels and
the card's 546, with 66 kinds of constraint. One image, made from the seed 20261229. Its
tables: 2,239 columns in the three trees, 579 million cells, the tallest 2^19 rows.

Proved by the timing harness four ways in turn, three rounds. **All twelve proofs are the
same 1,795,208 bytes.**

| | A proof, seconds | Most memory, GB |
| --- | --- | --- |
| The SIMD backend | 8.34, 8.35, 8.39 | 13.2 to 13.4 |
| The CPU's kernels | 8.28, 8.40, 8.55 | 13.8 to 13.9 |
| Through the 3080, with room for 7.2 GB of columns | 6.69, 6.36, 6.36 | 13.2 |
| Through the 3080, with no room | 11.87, 11.57, 11.65 | 14.5 to 14.7 |

A proof is the harness's `prove`: it leaves out reading the witness and the second that
prepares the model's own tree, which is 2.4 seconds with no room.

- **The card takes a quarter off**: 8.4 seconds to 6.4. By part, the SIMD backend and then the
  card: the main trace and its commitment 1.15 and 0.70; the lookup columns and theirs 2.99
  and 2.45; the proof library's part 4.25 and 3.21.
- **The card does not hold it.** Of 4,534 columns kept there, 646 were moved out, and the
  room was full at 7.22 GB. A proof sent the card 8.8 GB and fetched 10.3. So what
  DeiT-Tiny's columns take whole is more than 7.2 GB, and this card cannot say how much more.
- **With no room it is slower than the CPU**, as SmolLM2 is: 11.7 seconds, with 24 GB sent.

### Its kernels, rendered for Metal

The probe again, with DeiT-Tiny's 66 structures and columns of up to 2^21 values, which is
its tallest table extended: **399 kernels, all rendered**, in 83 seconds. At most 19 buffers
to a kernel, 128 threads in a group, 65,536 groups in a launch, and 458 kB of source.
Nothing was compiled.

### What it says

- **DeiT-Tiny does what the plan needs of it.** It reaches a device, its proofs agree on
  every backend there is, and the host's part is 13 to 14 GB.
- **The gain to expect on a Mac is small.** An RTX 3080 that cannot hold the proof takes a
  quarter off it. An iMac's GPU is a smaller one, and until step 5 it will not hold the
  proof either. The rest of step 1, on the Mac, is what says whether it is a gain at all.
- **Memory on the Mac will be near its limit**: 13 GB of host and more than 7 of columns,
  out of 24 that macOS shares.

## Step 1, the half done on the Mac

Measured on 2026-12-30 on the owner's iMac, reached over SSH: an Apple M4 with four fast
cores and six slow ones, 24 GB, macOS 26.6.2, a GPU of the family `Apple9`. The repository's
files at `3502e3a` were copied there and **nothing in them was changed for macOS**. `rustup`
and `uv` were installed in the owner's home folder there on the owner's word; the toolchain
is the pinned nightly, the C compiler is Apple's clang 21 of the command line tools, and
Python is 3.14.11, which `uv` brought. The scripts are outside the repository, in
`~/.cache/tinystark/metal` here, with what the Mac wrote.

### What builds and passes

| | On the Mac |
| --- | --- |
| The prover, optimized, with the backend's feature | builds in 34 s |
| `cargo fmt --check`; clippy with warnings refused, both builds | pass |
| The Rust tests, with overflow checks and optimized | 472 pass, each way |
| The Rust tests with the backend's feature | 595 pass |
| The same with every proof made on the CPU's kernels | 595 pass |
| The verifier without the prover | builds |
| The light Python tests, as continuous integration sets them | 1,550 pass, 34 skip themselves, in 7.5 minutes |

Nothing failed. That covers what the plan listed as untried: Stwo's SIMD backend on ARM, the
pinned nightly, and the CPU's pack compiled by Apple's clang with the prover's own flags.
The skips are the ones continuous integration has, the tests that want NVRTC, and those
that want a dataset the Mac has not downloaded.

**tinygrad writes the same C on the Mac.** The CPU's pack that `st.setup` wrote for
DeiT-Tiny there is the Linux machine's byte for byte, and so are the model's commitment and
the file of its constraints' structures.

Two things about the machine, neither the repository's:

- **Its Xcode is older than its macOS** (16.2 on 26.6.2), and `cc`, `git` and `python3` fail
  through it. The command line tools of 26.6 are beside it and work when a command is run
  with `DEVELOPER_DIR=/Library/Developer/CommandLineTools`. The machine's setting is left
  as it is.
- **Its own Python is 3.9**, older than the package takes.

### The kernels on Metal

From Python, with tinygrad's own Metal runtime and no code of the prover's on the GPU. A
script outside the repository has tinystark write each kernel of a device's pack twice: for
Metal, which Apple's compiler then compiles and tinygrad's runtime launches, and as C,
compiled by clang with the prover's flags and called on the same values. The two results
are compared word for word, once on values below 2^31 and once on any 32-bit words.

| | The prover's test pack | DeiT-Tiny's pack |
| --- | --- | --- |
| Kernels | 894 | 399 |
| Sizes | 2^4 to 2^24 | 2^16 to 2^21 |
| Constraints among them | 83 | 66 |
| **Compiled by Apple's compiler** | **894** | **399** |
| **The same words as the C on the CPU** | **894** | **399** |
| Apple's compiler, all of them | 3.5 s | 2.0 s |
| The longest one | 0.04 s | 0.24 s, a source of 458 kB |
| Loading them: a library and a pipeline each | 5.7 s | 2.3 s, the longest 1.5 s |
| What the compiler made | 5.6 MB | 2.9 MB |
| Writing them twice, in Python | 92 s | 114 s |

**What this does and does not say.** It says Apple's compiler takes what tinygrad writes,
64-bit integers and 19 buffers included, in the language version `metal4.0`, and that the
GPU computes what the same computation computes as C. It is not yet a comparison with
Stwo: the CPU's own kernels are held to Stwo by the Rust tests, which pass there, and a
device's are held to it at step 4. No kernel was stopped for running too long: the longest
launch was 23 milliseconds.

**What the GPU says of itself:**

| | |
| --- | --- |
| The largest buffer | 14.3 GB (one of 12 GB was given, one of 16 GB refused) |
| The working set macOS recommends | 19.1 GB |
| Threads in a group | 1,024; the kernels use 128 at the most |
| Its memory | the host's |

### The GPU against the CPU, kernel by kernel

One launch of 2^20 rows, waited for, against the same kernel as C on every thread of the
processor at once, each on values of its own: the time is one call's share. The same script
ran on the Linux machine for the last three columns. Milliseconds.

| Kernel, 2^20 | M4's GPU | M4's ten cores | GPU is | RTX 3080 | Ryzen's 16 threads | Card is |
| --- | --- | --- | --- | --- | --- | --- |
| The compression, leaves | 3.89 | 14.04 | 3.6× | 0.22 | 6.83 | 31× |
| The compression, pairs | 1.75 | 5.88 | 3.3× | 0.22 | 6.62 | 31× |
| The lookup argument's fractions | 2.19 | 19.29 | 8.8× | 0.19 | 8.51 | 45× |
| A point's weights | 1.72 | 14.12 | 8.2× | 0.15 | 11.75 | 79× |
| FRI's quotients | 1.40 | 5.62 | 4.0× | 0.11 | 4.17 | 38× |
| The numerators, 16 columns | 2.47 | 9.02 | 3.6× | 0.17 | 5.47 | 32× |
| A neighbouring row, 2^21 | 1.19 | 2.03 | 1.7× | 0.06 | 1.33 | 24× |
| A fold of a line | 1.12 | 0.99 | 0.9× | 0.10 | 2.84 | 28× |
| A fold of a circle | 1.43 | 0.99 | 0.7× | 0.10 | 2.84 | 29× |
| A column times weights | 0.59 | 0.20 | 0.3× | 0.11 | 0.83 | 7.5× |
| `scale` | 0.32 | 0.08 | 0.2× | 0.04 | 0.49 | 11× |
| A layer of the FFT | 0.58 | 0.09 | 0.2× | 0.04 | 0.54 | 12× |
| A lift | 0.35 | 0.05 | 0.1× | 0.03 | 0.41 | 12× |

DeiT-Tiny's 66 constraints, 2^16 rows a launch, on the Mac: 41 milliseconds for one launch
of each on the GPU against 46 on the ten cores. The GPU is the quicker at the long ones, up
to twice, and the slower at the short ones, down to a seventh; the middle one is 0.8×.

- **The Mac's GPU wins where the arithmetic is heavy** and loses where a kernel only moves
  memory, which the M4's processor does four to eight times quicker than the Ryzen's.
- **Part of what it loses is tinygrad's runtime, not the GPU.** Each launch here is a command
  buffer of its own, waited for: 0.2 to 0.5 milliseconds beyond the GPU's own time. Inside the GPU
  a layer of the FFT of 2^20 values is 0.20 milliseconds against 0.09 on the cores, and of
  2^24 it is 1.65 against 2.09. A loader that puts many launches in one buffer does not pay
  that for each.
- **The 3080 is 5 to 22 times the M4's GPU** at the same kernel, and many times its own
  processor at every one of them.

### DeiT-Tiny with no device

The same image, set up on the Mac with `st.setup(backend="tinygrad")`, three rounds, the two
backends in turn. Setting it up with the CPU's kernels took 64 seconds.

| | A proof, seconds | Most memory, GB | The same on the Ryzen |
| --- | --- | --- | --- |
| The SIMD backend, which on ARM is NEON | 10.0, 10.9, 11.2 | 12.9 to 14.2 | 8.3 to 8.4 s, 13.2 to 13.4 GB |
| tinygrad's CPU kernels | 10.7, 10.6, 11.0 | 13.9 to 14.1 | 8.3 to 8.6 s, 13.8 to 13.9 GB |

- **All seven proofs are the Linux machine's SIMD proof byte for byte**, the unmeasured first
  one included.
- **The iMac is a fifth to a third slower than the Ryzen at this proof**, and the SIMD
  backend's rounds each took longer than the one before. Why was not looked into, and the
  machine was not otherwise idle.
- **Memory is where the plan said**: 13 to 14 GB of 24, as the most macOS counted against
  the process; the most resident was 13.0 to 13.2. The Mac had no swap in use before the
  seven proofs and 249 MB after.
- **Where the time goes on the Mac**, one round: the main trace 1.1 and 1.3 seconds, the
  lookup columns 4.4 and 5.6, the library's part 5.3 and 3.7, on the SIMD backend and on the
  CPU's kernels. Hashing the trees is 3.2 and 4.8 of those seconds, and the FFT about 3.

### What it says

- **It can be built.** Every question the plan left for the Mac is answered yes: the prover
  builds, tinygrad's Metal compiles, the GPU computes the same words, the kernels load in
  seconds, and none runs long enough to be stopped.
- **The gain will be modest, and is not known.** Hashing the trees is 3 to 5 of this proof's
  ten seconds on the Mac, and the GPU is 3.5 times the cores at it. The lookup argument's
  fractions, where it is 9 times, are part of the 4 to 6 seconds the lookup columns take.
  The FFT, about 3 seconds, and the constraints it does no better. A guess, not a
  measurement: one to three of the ten seconds. Only step 4 measures it.
- **The copies matter more here than on a card.** The host's part is 14 GB and macOS
  recommends 19 for the GPU's working set, of the same 24. Columns copied to the GPU, as
  step 4 has them, leave about 5 GB, where the 3080 filled 7 and still moved columns out.
  On this Mac [one memory](#one-memory) is what makes room, so it is worth designing the
  seam of step 2 with it in view and not leaving it to a measurement at step 5.

## Step 2, the seam

Built on 2026-12-30, on this machine. No Metal code, and nothing on the Python side.

### What changed

- **Everything outside the loader says `card`.** `kernels.rs` names the loader once,
  `use cuda as card;`, and the 102 places in eight files that said `cuda::` say `card::`.
  Picking another loader for another system is that one line.
- **An address is a type of the loader's**, `card::Address`, where it was the card's number.
  It has one method for reaching further into memory, `further`, and one value for a place
  not yet written, `NONE`. Nine places added to an address by hand, six more than the plan
  counted, in the hashing and FFT drivers: each calls the method now. Only `cuda.rs` sees
  the number, which is what the driver's functions take.
- **What a pack must be is the loader's to say**: the device's name, `CUDA`; its pack's
  directory, `cuda`; what its kernels are, `PTX`; and what it was compiled for, which was
  read and compared in `kernels.rs` and is `Arch::of` and `Device::loads` in `cuda.rs`, with
  the same words for a refusal. The crate gives the three names as `DEVICE`,
  `DEVICE_DIRECTORY` and `DEVICE_LANGUAGE`.
- **One refusal's words changed.** A pack for another device or in another language is
  refused as "the device this prover has beyond the CPU is CUDA, whose kernels are PTX",
  where it said "the devices this prover has beyond the CPU are CUDA cards, whose kernels
  are PTX".
- **The tests' file is `tests/kernels_device.rs`**, which was `kernels_cuda.rs`, and it names
  the device by the crate's constants. Its example of a device no build has a loader for is
  `WEBGPU`, where it was `METAL`. `tools/card_run/run.sh` names the file as it is now.
- **Three tests are new**: an address further on is four bytes a word; two stretches overlap
  when they share a word; and a copy on the card is between stretches apart, which needs a
  card. The last is of a check that was there before and had no test.

What is still a CUDA card's own, and is left so until Metal has its own at step 4: the tests
of what a pack was compiled for and of how a kernel may be launched, and the budget, which
is what the card had free when it was opened. `cuda.rs` is still compiled on every system: on
a Mac it finds no driver, as before.

**For one memory**, which step 1 said to keep in view: an address now hides what it is made
of, so a loader whose memory is the host's can make one of a buffer and an offset, and can
later give the host the place itself to read. Nothing was added for that now.

### What was checked

| What | Result |
| --- | --- |
| `cargo fmt --check`; clippy with warnings refused, both builds; the verifier without the prover | pass |
| Every Rust test with every proof made through the card, with room, optimized and with debug checks | 597 pass each way: the 595 of before and two of the new tests; 598 with the third |
| The same with room for no column, optimized and with debug checks | 597 pass each way |
| The same through the card with kernels of one size | 578 pass |
| Every Rust test on the backend's CPU kernels, optimized and with debug checks | 597 pass each way |
| Every Rust test on the default build, optimized and with debug checks | 472 pass, as before |
| The Python tests of the kernels, the backends and the devices, the slow ones too, with this machine's card | 87 pass |
| DeiT-Tiny, the builds of before and after in turn, three rounds: on the CPU's kernels, through the card with room and with none | All 19 proofs are the SIMD backend's proof of before the step, byte for byte |
| What the card was asked to do for DeiT-Tiny, before and after | The same: 172,722 launches, 8.50 GB sent, 10.32 GB fetched, 4,534 columns kept |
| SmolLM2's segments 000, 004 and 009 through the card | Each the proof on disk, byte for byte |
| The changed prover on the iMac, with no device: clippy, and every Rust test optimized, with the backend's feature, on the CPU's kernels, and on the default build | 598, 598 and 472 pass |

**Not run:** the light Python suite. Nothing on the Python side changed, and it does not
reach a device.

### A proof takes what it took

Seconds for one proof, the build of before the step and the build of after it run in turn.

| | Before | After |
| --- | --- | --- |
| DeiT-Tiny through the card | 6.24, 6.34, 6.28 | 6.21, 6.30, 6.31 |
| DeiT-Tiny through the card with no room | 11.48, 11.65, 11.63 | 11.54, 11.51, 11.48 |
| DeiT-Tiny on the CPU's kernels | 8.11, 8.22, 8.18 | 8.42, 9.20, 8.16 |
| SmolLM2's segment 000 through the card | 14.57, 14.38 | 14.60, 14.57 |
| SmolLM2's segment 009 through the card | 14.72, 14.63 | 12.87, 12.10 |

The CPU's kernels do not run the code this step changed, so its 9.20 is the machine's. The
segment 009 has moved by seconds between runs since it was first timed, and the two seconds
here are not the step's: a type around a number compiles to the number.

### Each check, removed in turn

Thirteen alterations in copies of the prover, each of something this step wrote again, and
each made a test fail. The unaltered copy passed first.

| Made wrong | Caught by |
| --- | --- |
| A pack for another device is taken; one in another language; one that does not say its card; one for a newer card | The test of packs that are refused |
| Any name is the device's; its pack is in another directory | The test of how a device is named |
| The device has another name; its kernels are in another language | Every test of a device's kernels |
| A word further on is a byte further on; an overlap is counted in words; stretches that touch overlap; stretches never overlap | The address's own tests |
| A copy on the card does not look for an overlap | The new test of a copy |

The last was not caught the first time: the check was older than this step and nothing
tested it. It has its test now, and the alteration was run again.

## Step 3, the Metal pack

Built on 2026-12-30, here and on the iMac. The Python side alone: no code of the prover's
changed, and the prover cannot read a Metal pack until step 4.

### What changed

- **`METAL` is a device a pack is written for.**
  `python -m tinystark kernels DIR --device METAL`, and `kernels.write_pack(DIR, ..., "METAL")`,
  write the CPU's pack and beside it `metal/kernels.mtlb`, each kernel as the Metal library
  macOS's compiler makes of what tinygrad writes, one after another, and `metal/kernels.json`.
- **The manifest's head** is a card's with one field more, the version of Metal's language:

  ```json
  "format": "tinystark-kernels/4", "device": "METAL", "language": "MTLB",
  "language_version": "metal4.0", "arch": "Apple9", "tinygrad": "0.14.0",
  "source": {"file": "kernels.mtlb", "blake2s": "..."}
  ```

  The format's name is the same, and a CUDA pack is the bytes it was: checked.
- **`arch` is the GPU's family**, as tinygrad names it, the machine's own when `--arch` is
  not given.
- **tinygrad does not say which language version it chose**, so
  `kernels.metal_language_version` is a copy of tinygrad's own rule, which goes by the version
  of macOS, and a test reads tinygrad's source to see that the rule is still the one copied.
- **A library is kept as the compiler made it.** A card's image is text and is ended with a
  zero byte; a Metal library is bytes, and is checked to begin `MTLB`, end `ENDT` and name
  its function before it is a kernel of the pack.
- **Where there is no Metal, nothing is written**, neither the Metal pack nor the CPU's before
  it, and the command says "a Metal pack is written on a Mac" and exits 2, as it does for
  CUDA where NVRTC is missing. A size no device's pack has is refused first, as before.
- **One place picks a device's renderer and one its `arch`**, where three lines each named
  CUDA's.

**Left for step 4, on purpose:** `st.setup(..., device="METAL")`, `st.prove(...)` and
`Prover(device="METAL")` still refuse the name. The prover has no loader for Metal, and a
setup that wrote a pack and then failed in the prover would be worse than one that says so
at once. A test holds this, so that step 4 changes it knowingly. The prover's manifest
reader does not know `language_version` yet either: it reads no Metal pack until then.

### What was written on the Mac

| Pack | Kernels | `kernels.mtlb` | Written in |
| --- | --- | --- | --- |
| The prover's tests': every operation, 2^4 to 2^24, 83 constraints | 894 | 5.6 MB | 3 minutes |
| DeiT-Tiny's: as a pack is by default, to 2^21, its 66 constraints | 399 | 2.9 MB | 10 minutes, beside other work |
| One size, 2^12, 83 constraints | 145 | 1.4 MB | 1 minute |

- **A Metal pack written twice is the same bytes**, the libraries too: the one-size pack was
  written twice and the four files compared. A test on a Mac holds it.
- **The two larger files are byte for byte the size step 1's script measured** for the same
  kernels, 5,584,980 and 2,931,816 bytes, though that script and this command share only
  tinygrad and the compiler.
- **`--arch Apple7` writes a pack too**, with that family in its head. Whether its libraries
  differ from `Apple9`'s was not looked at, and no older GPU was tried.

### Tests

New, in `tests/test_metal.py`:

| Test | Runs |
| --- | --- |
| Metal is a device a pack is written for: its directory, its language, its file; a card's are as they were | Everywhere |
| The language version goes by macOS as tinygrad's own choice does | Everywhere |
| **tinygrad writes a kernel of each kind for Metal**: all 16 operations, as source, with no compiler: one function by the pack's name, every buffer of 32-bit words bound in order, whole numbers alone, a launch Metal allows | Everywhere, 7 seconds here |
| What the compiler made is looked at before it is a kernel | Everywhere |
| Where there is no Metal no pack is written, by the functions and by the command | Where there is no Metal |
| A Metal pack is beside the CPU's and changes none of it: the head, the kernels a card's pack has, the libraries one after another with nothing between, the same bytes written again | A Mac |
| **A Metal pack's kernels on the GPU are the tinygrad programs**: the FFT's 24 layers and `scale`, each loaded from the pack's own bytes and launched as its manifest says by tinygrad's Metal runtime, against the same program on the CPU | A Mac |

And `tests/test_devices.py` holds that a prover is not yet said to run on Metal.

### What was checked

| What | Result |
| --- | --- |
| The new tests here, where there is no Metal | 5 pass, 2 skip themselves |
| The new tests on the iMac | 6 pass, 1 skips itself |
| The Python tests of the kernels, the backends and the devices with this machine's card, the slow ones too, and the new ones | 92 pass |
| The same four files on the iMac, without the slow ones | 88 pass |
| The kernel programs' own tests with Metal as tinygrad's device, on the iMac | 68 pass |
| A CPU pack and a CUDA pack of one size, written by the code of after the step | The same bytes as before it |
| 25 alterations of what the step wrote, each run here and on the iMac | Each caught on one machine or both |

The alterations, by where they are caught: the device's names, the language version's rule,
what the compiler made, and a prover said to run on Metal, on both machines; no Metal taken
for a GPU, a missing compiler not said, the command not saying why, and a size looked at
after the device, where there is no Metal; the GPU's family, a library ended as text, a head
without its language version, and a manifest written without its file, on the Mac; and a
language version in every device's head, by the test of a CUDA pack, which needs NVRTC.
A 26th found a check that nothing could reach, and the check was removed.

**Not run:** the light Python suite. What the step changed is reached only by writing a
device's pack, and the CPU's and a card's are the same bytes.

**Continuous integration** runs the four tests that run everywhere, and the fifth, since its
runners have no Metal. It has no Mac, so the two tests of a written pack run on the iMac
alone: decision 7 stands.

## Step 4, the Metal loader

Built on 2026-12-30: written and type-checked on this machine, run on the iMac.

### What was built

- **`prover/src/kernels/metal.rs`**, the loader: 1,850 lines, 500 of them its tests. It has
  the surface `cuda.rs` has, and `kernels.rs` builds one of the two: Metal on an
  Apple-silicon Mac, a card anywhere else. Nothing else in the prover knows which.
- **Metal is called by hand**, as approved: the Objective-C runtime, Metal's one function
  that gives the GPU, and the system's function that makes the data a library is loaded
  from, each opened through the system's loader and declared in the file. No dependency
  was added.
- **A prover on a Mac reads a Metal pack.** The manifest's `language_version` is read. A
  pack is refused before a proof begins if it does not say its GPU's family or its
  language version, if this GPU is not of that family, or if this macOS is older than the
  first that loads that version. A card's pack that says a language version is refused,
  and so is the CPU's.
- **A kernel is checked when the pack is opened**: its image is inside the file, begins
  `MTLB`, ends `ENDT` and names the kernel; its launch has no axis of nothing and no more
  than 1,024 threads in a group; it takes from one to 31 buffers. When it is loaded, its
  pipeline's own limit of threads is checked.
- **Python**: `st.setup(..., device="METAL")`, `st.prove` and `Prover(device="METAL")`
  take the name, which step 3 left for now. Off a Mac, setup says a Metal pack is written
  on a Mac and writes nothing.

### How it differs from the card's loader

- **Launches go many to a command buffer**, 64 at the most, handed to the GPU when the
  buffer is full, when something waits, and when the thread gives the GPU up. tinygrad's
  own runtime hands over one launch at a time and paid 0.2 to 0.5 milliseconds for each at
  step 1.
- **The host waits only for what matters.** A buffer's bytes are the host's to read and
  write, so a copy to the GPU or from it is the host's own and must not overtake a kernel.
  The loader keeps a list of the buffers that kernels not yet waited for touch. A copy to
  or from a buffer on the list waits; any other does not.
- **A copy on the GPU is a blit**, in its turn among the launches. A fill is the host's,
  after a wait.
- **Memory is counted by the loader.** Metal gives more than there is, so what the loader
  holds is kept under what Metal recommends for a process, 19 GB on this Mac, and the
  columns under their budget.
- **Objects are kept and released by hand**, with a pool for each time a thread holds the
  GPU.

### Three things that changed outside the loader

- **A sum's record in a device's pack is refused before the loader looks at it**, where it
  was refused after. The loader would say the image does not name the kernel, which is
  true and is not what is wrong.
- **The card's memory margin** is the CUDA loader's own constant now: a device's loader
  says how much its columns may take, and the list no longer assumes a card's free memory.
- **The tests of a device that count** what the device was asked take the device alone
  while they count. They share one device and one count with the tests beside them, and
  on the Mac one of them failed two runs in six for it. The fault was the test's, and was
  there on a card too.

### The budget is an eighth of what Metal recommends

The plan proposed half. Measured on DeiT-Tiny, with the host's part of the proof at 14 GB
of the Mac's 24:

| Columns may take | A proof, seconds | Most memory, GB | |
| --- | --- | --- | --- |
| Half of what Metal recommends, 9.5 GB | 21.5 | 21.6 | one run; the Mac swapped 5.7 GB |
| 6 GB | 13.1, 13.6, 13.2 | 18.5 | |
| 4 GB | 13.9, 13.4, 11.7 | 18.3 | |
| 2 GB | 9.5, 9.2, 9.4 | 16.1 | |
| Nothing | 11.4, 12.4, 11.4 | 15.4 | |
| **An eighth, 2.4 GB: the default** | 9.6, 9.6 and one of 11.4 | 15.5 | in a later run 11.6, 12.1, 12.3 |

More room is slower, because a column kept on the GPU is held twice while the host has its
copy, and the machine runs short. An eighth is from one Mac and one model.
`TINYSTARK_DEVICE_MEMORY` says otherwise.

### What a proof takes

DeiT-Tiny, one image, on the iMac: two runs of three rounds, the ways in turn within a
round. Every proof is the Linux machine's SIMD proof byte for byte.

| | First run, seconds | Second run, the finished code | Most memory, GB |
| --- | --- | --- | --- |
| The SIMD backend | 7.5, 7.5, 7.4 | 9.0, 7.5, 7.6 | 12.9 to 13.9 |
| tinygrad's CPU kernels | 7.4, 7.3, 7.3 | 8.9, 8.1, 7.4 | 13.6 to 14.2 |
| **Through Metal, 2 GB for columns, then the default of 2.4** | **9.5, 9.2, 9.4** | **11.6, 12.1, 12.3** | 15.2 to 16.1 |
| Through Metal with no room | 11.4, 12.4, 11.4 | 13.4, 13.1, 11.9 | 14.5 to 15.4 |

- **Metal is a quarter to a half slower than the Mac's processor**, where the 3080 is a
  quarter quicker than the Ryzen.
- **The copies are most of it.** With 2 GB the prover copied 21 to 22 GB to the GPU's
  buffers and 12 GB from them in one proof: 2.9 to 3.9 seconds and 2.4 to 2.6, with the
  waits for kernels among them. Each is a copy from the Mac's memory to the Mac's memory.
- **The Mac's figures move between runs**, by a quarter for Metal here, and the
  processor's were 10 to 11 seconds at step 1 where they are 7.4 now. Why was not looked
  into. A comparison is good within a run, and within each run Metal is the slower.
- **The GPU did the work a card does**: 172,722 launches, 4,534 columns kept, 2,361 of
  them moved out for want of room.

### What was checked

| What | Result |
| --- | --- |
| `cargo fmt --check`; clippy with warnings refused, both builds, on the Mac; and for the Mac's target, here | pass |
| **On the Mac: every Rust test with every proof made through Metal, with room** | **603 pass** (600 on the first version of the loader) |
| The same with room for no column | 603 pass |
| The same through Metal with kernels of one size | 584 pass |
| The device's tests and the kernels' own with debug checks and room, and the device's with none | pass |
| The device's tests ten times over, after the tests that count were given the device alone | 19 pass each time |
| Every Rust test on the CPU's kernels, and on the default build, on the Mac | 603 and 472 pass |
| The Python tests of Metal and of devices on the Mac, with a model set up and proved on `METAL` and a wrong kernel's proof refused | 10 pass, 5 skip themselves |
| The Python tests of the kernels and of the backends on the Mac | 81 pass |
| DeiT-Tiny through Metal, at every budget tried, 27 proofs | Each the Linux machine's SIMD proof, byte for byte |
| **Here, on the 3080: every Rust test through the card with room, with none, on the CPU's kernels, optimized and with debug checks** | 598 pass each way |
| Here: through the card with kernels of one size; the default build | 579 and 472 pass |
| Here: the Python tests of the kernels, the backends, the devices and Metal, the slow ones too | 93 pass, 3 skip themselves |

The Mac's last full runs were of the finished loader. Two tests of the loader's own were
put in a better order after them, and the loader's, the device's and the columns' tests
were run again through Metal: 32, 19 and 13 pass.

### Each check, removed in turn

Fifty alterations, in copies, each of something this step wrote: 44 on the Mac, 5 on this
machine for what a card's build has of it, and one in Python. Every one made a test fail.
The unaltered copies passed first.

| Made wrong | Caught by |
| --- | --- |
| The device's name, its pack's directory, its language, its file | The device's tests and the loader's own |
| A family's number, a version's first macOS, a pack that says neither, a GPU of another family, an older macOS | The loader's test of what loads a pack |
| An address's arithmetic, an overlap, a copy that does not look for one | The loader's tests of an address and of a copy |
| An image outside the file, of no bytes, not a library at either end, not naming its kernel; a launch of nothing or of too many threads; no buffers or too many | The loader's test of a kernel's record |
| A kernel of more threads than its pipeline starts | Its own test |
| Memory given past the limit, not counted, still counted when freed | The loader's test of memory |
| The host not waiting for kernels, a launch's or a copy's buffers not kept as touched, a fill that does not wait | The loader's test of a copy and the device's tests |
| A pack's language version not read; the CPU's pack saying one; a card's pack saying one; a sum not refused first | The test of packs that are refused, on both machines |
| A prover not said to run on Metal | The Python tests of a device's name |

One did not fail cleanly the first time: the test of a kernel's threads stopped for ever
where it should have failed, because a kernel it had loaded was dropped while it held the
device. The test was put in order and the alteration run again.

### Not tested, and why

- **What a command buffer that fails says.** The loader reads each buffer's error when it
  waits. No kernel here fails on the GPU, and none was made to.
- **A Mac that is not this one.** One M4 on macOS 26.6. An older family of GPU, an older
  macOS and its older version of Metal's language are refused or loaded by rules that
  have tests, and were not run.
- **The words of the refusal when the GPU has no memory left.** That none is given past
  the limit has a test; the message a caller then gets has not.

### What it says

- **The loader is right and is not worth using as it stands.** Every kernel on the GPU is
  held to the proof library by the tests a card's are, and a proof is the same bytes. On
  this Mac it is slower than not using the GPU.
- **Step 5 is the step that could change that**, and step 1 said it would be. A column
  made on the host need not be copied to be read by a kernel, and one made on the GPU need
  not be copied to be read by the host. That takes the 5 seconds of copies out and the
  doubled memory with them.
- **And the FFT need not go to the GPU at all.** Step 1 found the M4's processor quicker
  at it. With one memory the CPU's kernels can transform a column where it lies and the
  GPU hash it there, with no copy between. That is a design the card's loader could not
  have, and it is step 5's to make.

## Decisions for the owner

Approved as recommended on 2026-12-29.

1. **How the work reaches the Mac.** *Recommended: Remote Login on the iMac, and a key of the
   owner's making, so that this session builds and tests there as it does here.* One session
   then sees both machines, which step 2 and step 4 need. The other way is a session of
   Claude Code on the iMac itself, which cannot run the card's tests here. Either way the Mac
   needs Xcode's command line tools, `rustup`, and `uv` or a Python of 3.12 to 3.14, and the
   owner installs them.
2. **Metal called by hand, or through a crate.** *Recommended: by hand*, as the CUDA loader
   calls NVIDIA's driver, and as tinygrad itself calls Metal. That is about thirty
   declarations of unsafe calls in one file and no new dependency. The crate `objc2-metal`
   would give typed calls and brings several crates with it.
3. **A pack of compiled libraries, or of source.** *Recommended: compiled libraries*, as a
   CUDA pack is compiled PTX, so that what the prover loads is what tinygrad itself would
   run. tinygrad compiles through a service Apple does not document. If a macOS release
   breaks that, the other way is a pack of source that the prover hands to Metal's public
   compiler when it loads a kernel.
4. **One loader for each build, picked by the operating system.** *Recommended*, for the
   reasons under [one surface](#one-surface-two-loaders).
5. **Apple silicon alone.** *Recommended.* Intel Macs keep a GPU's memory apart and are not
   what this is for. iPhones and iPads are not in it.
6. **Type-checking the Metal loader here.** *Recommended: yes.* `rustup target add
   aarch64-apple-darwin` lets `cargo check` read `metal.rs` on this machine, since nothing of
   Apple's is linked: its libraries are opened when the prover runs. It downloads part of the
   Rust toolchain and adds no crate.
7. **Continuous integration on a Mac.** *Recommended: not now.* GitHub's standard macOS
   runners cost nothing for a public repository, and tinygrad's note says they have a Metal
   device, so a job could hold a small Metal pack to Stwo's results on every push. It is a new
   job, and CI does not build the backend's feature today. Asked again when step 4 passes.
8. **Step 5 is decided on its measurement**, not now.

## Not known, and what could go wrong

- **No kernel on Metal has been held to Stwo.** Step 1 held each to tinygrad's C on the CPU.
  Step 4 holds each to Stwo, as a card's are.
- **One Mac.** Everything was run on one M4 on one version of macOS. An older GPU family or
  an older macOS, with an older version of Metal's language, was not tried.
- **tinygrad's default device on a Mac is Metal.** The light Python tests were run as
  continuous integration runs them, with the CPU named. With nothing named, a tensor the
  package makes would land on the GPU there: not tried.
- **tinygrad's compiler path is undocumented by Apple.** A macOS update could stop a pack
  being written, at a tinygrad version this project does not move without the owner's word.
  Decision 3 has the way round it.
- **How long a kernel may run.** macOS stops a command buffer that holds the GPU too long,
  and Apple does not publish how long that is. The longest launch at step 1 was 23
  milliseconds. Many launches in one buffer, which the loader wants, run longer.
- **The gain.** None yet: [through the loader of step 4 a proof is slower](#what-a-proof-takes)
  than on the Mac's processor. Whether step 5 turns that into a gain is not known.
- **Memory.** DeiT-Tiny takes 14 GB of the Mac's 24 with no device, and a column kept on the
  GPU takes from the same memory until step 5. Its columns are more than 7 GB, so the two
  [do not fit together](#what-it-says-1).
- **One model.** What a Mac gains is measured on DeiT-Tiny alone, whose tallest table is
  2^19 rows. SmolLM2's are up to 2^23, so a Mac's figure and the NVIDIA card's are not of the
  same proof, and one does not say what the other would be.
- **A slower loop.** `metal.rs` is checked here and run there. Decision 6 keeps mistakes of
  type on this side.

## What this is not

- Not WebGPU, OpenCL or AMD: each is its own loader, after.
- Not the verifier, which loads no kernel.
- Not a claim about security or speed. A kernel on Metal is right when it is Stwo's result
  bit for bit, and that is all the tests say.
