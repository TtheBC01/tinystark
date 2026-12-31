# One memory: step 5 of the Metal loader

The design for step 5 of [the Metal loader's plan](METAL_LOADER.md). That plan left it as
"measure the copies and the doubled memory, design columns that are not copied, and build
them if the measurement says to". The measurement is in, and it says to.

Status on 2026-12-31: **approved by the owner on 2026-12-30, with every decision as recommended.
[Step 5.1 is built](#step-51-a-metal-pack-without-the-fft): a Metal pack has no FFT by
default, and with it a proof through Metal is level with the Mac's processor.
[Step 5.2 is built](#step-52-where-the-copies-come-from): a proof's copies are counted by
what they were for, and on the Mac 29.5 of the 29.6 GB sent are columns the host has, sent
to a kernel that reads them.
[Step 5.3 is built](#step-53-the-allocator-alone): on a Mac the prover's large allocations
are mappings of their own, and with them the SIMD backend takes what it took, within a tenth
of a second, and the tinygrad backend is quicker; the owner kept it.
[Step 5.4 is built](#step-54-lending): a column the host has is lent to the GPU and not
sent, 0.2 GB is sent a proof where 29.6 was, and a proof through Metal takes 7.2 seconds
where it took 8.1, ahead of the Mac's processor.
[Step 5.5 is built](#step-55-results-in-host-memory): what the GPU makes to be kept as a
column is written in host memory, 0.95 GB is fetched a proof where 2.11 was and none of it
is a column, no column is in two places, and a proof through Metal takes 6.9 seconds where
it took 7.4.
[Step 5.6 is measured](#step-56-what-a-mac-gains): the three ways in one run are level,
7.7 seconds each; a proof through Metal takes 6.7 to 7.0 in a row of its own and 11.6 from
an idle machine; and an experiment had it at 6.0 to 6.3 with the constraints and a column
at a point left to the processor.
[That is built](#a-metal-pack-with-less-in-it-built): a Metal pack leaves them to the
CPU's kernels by default, and a proof through Metal takes 6.1 seconds against 7.7 on the
processor, timed in turn; from an idle machine its first proofs take 7.7.** Three
readings were taken for the design on the iMac, with no code of the repository changed;
they are below.

## The short version

- **Where step 4 left it.** The loader is right and is slower than the Mac's processor:
  DeiT-Tiny takes 9.2 to 12.3 seconds through Metal against 7.3 to 8.9. In one proof it
  copies 21 GB into the GPU's buffers and 12 GB back, and a column kept on the GPU is held
  twice while the host has its copy.
- **Two things would change that, and both were tried today.**
  - **Leave the FFT on the processor.** A Metal pack with no FFT kernels, on the loader as
    it is: 7.7 to 8.0 seconds, level with the processor, copies and all.
  - **Do not copy.** Metal runs a kernel on memory the host already has. Wrapping 64 MB for
    the GPU takes 18 microseconds; copying it takes 3.6 milliseconds.
- **The design is those two, in that order.** A Metal pack has no FFT by default. Then a
  column has one memory on a Mac: the host's, lent to the GPU for a kernel to read or to
  write.
- **What it needs that is new.** The host's large allocations must be memory Metal can
  wrap, which the system's allocator does not promise. The recommended way is an allocator
  for the prover's large allocations on a Mac. That is process-wide, so it is a decision of
  the owner's and has a timing gate of its own.
- **What it may gain.** Not known. The first change reaches the processor's time with 3
  seconds of copies still in it. A guess, not a measurement: a proof of 6 to 6.5 seconds
  where the processor takes 7.5.
- **A CUDA card is not changed.** Its memory is its own, and it copies as it does.

## What was measured for this design

On the iMac, on 2026-12-30, with the loader of step 4.

### A Metal pack with no FFT

The pack for DeiT-Tiny with the records of the FFT's layers and of `scale` taken out of its
manifest: 171 kernels where it had 399. The prover does on the CPU's kernels what a pack
has no kernel for, so nothing else was changed. Two rounds, the three in turn.

| | A proof, seconds | Launches | Sent, GB | Fetched, GB |
| --- | --- | --- | --- | --- |
| tinygrad's CPU kernels | 8.5, 7.4 | | | |
| Through Metal, the pack as it is | 12.1, 13.3 | 172,722 | 20.8 | 11.7 |
| **Through Metal, no FFT in the pack** | **8.0, 7.7** | 16,837 | 29.6 | 2.1 |

- **Every proof is the same bytes.**
- **A tenth of the launches.** The FFT is nine in ten of them, and step 1 found the M4's
  processor quicker at each: a layer is the memory's speed, and the Mac's memory is fast.
- **More is sent and far less fetched.** The columns are made on the host now, and are
  sent to be hashed. The copies were 1.5 seconds of sending and 1.7 of fetching, the waits
  for kernels among the second.
- **No column was moved out**: 0.9 GB was the most the GPU held.

### A kernel on the host's own memory

A script through tinygrad's Metal bindings, outside the repository. It maps memory as the
host would for a column, has Metal wrap it with `newBufferWithBytesNoCopy:`, and launches a
kernel that reads one mapping and writes the other.

| Values | Wrapping one, ms | A copy in, ms | A copy out, ms |
| --- | --- | --- | --- |
| 2^16 | 0.02 | 0.10 | 0.01 |
| 2^20 | 0.01 | 0.29 | 0.14 |
| 2^24 | 0.02 | 3.60 | 2.20 |

- **The host sees what the kernel wrote, and the kernel sees what the host wrote**, with no
  call to Metal between.
- **Wrapping costs the same whatever the size.**
- **Metal also wrapped memory it should not have**: a pointer that was not page-aligned, and
  memory from `malloc`. Apple's documentation rules both out, and nothing was launched on
  them. The design goes by the documentation: a whole number of pages, page-aligned, in a
  mapping of its own.

### What the code is like

- **A column has three doors to the host**, in one file (`backend/column.rs`): read, write,
  take. The backend reads a column through them 37 times, writes 8 and takes 8. A column
  the device made is fetched at the first read, once.
- **A host column is the proof library's own type**, a vector the global allocator gave.
  That is what stands between this design and a simple one: Metal cannot wrap what the
  system's allocator gave, and a vector cannot be made of what it did not give.
- **Six places keep a result on the device** as a column, and the drivers take a device's
  memory for a launch in 24.

## The design

### 1. The FFT stays on the processor

- **A Metal pack has no kernel for the FFT's layers or for `scale`, by default.** Python
  writes a device's pack from a list of what that device has kernels for; Metal's list
  leaves these out. Asked for with `--min-log-rows`, for tests and for measuring, a pack has
  everything, as now.
- **The prover is not changed.** It does on the CPU's kernels what a device's pack lacks,
  and a test already holds that for each operation taken out.
- **The lifts stay.** They are how the hashing reads a column on the device, and go with it.
- **This is a statement about one GPU.** It is what was measured on an M4. A pack for a
  CUDA card has the FFT, where the card is 12 times its processor at a layer.

### 2. A column the host has is lent, not sent

- **The loader gains one thing: lending.** `Session::lend` takes memory of the host's and
  gives the GPU's name for it, a buffer that is that memory. On Metal it wraps. A card's
  loader says it has none to lend, and the caller sends, as now.
- **What can be lent**: memory that is a whole number of pages, page-aligned, in a mapping
  of its own. Anything else is sent, and the count of each is shown, so that a proof whose
  columns are being copied after all says so.
- **A wrapper does not outlive what it wraps.** It is the column's, made when a kernel first
  reads the column on the GPU and released before the column's memory is, after the
  kernels that touch it have run. This is the part that can corrupt memory if it is wrong,
  and it gets the tests below.
- **The host waits before it writes.** The door that hands a column out to be written waits
  for the kernels that touch it. It no longer lets a device's copy go: there is none.

### 3. What the GPU makes is written where the host reads it

- **A result that is kept as a column is written into host memory**, lent for writing, in
  the six places that keep one. The first read by the host is then no fetch.
- **Nothing is held twice.** A column on the GPU and the same column on the host are the
  same bytes.
- **The budget is for what is left**: the buffers of a launch, and the constants. A column
  no longer counts against it, and none is moved out for want of room.
- **With the FFT on the processor there is no column in the device's own order**, which is
  the one case where the host's bytes and the device's differed.

### The memory Metal can wrap

Three ways to have host columns in memory Metal can wrap. The owner chooses.

| | What it is | For | Against |
| --- | --- | --- | --- |
| **A. An allocator for the prover on a Mac** (recommended) | The prover's allocations of 256 kB and more, a column of 2^16 values, are each a mapping of their own. Smaller ones are the system's, as now | Sound Rust. Every large column can be lent, whoever made it. No change to what a column is | Process-wide, in every program that links the prover on a Mac. May slow the processor's own paths: the system's allocator keeps what was freed and a mapping is new each time. Measured before anything is built on it |
| B. Metal's buffers are the columns' home | A column the device made is read by the host where it lies; a column the host made is copied in once and lives there | No allocator | A host column must be the library's vector type, and a vector over Metal's memory breaks the rule of how one is made. The code has one such borrowed vector already; this is a second, of memory that is not the allocator's. One copy for each host-made column stays |
| C. The doors give slices, not the library's type | The backend's 53 uses of a column in host memory are rewritten to read words | Sound, and no allocator | The most code changed, in the file step 9 was most careful with |

With A, parts 2 and 3 above are small. With B or C they are a larger change to what a
column is.

### What is not in it

- **No kernel changes.** tinygrad writes what it wrote.
- **No change to a proof.** Byte for byte, as every step.
- **No Intel Mac, no other device.**
- **Not the running sum** or anything else that is the CPU's kernels' today.

## Steps

Each ends with its tests passing through Metal, DeiT-Tiny's proof the same bytes, a timing
within one run, and a report. None starts without the owner's word. They replace steps 5
and 6 of the Metal loader's plan.

| # | Step | Where | Done when |
| --- | --- | --- | --- |
| 5.1 | **A Metal pack without the FFT.** **[Built](#step-51-a-metal-pack-without-the-fft).** Python: a list of what each device has kernels for, Metal's without the FFT and `scale`. Tests of what a pack has for each device | Here and the Mac | A pack written on the Mac by the command gives the timing above |
| 5.2 | **Where the copies come from.** **[Built](#step-52-where-the-copies-come-from).** Counts of what is sent and fetched for each operation, printed with a proof's timings. Nothing else changes | Here and the Mac | A table for DeiT-Tiny on the pack of 5.1: which copies are the 30 GB |
| 5.3 | **The allocator, alone.** **[Built](#step-53-the-allocator-alone).** Built for a Mac's prover, with its tests, and timed on the SIMD backend and the CPU's kernels with it and without | The Mac | The owner decides on the timing whether it stays |
| 5.4 | **Lending.** **[Built](#step-54-lending).** The loader's `lend`, and a column the host has read on the GPU through it | The Mac | Sent bytes fall to what cannot be lent. Each new check removed in turn |
| 5.5 | **Results in host memory.** **[Built](#step-55-results-in-host-memory).** The six places that keep a result, the doors, the budget | The Mac | Fetched bytes fall to the hashes. A proof's memory is the SIMD backend's, near enough |
| 5.6 | **What a Mac gains.** **[Measured](#step-56-what-a-mac-gains).** DeiT-Tiny three ways, several rounds; `tools/card_run` takes a device's name and a model | The Mac | The figures, and what is still on the host |

- **5.1 is small and its result is known.** It is worth having whatever is decided after.
- **5.3 is the gate.** If the allocator slows the processor's paths by more than the Mac's
  own noise, the choice between A, B and C is asked again with that number.
- **5.4 and 5.5 change code a CUDA proof runs**, in the drivers. The card's matrix is run
  here for each.

### Tests

- **Every test of a device through Metal**, as at step 4: with every proof made through
  it, and the device's and the columns' own.
- **Lending**: memory that is not whole pages, not aligned, or too small is not lent and is
  sent; what was lent and what was sent are counted and the counts tested.
- **A wrapper's life**: a column dropped while a kernel reads it waits for the kernel; many
  columns made, lent and dropped leave Metal holding what it held before.
- **The doors**: the host's write after the GPU's read, and the GPU's read after the host's
  write, each see the other's values.
- **The allocator**: what it gives is aligned and zeroed as asked, grows and shrinks with
  its values kept, and is given back.
- **A card is unchanged**: its matrix here, before and after 5.4 and 5.5.

## Step 5.1, a Metal pack without the FFT

Built on 2026-12-30. Python alone: no code of the prover's changed.

- **`kernels.DEVICE_LEFT_TO_THE_CPU`** says what a device's pack leaves to the CPU's kernels
  where it is not asked for everything: for Metal the FFT's layers, both ways, and `scale`;
  for a card nothing. `kernels.device_leaves_to_the_cpu(device, min_log_rows)` is what the
  pack's writer asks.
- **Asked for everything**, with `--min-log-rows`, a pack has everything, as before: the
  tests of a device hold every kernel on the GPU to the proof library, the FFT's among them.
- **`st.setup(..., device="METAL")`** writes that pack, so a model set up on a Mac is set up
  this way.
- **A card's pack is the bytes it was**: DeiT-Tiny's, 546 kernels, and the one-size test
  pack, written again and compared.

DeiT-Tiny's pack, written on the Mac by the command: 171 kernels where it had 399, 1.8 MB
where it had 2.9, and the kernels the design's hand-made pack had. Three rounds, the four
in turn, every proof the Linux machine's SIMD proof byte for byte:

| | A proof, seconds |
| --- | --- |
| The SIMD backend | 8.5, 7.6, 7.6 |
| tinygrad's CPU kernels | 7.4, 7.6, 9.7 |
| **Through Metal, the pack as it is now** | **10.3, 8.2, 7.7** |
| Through Metal, the pack with the FFT | 12.5, 11.2, 11.6 |

- **Three to four seconds off, and level with the processor** as far as this Mac's timings
  can say: each of the three moved by 2 seconds between rounds. It is not ahead.
- **The copies are still there**: 29.6 GB sent and 2.1 GB fetched a proof, 16,837 launches.
  Steps 5.4 and 5.5 are for them.

**Tests**, in `tests/test_metal.py`: what each device's pack leaves out, by default and
asked for everything, and a default Metal pack's kernels counted, which runs everywhere
with no compiler; and on a Mac, that a model set up for `METAL` has the thirteen operations
and not the FFT, and proves to the SIMD backend's bytes.

**Checked**: the new tests here, and the tests of Metal and of devices on the Mac with the
slow one; nine alterations, each caught, eight here and one on the Mac, where alone a pack
is written with everything.

## Step 5.2, where the copies come from

Built on 2026-12-30. The prover counts; nothing else of it changed.

- **A thread takes the device for a purpose**, and what it copies to the device and from it
  is counted for that purpose: `kernels/traffic.rs`, fourteen purposes, two additions a
  copy. Both loaders count. `KernelPack::device_traffic_by_purpose` gives the counts, and
  the timing harness prints them.
- **The purpose is the session's**, said where the device is taken, so a driver's threads
  need no telling and nothing is guessed. A column moved out for want of room is counted as
  that, whatever the thread that needed the room was doing.
- **No copy is counted for nothing**: a test holds that the purposes' counts are all the
  copies there were, and that the count with no purpose said is none.

### DeiT-Tiny, one proof, GB

| What for | The iMac, sent | fetched | The iMac with the FFT, sent | fetched | The 3080, sent | fetched |
| --- | --- | --- | --- | --- | --- | --- |
| A column times a point's weights | **10.95** | 0.17 | 8.15 | 0.17 | 3.24 | 0.17 |
| Hashing a tree | **9.63** | 0.78 | 3.09 | 0.78 | 0.18 | 0.78 |
| A table's constraints | **4.58** | | 3.41 | | 1.56 | |
| FRI's quotients | **3.13** | | 2.33 | | 0.80 | |
| The lookup columns | 1.20 | | 1.20 | | 1.20 | |
| The FFT | | | 2.50 | | 1.44 | |
| A kernel with its values sent | 0.08 | | 0.08 | | 0.08 | |
| FRI's folds | 0.04 | | 0.01 | | 0.01 | |
| A host's column sent to stay | 0.03 | | 0.03 | | 0.03 | |
| A column the host read | | 1.16 | | 2.62 | | 6.29 |
| A column moved out for room | | | | 8.17 | | 3.08 |
| **All** | **29.64** | **2.11** | 20.80 | 11.73 | 8.54 | 10.32 |

The iMac is with the pack of step 5.1 and, beside it, with the pack that has the FFT; the
3080 is with its own pack, which has the FFT. The same proof, the same bytes.

### What it says

- **Everything the iMac sends is a column the host has, sent to a kernel that reads it and
  writes somewhere else.** Sums against weights, hashing, constraints and quotients are
  28.3 of the 29.6 GB, and none of those kernels changes what it was sent. That is the case
  lending is for: step 5.4 takes all of it.
- **A column is sent more than once.** A proof's columns are 2.3 GB as the tables have
  them. Each is sent to be hashed, sent again to be summed against a point's weights, and
  again for the quotients and the constraints: about four times in all, extended.
- **Little is fetched** with the FFT on the processor: 2.1 GB, of which the hashes are 0.8
  and stay as they are. The lookup columns the GPU makes and the host reads are 1.2 GB:
  that is step 5.5's, and it is the smaller half by far.
- **The 3080's copies are another shape**: it sends little, because its columns are made
  there, and fetches what the host then reads, 9.4 GB. A card's memory is not the host's,
  and nothing here changes it.
- **The largest row was not the one expected.** The design supposed hashing would be most
  of it. The sum of a column against a point's weights is more, and it is one launch for
  each column of each tree: the first thing 5.4 should lend.

**Tests**: the counts' own (`kernels/traffic.rs`); in the device's tests, that hashing's
copies, a fold's, rows read, the FFT's, the lookup columns', a table's constraints' and what
follows a commitment are each counted for what they are, with room on the device and with
none; in the columns' tests, a point's weights and the sum against them.

**Checked**: every Rust test with every proof made through the card here, with room and with
none, 599 pass each way, and with kernels of one size, 580; through Metal on the iMac, 604;
on the CPU's kernels and the default build on both. The device's and the columns' tests
with room and with none on both, again after the last test was added. DeiT-Tiny through
the 3080 with the builds of before and after in turn: 6.22, 6.26 and 6.29 seconds before,
6.29, 6.33 and 6.25 after, every proof the same bytes. Twenty-five alterations here and
seven on the iMac, of the counting, of each loader's part in it and of each driver's
purpose, each caught.

## Step 5.3, the allocator, alone

Built on 2026-12-30. The gate of the design: nothing lends or wraps yet.

- **`kernels/pages.rs` is an allocator.** An allocation of 256 kB and more, aligned to a
  page or less, is a mapping of its own: whole pages, at a page, zeroed by the system.
  Anything else is the system allocator's, as before. Which of the two a block is depends
  on its size and alignment alone, so giving back and growing keep no table. In a test the
  allocator for what is small can be another, one that fences each block.
- **It is the process's allocator on a Mac with an Apple chip, in a prover built with the
  tinygrad backend**, and nowhere else. A default build on a Mac does not have it, a
  verifier does not, and no build on Linux does: there the file is built and tested and is
  not installed.
- **A mapping is never used twice.** What is given back is unmapped. A block made shorter
  keeps its place and gives back the pages past it; a block that grows past its pages is
  copied to a new mapping.
- **It counts**: mappings made and their bytes, blocks that grew into a new mapping and the
  bytes copied for them, what is held and the most held. `kernels::host_mapped()` gives the
  counts and the timing harness prints them.
- **No dependency**: `mmap`, `munmap` and `getpagesize` are declared by hand, as the
  loader's four functions are.

### The gate: DeiT-Tiny on the iMac, with it and without

Five rounds, the prover of step 5.2 and the prover with the allocator in turn on each way of
proving, which went first changing each round. Every proof is the Linux machine's SIMD
proof byte for byte. Seconds for a proof:

| | Without | With the allocator | The middle one of five |
| --- | --- | --- | --- |
| The SIMD backend | 8.42, 7.56, 7.63, 7.72, 7.60 | 8.58, 7.72, 7.71, 7.75, 7.81 | 7.63, then 7.75 |
| tinygrad's CPU kernels | 8.79, 8.35, 8.99, 8.79, 8.01 | 7.52, 7.77, 7.79, 7.99, 7.91 | 8.79, then 7.79 |
| Through Metal, the pack of 5.1 | 9.93, 10.41, 9.77, 9.52, 10.31 | 8.01, 7.97, 7.96, 8.05, 7.95 | 9.93, then 7.97 |

Two more rounds at the end, on the code as it is kept, the same way: the SIMD backend 8.60
and 7.78 without, 7.58 and 7.75 with; the CPU's kernels 8.78 and 8.31, then 7.69 and 7.93;
through Metal 9.98 and 10.20, then 7.84 and 7.94.

And what the process took in the five rounds, the least and the most:

| | Without | With the allocator |
| --- | --- | --- |
| The SIMD backend: memory at its most, GB | 13.0 to 13.5 | 12.5 |
| page faults, millions | 0.92 to 1.30 | 1.48 to 1.52 |
| seconds in the system | 2.2 to 4.1 | 3.1 to 3.6 |
| tinygrad's CPU kernels: memory at its most, GB | 13.9 to 14.3 | 13.0 |
| Through Metal: memory at its most, GB | 14.2 to 14.8 | 13.4 to 13.5 |
| seconds copying to the GPU's buffers | 2.8 to 3.8 | 1.4 to 1.6 |

A proof on the SIMD backend makes 13,737 mappings, 24.2 GB of them, and holds 12.8 GB at
its most; 1,849 blocks grew into a new mapping, 1.1 GB copied. On the tinygrad backend it
is 14,975 mappings and 25.1 GB.

### What it says

- **The SIMD backend takes what it took, to a tenth of a second.** In the five rounds it
  was slower with the allocator each time, by 1 to 2 in a hundred; in the two rounds at the
  end it was quicker. That is within what its own rounds differ by. If there is a cost it is
  the page faults: a mapping is new each time and the system zeroes its pages, half a
  million more of them a proof.
- **The tinygrad backend is quicker with it**: about a second on the CPU's kernels, and two
  seconds through Metal, where each round with the allocator beat each round without.
- **Through Metal the gain is in the copies**: the 29.6 GB sent takes half the time. Why is
  not measured. What changed is where a column lies: at a page, in pages of its own.
- **Less memory**, 0.6 to 1.3 GB at the most. A guess at why: the system's allocator keeps
  some of what was freed, and a mapping given back is gone.
- **What step 5.4 can gain is smaller for it.** Lending takes away the copies to the GPU,
  and they are 1.5 seconds of a proof now where they were 3.
- **Not measured**: any model but DeiT-Tiny, any Mac but this one, and a proof under
  memory pressure.

**Tests**, in `kernels/pages.rs`, of allocators of their own so that the tests of one
process do not disturb each other: what is a mapping and what is the system's, by size and
by alignment; a mapping is at a page, zeroed, writable to its last byte and counted in whole
pages; what is given back is unmapped, asked of the system; a block grows and shrinks with
its values kept, out of the system's memory into a mapping, within its pages, to more pages,
to fewer and back to the system's; a block that grows is read no further than it was, and
one that leaves a mapping for a small block is written no further than it is, each held by
a page that may not be touched; a mapping the system refuses is no block, and a block that
cannot grow is still there; eight threads at once. On a Mac, that a column of the proof library's, of 2^16 values, is at a
page and was counted. Off a Mac, that the process's allocations are not counted.

**Checked**: on the iMac, with the allocator the process's own, every Rust test with every
proof made through Metal, on the CPU's kernels and on the SIMD backend, 615 pass each way;
the device's and the columns' tests with room and with none; a debug build's own tests and
the device's, 553; the default build, which has no allocator, 472; and the Python tests of
Metal and of devices with the slow one, 11 pass. Here, where it is not installed: 610 on
the CPU's kernels, 472 in the default build, and the device's and the columns' tests through
the 3080. Lint is clean for both systems. Forty-six alterations of the allocator, each
on the iMac and here. On the iMac every one is caught. Here two cannot show: a page taken to
be 4 kB, which this machine's is, and the allocator not installed. On the iMac eleven of
them end the tests' process on a fault in memory and fail no assertion. Two were missed at
first and have a test now: the most memory held lowered by a later mapping, and a copy
written past a small block, which Linux caught by luck and the Mac did not.

## Step 5.4, lending

Built on 2026-12-31, on the allocator of step 5.3, which the owner kept.

- **The loader lends.** `Session::lend` takes words of the host's memory and gives a buffer
  of Metal's that is that memory: `newBufferWithBytesNoCopy`, of the pages the words lie in.
  It lends what is 256 kB and more and begins at a page, which is what the allocator maps on
  its own; anything else is not lent, and is sent as it was. A card's loader lends nothing.
- **A column lends itself.** The first time a driver asks a column in host memory where it
  is, the column is lent, and the driver is told it is on the device: the drivers read it
  as they read any column there, and none of them was changed for it. It is lent once, and
  stays lent while it is read.
- **The host has it back before it writes or frees.** Of a column's three doors to the
  host, reading needs nothing. Writing gives back what was lent first, and so does taking
  the column for good. A column dropped gives back and then frees. Giving back waits for
  the kernels that read the buffer, and for no others.
- **For the length of a call.** The lookup columns' driver takes values that are no
  column of the backend's: it lends them for the call, and they are given back, the kernels
  waited for, before it returns.
- **A lent buffer is read, never written through the GPU**: a kernel that writes one, a
  copy to one, a fill and a send are refused before Metal is asked. It takes none of the
  GPU's memory, is in no budget, and is never kept for another launch or moved out.
- **Two refusals that stop a fault before it is one.** Memory that was freed before it was
  given back is refused when it is given back: the system is asked whether the page is
  still mapped. And a thread that holds the GPU and takes it again is refused, where it
  would have waited for itself for ever: a lent column is given back by taking the GPU, so
  it must not be dropped by a thread that holds it, and none is.
- **Counted**: how many times memory was lent, its bytes, and how many buffers are lent
  now: `KernelPack::device_lent`.

### DeiT-Tiny on the iMac, one proof: what is copied

The pack of step 5.1, the prover of step 5.3 and this one. GB.

| What for | Sent before | Sent now | Fetched, either |
| --- | --- | --- | --- |
| A column times a point's weights | 10.95 | 0 | 0.17 |
| Hashing a tree | 9.63 | 0.05 | 0.78 |
| A table's constraints | 4.58 | 0 | |
| FRI's quotients | 3.13 | 0.02 | |
| The lookup columns | 1.20 | 0 | |
| A kernel with its values sent | 0.08 | 0.08 | |
| A host's column sent to stay | 0.03 | 0.03 | |
| FRI's folds | 0.04 | 0.01 | |
| A column the host read | | | 1.16 |
| **All** | **29.64** | **0.19** | **2.11** |

2,890 times a column was lent, 10.6 GB of the host's memory, read where it lies. What is
still sent is what is not a column the host has at a page: a kernel launched with its
values, a domain's points sent to stay, the hashes of a layer, constants.

### And how long a proof takes

Five rounds, the prover of step 5.3 and this one in turn on each way, which went first
changing each round; every proof is the Linux machine's SIMD proof byte for byte. Seconds:

| | Before | With lending | The middle one of five |
| --- | --- | --- | --- |
| The SIMD backend | 9.02, 7.87, 7.77, 8.32, 7.91 | 7.66, 7.72, 8.18, 8.20, 8.18 | 7.91, then 8.18 |
| tinygrad's CPU kernels | 7.64, 7.97, 8.13, 7.88, 8.00 | 7.60, 8.00, 7.95, 7.95, 7.95 | 7.97, then 7.95 |
| **Through Metal** | 8.03, 7.96, 8.21, 8.07, 8.06 | **7.14, 7.22, 7.23, 8.45, 7.28** | **8.06, then 7.23** |

The seconds in copies to the GPU's buffers, the kernels waited for among them, were 1.45
to 1.59 and are 0.52 to 0.58. Memory at its most is 13.3 GB where it was 13.5.

Through the 3080 here, where nothing is lent, nine rounds the same way: 6.21 to 6.35
seconds before and 6.23 to 6.48 after, the middle ones 6.28 and 6.25. With no room on the
card 11.45, 11.45 and 11.56 before and 11.43, 11.44 and 11.69 after.

On the CPU's kernels here a proof's own steps take what they took: 8.28 seconds before and
8.33 after, the mean of sixteen rounds. But a proof there sometimes ends 0.2 to 0.6
seconds late, in freeing its columns once it is made: 7 runs of 35 before, and 16 of 35
after. The SIMD backend never does, in 16 runs. It is there before this step and is not
explained, and neither is its being more often after: nothing of this step is in what a
column on the CPU's kernels does when it is freed. It is a tenth of a second a proof on
the average, on a path that is not the default anywhere.

### What it says

- **Nothing of a column is sent now.** 29.6 GB a proof was; 0.2 GB is, and none of it is a
  column the host has in memory the GPU can read.
- **A proof through Metal is 0.8 seconds quicker, one in ten**, in four rounds of five; the
  fifth was a slow round for every way. It is the copies' second, and a little more.
- **Metal is ahead of the Mac's processor for the first time**: 7.2 seconds against 7.9 to
  8.2 on either backend there. By how much is within what this Mac's rounds differ by on a
  bad day and outside it on a good one.
- **The SIMD backend and the CPU's kernels are not changed**, nor is a card: none of them
  lends. The SIMD backend's rounds differ by more here than the step could have moved them.
- **One thing seen and not explained**: the late end of some proofs on the Linux machine's
  CPU kernels, above. It was there, and was seen because this step was timed for longer.
- **What is left is what is fetched**: 2.1 GB, of which the lookup columns the host reads
  are 1.2 and the hashes 0.8. Step 5.5 is for the first.

**Tests**. In the loader (`kernels/metal.rs`): memory of whole pages at a page is lent, is
the vector's own memory, of whole pages, takes none of the GPU's and is counted, and the
GPU reads it where it lies with nothing sent; what is small or at no page is not lent, nor
what Metal makes no buffer of; what was lent is given back once what reads it has run, and
without waiting for what does not; nothing is written to it through the GPU, by a kernel,
a copy, a fill or a send; memory freed before it is given back is refused; what is given
back is no longer Metal's, asked of the Objective-C runtime; a thread that holds the GPU
does not take it again. In the columns' tests (`tests/backend_device.rs`): a column in host
memory is lent where the device's memory is the host's and sent to a card, once, and read
by the host meanwhile; the host's write gives it back and the device then reads what was
written; taken for good, dropped, and dropped by the operation that launched kernels on
it, it is given back, and what the kernels made is the SIMD backend's; a column under the
least is not lent; thirty-six columns lent and dropped leave the device with what it had.
With no device a column is lent to nothing. In the device's tests, the lookup columns'
driver lends its nine columns for the call and has given them back by its end, and sends
them to a card.

**Checked**: on the iMac, every Rust test with every proof made through Metal, on the
CPU's kernels and on the SIMD backend, 624 pass each way; the device's and the columns'
tests with room and with none, 33; a debug build's own tests and the device's, 562; the
default build, 472; the Python tests of Metal and of devices with the slow one. Here,
through the 3080, with room and with none, 612 each, with kernels of one size 593, on the
CPU's kernels 612, the default build 472, and the device's tests in a debug build. Lint is
clean for both systems. Forty-seven alterations of the lending, on the iMac, where alone a
column is lent: each is caught. Forty-four fail a test by name. Two end the tests' process
at the refusal of memory freed before it is given back: a column's memory freed first, and
a column given back later. One, a thread let take the GPU while it holds it, never ends,
which is what the refusal is for.

## Step 5.5, results in host memory

Built on 2026-12-31, on the lending of step 5.4.

- **The loader lends memory to be written.** `Session::lend_to_write` takes memory of the
  host's, with what owns it, and gives a buffer of Metal's that is that memory, as `lend`
  does for memory that is read. The buffer keeps the owner. A card's loader has none to
  give.
- **A result that is kept as a column is made there.** Seven drivers leave columns on the
  device: a point's weights, the numerators' sums, a lifted sum, FRI's quotient, a fold, a
  table's constraints and its lookup columns. The FFT's evaluations are the eighth. Each
  now takes the buffer for such a column from one place, `resident::column_buffer`. On a
  Mac, for a column of 256 kB and more, that is a new column of the host's, lent to be
  written. Anywhere else it is the device's own memory, as it was.
- **Kept, it is written no more.** When the kernels that make a column have been launched
  the buffer is sealed, and from then on it is as a lent buffer is: a kernel, a copy, a
  fill or a send that would write it is refused.
- **The host reads it where it lies.** The first door fetches nothing. The first time, it
  waits for the kernels that write the column. One value is read in host memory too: no
  kernel is launched to pick it out.
- **Written or taken, it is taken from the device.** The buffer is given back first, which
  waits for the kernels that read it, and the column's memory is then the host's alone:
  the same memory, with nothing copied. A column that the device reads after that is lent,
  as any column of the host's is.
- **Dropped unread, it is freed after its buffer.** The buffer goes, with the memory, to
  whoever takes the GPU next, who gives the buffer back and then frees the memory. A buffer
  that is dropped and never given back leaves its memory unfreed: a leak, and not memory a
  kernel writes after it was freed.
- **Nothing is held twice, and no room is made.** A column written in host memory takes
  none of the GPU's, is on no list and is never moved out. Room in the budget is now made
  where a column's buffer is taken, for it and for the columns its driver took before it,
  and only for a column that takes the device's memory. On a Mac those are columns under
  256 kB, and the FFT's coefficients where a pack has the FFT.
- **A domain's points are lent.** They were sent once to stay on the device. Where they can
  be lent they are the host's alone, and a card is sent them as before.
- **Counted**: how many times memory was lent to be written, and its bytes:
  `KernelPack::device_written`.

**Left as it was.** The FFT's coefficients stay in the device's own memory: a kernel reads
them in an order that is not the host's, which is the one case the design named, and a
Mac's pack has no FFT by default. A tree's hashes and the parts of a sum are fetched, as
they were: they are no columns.

### DeiT-Tiny on the iMac, one proof: what is copied

The pack of step 5.1, the prover of step 5.4 and this one. GB.

| | Before | Now |
| --- | --- | --- |
| Sent to the GPU | 0.19 | 0.15 |
| Fetched from it | 2.11 | 0.95 |
| of that, a column the host read | 1.16 | 0 |
| of that, a tree's hashes | 0.78 | 0.78 |
| of that, the parts of a sum | 0.17 | 0.17 |
| A host's column sent to stay | 0.03 | 0 |
| Columns in the GPU's own memory, at the most | 0.92 | 0 |
| Kernels launched | 17,156 | 14,372 |

1,124 columns the GPU made were written in host memory, 1.82 GB. None was fetched whole,
where 844 were, and no value was read by a kernel launched for it, where 3,712 were: those
are the 2,784 launches fewer. The prover maps 280 more columns than it did, 0.66 GB in a
proof's 25: a column the host never read had no memory of the host's, and now each has.

### And how long a proof takes

Eight rounds through Metal, the prover of step 5.4 and this one in turn, which went first
changing each round; every proof is the Linux machine's SIMD proof byte for byte. Seconds:

| | Before | Now | The middle of eight |
| --- | --- | --- | --- |
| **Through Metal** | 12.31, 7.46, 7.41, 7.57, 7.46, 7.33, 7.34, 7.40 | **11.52, 8.38, 6.88, 6.88, 6.61, 6.99, 6.95, 6.71** | **7.44, then 6.92** |

The first two rounds came straight after the alterations' runs, with the machine still
busy, and the first proof after a build is slow on this Mac. In each of the six rounds
after them this prover is the quicker, by 0.3 to 0.9 seconds.

Five rounds were taken before those, of all three ways, on a noisier Mac: Metal took 6.9
to 9.5 seconds with either prover there, and this one was the quicker in three of the
five. Seconds:

| | Before | Now | The middle of five |
| --- | --- | --- | --- |
| The SIMD backend | 7.64, 8.09, 7.73, 7.90, 7.69 | 7.55, 7.82, 7.92, 7.79, 7.75 | 7.73, then 7.79 |
| tinygrad's CPU kernels | 7.56, 7.97, 8.03, 8.01, 7.94 | 7.69, 8.16, 7.96, 7.93, 7.86 | 7.97, then 7.93 |
| Through Metal | 11.86, 7.40, 8.70, 8.56, 8.72 | 6.94, 7.09, 9.42, 9.48, 8.33 | 8.70, then 8.33 |

The seconds in copies from the GPU's buffers, the kernels waited for among them, were 1.78
to 1.91 and are 1.23 to 1.28. Memory at its most is 13.4 GB where it was 13.3.

Through the 3080 here, where nothing is written in host memory, seven rounds the same way:
6.20 to 6.30 seconds before and 6.21 to 6.35 after, the middle ones 6.29 and 6.27. With no
room on the card 11.44, 11.49 and 11.44 before and 11.41, 11.52 and 11.48 after. On the
CPU's kernels here 8.46, 8.57 and 8.69 before and 8.22, 8.55 and 8.43 after.

### What it says

- **No column is fetched now, and none is held twice.** What the GPU makes for the host to
  read is where the host reads it. The 1.16 GB of lookup columns that came back each proof
  no longer does.
- **What is still fetched is not a column**: a tree's hashes, 0.78 GB, and the parts of a
  sum, 0.17. Either could be written in host memory the same way. Neither was in this
  step.
- **A proof through Metal is about half a second quicker**: 6.9 seconds where it took 7.4,
  in each of six quiet rounds, and in three of five noisy ones before them. It is what the
  copies took: 1.16 GB that is no longer copied, and 2,784 kernels that are no longer
  launched to read values. The SIMD backend took 7.7 to 7.8 seconds in the rounds before,
  which would put Metal 0.8 seconds ahead of it, but the two were not timed in one run:
  step 5.6 is for that. One Mac and one model, and a Mac whose rounds differ by more than
  half a second on a bad day.
- **Memory at its most is what it was**: 13.4 GB through Metal, against 13.0 on the CPU's
  kernels and 12.5 on the SIMD backend. The design hoped for the SIMD backend's. The
  columns the GPU held in its own memory, 0.9 GB at the most, are now the host's, and are
  the same bytes in another place. What Metal still holds of its own is the buffers of a
  launch, which it keeps for the next launch of the same size, up to a gigabyte.
- **A card is unchanged**, and so are the SIMD backend and the CPU's kernels.
- **Two checks a card lacked were added.** Removing the room made for a quotient's columns,
  or for a table's constraint sums, failed no test on the 3080. Both drivers made room
  before this step and do now, and each has a test that holds it to that.

**Tests**. In the loader (`kernels/metal.rs`): what a copy, a kernel and a fill write to
memory lent for it is in the host's memory, with nothing fetched, and the host's reading
waits for what writes it and for nothing else; sealed, the buffer is refused a copy, a
fill, a send and a kernel that would write it, and is read still; given back, it waits for
what reads it and then frees what owned the memory, once; memory Metal does not take comes
back with its owner; what owns a buffer's memory can be taken from it and given to it, and
a buffer dropped and not given back frees nothing; a buffer given back is no longer
Metal's, asked of the Objective-C runtime. In the list of columns (`kernels/resident.rs`):
a column is made in the host's memory at 2^16 values and more on a Mac and never on a
card; kept, it is on no list, takes none of the device's memory and is written no more;
the host reads it with the copy that makes it still to run, and a second time without
taking the device; taken, it is the same memory; in an order that is not the host's it is
refused; room is made for a column that takes the device's memory, and for those its
driver took before it, and none for one in host memory. In the columns' tests
(`tests/backend_device.rs`): a table's twelve lookup columns of 2^16 rows are written in
host memory on a Mac, with nothing fetched and none moved out, with room and with none;
the host reads one and the device reads it still; one value is read with no kernel
launched; written or taken by the host it is the same memory, given back first; dropped
unread, the device has what it had; a domain's points are lent and not sent. In the
device's tests (`tests/kernels_device.rs`): every column a driver leaves is in the place
its size says, for each of the eight; a transform that is fetched is never written in the
host's memory; room is made for a quotient and for a table's sums before they are kept.

**Checked**: on the iMac, every Rust test with every proof made through Metal, on the
CPU's kernels and on the SIMD backend, 631 pass each way; the device's and the columns'
tests with room and with none, 34; a debug build's own tests and the device's, 569; the
default build, 472; the Python tests of Metal and of devices with the slow one, 11 pass
and 5 are skipped. Here, through the 3080, with room and with none, 616 each, with kernels
of one size 597, on the CPU's kernels 616, the default build 472, and the device's tests
in a debug build, 34. Lint is clean for both systems. Two tests were added after those
runs, for the room a quotient and a table's sums are given: the device's and the columns'
tests were run again with them on both machines, with room, with none and in a debug
build, and the kernels' unit tests on the iMac. Eighty-one alterations on the iMac, where
alone a result is written in host memory: each fails a test by name. Fourteen of them
matter to a card and were run through the 3080: twelve failed a test, and two failed none
until the two tests above were written.

## Step 5.6, what a Mac gains

Measured on 2026-12-31, on the prover of step 5.5. No code of the prover changed.

- **`tools/card_run` takes a device and a model.** `run.sh` reads `DEVICE`, which is
  `METAL` on macOS and `CUDA` anywhere else unless said, and runs on a Mac. `pack.sh` takes
  `MODEL`, `RUN` and `PROOF` for a model that is one directory and packs it as a chain of
  one segment. Which way goes first changes each round. The summary has the most memory
  each way held, where the seconds went all three ways, and which operations the device's
  pack has no kernel for.
- **It was run from end to end on both machines**, with DeiT-Tiny: packed here, and built,
  its packs written, the device's tests run and the proofs timed, on the iMac through
  Metal and here through the 3080. Every proof is the Linux machine's SIMD proof byte for
  byte.

### The three ways in turn

What the tool measures: six rounds, one proof each way a round. Seconds, in the order they
were made:

| | Each round | The middle of six | Memory at its most |
| --- | --- | --- | --- |
| Through Metal | 6.73, 6.90, 7.74, 7.87, 7.59, 8.63 | 7.67 | 13.4 GB |
| tinygrad's CPU kernels | 7.51, 7.78, 7.89, 7.70, 7.75, 7.86 | 7.77 | 13.0 GB |
| The SIMD backend | 7.63, 7.71, 7.86, 7.73, 7.77, 7.81 | 7.75 | 12.5 GB |

Level, and Metal alone moves: by two seconds across the run, where the processor's two
ways move by a third of one.

### Each way in a row

After five minutes with the machine left alone: six proofs through Metal, six on the SIMD
backend, six on the CPU's kernels, and six through Metal again. Seconds:

| | Each proof |
| --- | --- |
| Through Metal, from idle | 11.57, 7.63, 6.95, 6.85, 7.43, 6.70 |
| The SIMD backend | 7.56, 7.56, 7.56, 7.61, 7.70, 7.77 |
| tinygrad's CPU kernels | 7.80, 7.65, 7.68, 7.71, 7.84, 7.72 |
| Through Metal, straight after those | 8.02, 7.57, 7.48, 7.26, 7.48, 7.26 |

- **What a proof through Metal takes depends on what the Mac did before it.** The first
  after five idle minutes takes 11.6 seconds, seen three times today. In a row they settle
  at 6.7 to 7.0. After two minutes of proofs on every core they take 7.3 to 8.0 and have
  not settled in six.
- **The processor's two ways do not care**: 7.6 to 7.8 seconds whatever came before.
- **It is the constraints.** That part of a proof takes 1.5 to 1.7 seconds through Metal
  at its best, 2.0 to 2.6 after the processor's proofs and 4.6 from idle. On the CPU's
  kernels it takes 1.2, always. The lookup columns move the same way from idle, 4.4
  seconds where 2.8, and little otherwise. Nothing else in a proof moves.
- **Why the GPU is slow at those times was not found.** A guess: its clock is turned down
  when it has been idle or the chip is warm, and a proof's short bursts of kernels do not
  turn it up. Reading the GPU's state needs the owner's password on that machine.

### Where a proof's seconds go

The second round of the run in turn, each way. Seconds:

| | Through Metal | CPU kernels | SIMD |
| --- | --- | --- | --- |
| The main trace's columns and commitment | 0.71 | 1.12 | 1.02 |
| The lookup columns and their commitment | 2.79 | 3.80 | 2.57 |
| The proof library's part | 3.40 | 2.87 | 4.11 |
| of which the constraints | 1.71 | 1.24 | 2.44 |
| of which every column at a point | 1.31 | 0.96 | 1.19 |
| of which FRI's quotient, folds and trees | 0.16 | 0.48 | 0.32 |
| In all of them, the trees | 0.83 | 3.66 | 1.90 |
| In all of them, the FFT | 1.53 | 1.53 | 1.85 |

- **The GPU's gain is the trees**: 0.8 seconds where the SIMD backend takes 1.9 and the
  CPU's kernels 3.7.
- **Two operations are quicker on the CPU's kernels than on the GPU**: the constraints,
  and a column at a point.
- **What is still the host's in a proof through Metal**: the FFT, 1.5 seconds, by
  decision; the lookup argument's sums and running sums; the adding up of a sum's parts;
  and what is no kernel's, the witness, the traces, the channel and the queries. A pack
  for Metal has kernels for hashing, the constraints, a point's weights and the sums with
  them, FRI's numerators, quotient and folds, and the lookup columns.

### A Metal pack with less in it

The same pack with some operations' kernels struck from its list, so that the CPU's
kernels do them: an experiment, by editing the pack's manifest, with nothing built. Proofs
in a row, each the same bytes. Seconds:

| The GPU does | Each proof, two rows of five | The middle |
| --- | --- | --- |
| Everything in the pack, as now | 8.86, 8.32, 7.59, 7.65, 7.27 and 7.24, 7.16, 7.54, 7.96, 6.92 | 7.57 |
| All but the constraints | 6.59, 6.38, 6.70, 6.50, 6.43 and 6.51, 6.53, 6.41, 6.40, 6.34 | 6.47 |
| All but the constraints and a column at a point | 7.49, 6.11, 6.42, 6.33, 6.11 and 6.21, 6.18, 6.32, 6.32, 6.28 | 6.30 |
| And not the lookup columns either, one row | 6.30, 6.42, 6.36, 6.39, 6.38 | 6.38 |

And after five idle minutes, with all but the constraints and a column at a point: 6.24,
5.99, 6.07, 6.06. Then with all but the constraints: 6.42, 6.36, 6.48, 6.36.

- **With the constraints on the processor a proof through Metal is steady.** In this one
  trial it was not slow from idle either, 6.2 seconds for the first proof where 11.6 was.
  [Two later trials were](#a-metal-pack-with-less-in-it-built): the first proofs from an
  idle machine take 7.7, and then it is 6.
- **With a column at a point there too it takes 6.0 to 6.3 seconds**, against 7.6 to 7.8 on
  the SIMD backend: a fifth less, in every row taken.
- **The lookup columns are the same either way.**
- **It would be a change like step 5.1**: three more names in the list of what a Metal
  pack leaves to the CPU. It is not made. It is one model on one Mac, and the constraints
  are the operation a larger model has most of.

### What it says

- **As the pack stands, Metal is not clearly ahead of the Mac's processor.** Level in a
  run of the three in turn, a tenth ahead in a row of its own, and half as slow again for
  one proof on an idle machine, which is how a proof is mostly asked for.
- **With two operations left to the processor it is ahead by a fifth**, and steadily.
- **Beside the 3080**: 6.3 seconds through the card here against 8.2 to 8.4 on this
  machine's processor, a quarter less, with the FFT on the card and every operation the
  card's. A Mac's GPU is quicker than its processor at hashing and at little else that a
  proof does.
- **The owner's rule was**: if step 5.5 does not put Metal clearly ahead on DeiT-Tiny, the
  loader stays a device that works and is the default nowhere. By the pack as it is, that
  is where it stays. The experiment says a lighter pack would change the answer, and that
  is the owner's to decide.

**Checked**: the two scripts and the summary on both machines, from the tar file to the
summary, with every stage; 18 proofs on the iMac and 6 here, each the run's own bytes; the
device's tests inside the run, 91 on the iMac and 76 here. The script of the last experiment had a
fault of mine at first, a manifest left with a comma too many, which the prover refused:
three packs were made again and timed again. Not checked: SmolLM2's chain through the
changed scripts, which is 3 GB to pack and was not packed again; any other Mac.

## A Metal pack with less in it, built

On 2026-12-31, on the owner's word after step 5.6's experiment. Python alone: the prover
is as it was.

- **A Metal pack leaves three more things to the CPU's kernels by default**: a model's
  constraints, with the neighbouring rows they read; a point's weights; and the sum of a
  column times them. They join the FFT in `kernels.DEVICE_LEFT_TO_THE_CPU`. What a Mac's
  GPU is left with is the hashing of a tree, FRI's numerators, quotient and folds, the
  lookup columns, and the pick of a column's values.
- **Asked for everything, a pack has everything**, as before: `--min-log-rows`, which is
  what the tests of a device and a measurement use.
- **A card's pack is the same bytes.** DeiT-Tiny's for the 3080, written before the change
  and after: its four files compare equal.
- **The prover does with the CPU's kernels what a pack lacks**, which each operation has a
  test for already. Nothing in it was changed.

### DeiT-Tiny on the iMac, with the pack the command writes

89 kernels for Metal, where 177 were. By `tools/card_run`, six rounds, the three ways in
turn; every proof the Linux machine's SIMD proof byte for byte. Seconds:

| | Each round | The middle of six | With the pack of before, earlier that day |
| --- | --- | --- | --- |
| **Through Metal** | **5.91, 6.00, 6.28, 6.12, 6.01, 6.30** | **6.07** | 7.67 |
| tinygrad's CPU kernels | 7.37, 7.69, 7.78, 7.75, 7.80, 7.88 | 7.77 | 7.77 |
| The SIMD backend | 7.64, 7.62, 7.72, 7.62, 7.76, 7.82 | 7.68 | 7.75 |

In a proof through Metal now: 3,366 kernels launched where 14,372 were; 0.07 GB sent and
0.78 GB fetched, all of it hashes; 948 columns written in host memory, 1.27 GB. Memory at
its most is 13.4 GB, as it was.

And in a row, from a machine left alone for five minutes. Seconds:

| | Each proof |
| --- | --- |
| The new pack, six, then the processor's twelve, then six more | 7.78, 7.62, 7.72, 7.59, 7.90, 7.94, and after them 6.25, 6.21, 6.10, 6.08, 6.17, 6.09 |
| The new pack, fourteen | 7.75, 7.68, 7.78, 6.07, 5.92, 5.89, 6.04, 6.09, 6.29, 6.13, 6.22, 6.15, 6.26, 6.19 |
| The pack of before, fourteen | 10.55, 7.62, 6.90, 6.91, 7.79, 7.06, 7.03, 7.79, 7.62, 7.65, 7.27, 7.86, 6.80, 6.81 |

### What it says

- **Timed in turn, a proof through Metal takes a fifth less than on the processor**: 6.1
  seconds against 7.7, in every round of six.
- **From an idle machine the first proofs take 7.7 seconds, which is the processor's
  time, and then it is 6.** How many is not fixed: three in one trial, six in another, and
  none in step 5.6's. In those proofs the GPU does everything it does at half its speed,
  the hashing too, and then in one step it does not. With the pack of before the first
  proof from idle took 10.6 to 11.6.
- **What I said at step 5.6 was too much.** One trial there had the first proof from idle
  at 6.2 seconds, and I wrote that such a pack is not slow from idle. Two trials since
  were. It is as slow as the processor from idle, for some proofs, and no slower.
- **Nothing measured has Metal behind the processor now**, and nothing wanders: every
  proof with the new pack is within a quarter of a second of 6.1 or of 7.75.
- **The GPU's slow spell is not explained**, as at step 5.6. It ends sooner the more the
  GPU is given, which the old pack gave it; the new pack is quicker all the same, by 15
  seconds over the fourteen.
- **It is one model on one Mac.** The constraints are what a larger model has most of, and
  on a Mac with a larger GPU or fewer cores the list may be wrong. `--min-log-rows` writes
  everything, for whoever measures another.

**Tests** (`tests/test_metal.py`): what the list is, for each device; a pack by default
has the nine operations left and none of the seven; asked for everything it has all
sixteen; and each of the seven is left out for being on the list, by its own name: with
one name alone on the list, the pack lacks that operation and no other. On a Mac, a model
set up for Metal has a pack of the nine, and its proof is the SIMD backend's.

**Checked**: the Python tests of Metal and of devices, here, 10 pass and 4 are skipped for
want of a Mac or a prover built for it; on the iMac, with the slow one that proves through
Metal, 11 pass and 5 are skipped. Twenty-two alterations of the list and of the pack's
writer, here: each fails the test. The measurement above ran the tool from end to end on
the iMac again. Not run: the Rust tests, which no change reaches; any model but DeiT-Tiny.

## Decisions for the owner

Approved as recommended on 2026-12-30.

1. **The FFT off the GPU on a Mac, by default.** Recommended: yes. It is measured, it is
   Python alone, and it can be undone by a list.
2. **How host memory becomes memory Metal can wrap.** Recommended: A, the allocator, with
   5.3 as its gate. B if the gate fails.
3. **The steps in this order.** Recommended: yes. 5.1 first, because it reaches the
   processor's time on its own.
4. **When to stop.** Recommended: the owner decides at each report. If 5.5 does not put
   Metal clearly ahead of the processor on DeiT-Tiny, the loader stays as a device that
   works and is not the default anywhere.
5. **A model larger than DeiT-Tiny on the Mac.** Not in this plan. SmolLM2's larger
   segments do not fit 24 GB on any backend.

## Not known, and what could go wrong

- **The gain.** One model, one Mac, and timings there that move by a quarter between runs.
  Parity is measured. Anything better is a guess until 5.5.
- **What Metal does with a great deal of wrapped memory.** A proof's columns are 13 GB.
  Whether wrapped memory counts against what Metal recommends for a process, and what
  happens past it, was not tried.
- **The allocator's cost** on the processor's paths, and its effect on programs that are
  not the prover but link it: the tests, the timing harness.
- **A wrapper that outlives its memory** is a kernel writing to memory that is someone
  else's. The tests above are for that; a mistake there may not fail a test.
- **A lent column and the host at once.** The host must not read a column a kernel is
  writing. Step 4's list of buffers that kernels touch is what the doors wait on, and it is
  the design's weight-bearing part.
- **Metal accepted memory its documentation rules out.** The design does not rely on that,
  and a later macOS may refuse what this one took.
- **The Mac's own time.** With the FFT on the processor, the GPU and the processor's cores
  are used by turns, not together. Whether they can be used together is not looked at here.
