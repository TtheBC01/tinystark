# Several cards at once

A plan to prove a chain's segments on every card a machine has, as many at a time as there
are cards.

Status on 2027-01-01: **approved by the owner as drafted, with each recommended
[decision](#decisions-for-the-owner).** Steps [1](#step-1-built-a-card-by-its-number) and
[2](#step-2-built-the-handing-out) are built and
[step 3 is measured](#step-3-measured-several-at-once-on-this-machine), with the rule for
threads it chose built. [Step 4 is measured](#step-4-measured-two-cards) on a rented machine
with two cards: the chain takes 49 seconds on two where 81 on one, and 30 with two proofs at
once on each. Every step is done, and [decision 5](#decisions-for-the-owner) is made: more
than one proof on a card stays a device named twice, and the documentation says when it
pays. [Laya's decision model](#laya-on-the-two-cards) was timed on the same machine every
way the prover has: 579 seconds on the SIMD backend, 453 through one card, 273 through two,
and 172 with two proofs at once on each.
It follows [the measurement on a rented card](DEVICE_COLUMNS.md#step-6-measured-a-card-that-holds-a-proof),
whose figures it uses.

## The short version

- **What it does.** A model too large for one proof is a chain of segments, and each
  segment's proof is made without any other's. With two cards, two segments are proved at
  once, one on each.
- **What it does not do.** It does not spread one proof over several cards. That is a
  different and larger job, and [it is not this plan](#what-this-plan-is-not).
- **What changes.** The prover takes a card by its number, `CUDA:1`, as tinygrad names it.
  Asked to prove a chain on several devices, it starts one process of itself for each proof,
  each with one card. Nothing about what is proved changes, nor any constraint, commitment,
  file format or the verifier, and every proof is the same bytes as today.
- **What it gains, measured since this was written:** on two A6000s SmolLM2's chain takes
  49 seconds where one card takes 81, and 30 with two proofs at once on each card:
  [step 4](#step-4-measured-two-cards). What follows is what was known before.
- **What it may gain.** Not known for two cards: no machine with two has been run. SmolLM2's
  chain took 63 seconds through one card, one segment after another. With nothing of the
  host's in the way, two cards would halve that and four would bring it to the longest
  segment's 15 seconds. The host is in the way, by an amount one card cannot tell apart from
  the card's own: [what was measured](#what-was-measured-with-one-card).
- **Where it is tested.** The naming and the handing out can be built and tested on this
  machine's one card and on the CPU in CI. That the second card is the one used needs a
  machine with two, which is a rental of about two dollars an hour.

## What is known

**A chain's segments are already proved one by one, each alone.** Read in
`prover/src/main.rs`: the `prove` command takes a chain's segments in turn, prepares each
once for every run given, proves it for each run, and lets it go. A segment whose proof is
there and accepted is not proved again. When every segment has its proof, the chain's own
proof is put together from them. A segment's directory is a model's directory, and
`tools/card_run` proves each as a process of its own: sixty proofs were made that way on
2026-12-31, each the run's own bytes.

**The loader opens one card, the first, once for a process.** Read in
`prover/src/kernels/cuda.rs`: `Device::open` asks the driver for card 0, and the device is
kept in one place for the life of the process. Everything that keeps columns on a card is
built on there being one.

**tinygrad names a card by a number and several by a tuple.** Read in tinygrad at the pin:

- `"CUDA:1"` is the second card, and `"CUDA"` is `"CUDA:0"`; its CUDA device reads the number
  after the colon and asks the driver for that card.
- Several devices are a tuple of names: `Tensor.to` and `Tensor.shard` take
  `tuple[str, ...]`.
- `Device["CUDA"].count()` is how many cards the driver has.
- There is no name for "every card". tinygrad's own examples build the tuple from a count.

**The driver hides cards when told to.** With `CUDA_VISIBLE_DEVICES` set to nothing, the
prover on the rented machine stopped with the driver's own words, "no CUDA-capable device is
detected". So a process given one card by that variable sees it as card 0 today, with no
change to the prover. Not tried with two cards, there being none.

**A card's pack is compiled for a capability**, `sm_86` for both cards run so far, and
`tinystark.kernels.cuda_arch()` reads the first card's. A card loads a pack compiled for its
own capability or an older one, and refuses a newer one: read in `cuda.rs`.

**A process takes what its card has free when it opens it, less 2 GB**, for columns, unless
`TINYSTARK_DEVICE_MEMORY` says otherwise. Two processes on one card would each take all of
it.

### What was measured, with one card

On the rented machine of 2026-12-31: one RTX A6000 of 48 GB, an AMD EPYC of 14 threads,
98 GB of memory.

**The chain, one segment after another**, the middle run of each segment added up:

| | Seconds | The most host memory a proof held |
| --- | --- | --- |
| Through the card | 63.4 | 2.9 to 14.3 GB |
| The CPU's kernels | 109.8 | 10.5 to 26.6 GB |
| The SIMD backend | 94.5 | 10.1 to 26.6 GB |

- The segments are not alike: the first takes 9.8 seconds through the card, the last, the
  argmax, 15.4, and the eight between 4.0 to 5.6.
- **A proof through a card that holds it keeps a third of the host memory** the processor's
  ways keep, for the eight middle segments 4.2 to 4.8 GB against 15. Several at once fit an
  ordinary machine's memory.

**Several proofs at once, all on the one card and the one processor.** Middle segments of
the same size, two rounds, every proof the run's own bytes:

| At once | Seconds for each proof | Proofs a minute | Against one at a time |
| --- | --- | --- | --- |
| 1 | 4.9 | 12.1 | 1.0 |
| 2 | 5.8 to 6.2 | 20.0 | 1.6 |
| 3 | 8.3 to 9.0 | 20.5 | 1.7 |
| 4 | 9.5 to 10.7 | 23.5 | 1.9 |

- **Two at once is 1.6 times the proofs, on one card.** That is with both sharing the card
  and both sharing fourteen threads.
- **By itself it cannot say which of the two is the limit.** A second card takes away the
  card's part of the slowdown and none of the processor's. If the slowdown were all the
  card's, two cards would be twice the proofs; if all the processor's, 1.6 times.
- **Four proofs at once fitted a card of 48 GB**, at 11.5 to 12 GB each at their most. None
  was refused, and they did not all reach their most at once.

**One proof with fewer threads**, `RAYON_NUM_THREADS`, on the same machine:

| Threads | A middle segment | The first | The argmax |
| --- | --- | --- | --- |
| 14 | 4.7 to 5.0 | 9.8 | 15.1 |
| 7 | 5.1 to 5.2 | 11.5 | 16.2 |
| 4 | 6.1 to 6.3 | | |
| 2 | 7.8 | | |

- **Half the threads cost a proof 7 to 18 parts in a hundred.** And two proofs at once on
  the one card took the same 6.0 to 6.5 seconds each whether each had all fourteen threads
  or seven.
- **So most of the slowdown of two at once is the card's**, which a second card takes
  away. By these figures a middle segment on a card of its own with half the threads is
  5.2 seconds where 4.8, and two cards are near 1.85 times the proofs. That is an estimate
  from one card: the memory the copies go through is shared too, and was not measured
  apart. (Measured since: [1.65 times](#step-4-measured-two-cards). This reading was wrong,
  and most of the slowdown is the host's.)

## The design

### A card by its number

- **`TINYSTARK_DEVICE=CUDA:1`** to the prover, and **`device="CUDA:1"`** in Python.
  `"CUDA"` is `"CUDA:0"`, as in tinygrad.
- The loader asks the driver for that card. A number the machine has no card for is
  refused, and the message says how many cards there are.
- `"METAL"` and `"CPU"` take no number: an Apple-silicon Mac has one GPU. `"METAL:1"` is
  refused.
- A card's pack is found as today, in the model's `kernels/cuda`, and held to the card it is
  loaded on: a pack compiled for a newer capability than the card's is refused, as it is
  today.

### Several devices

- **In Python a tuple**, as tinygrad has it: `device=("CUDA:0", "CUDA:1")` to `setup`,
  `prove` and `prove_chain`. **To the prover a list with commas**:
  `TINYSTARK_DEVICE=CUDA:0,CUDA:1`.
- One name is what it is today. Nothing changes for anyone who names one device or none.
- `setup` with several writes one pack, for the oldest capability among the cards named,
  which every one of them loads.

### Handing the proofs out

When `prove` is given several devices, the process that was started opens no device. It:

1. **Lists what is to be proved**: each segment that has a run without an accepted proof.
   A segment is the unit, with all its runs, so that it is still prepared once.
2. **Orders the list largest first**, by the segment's rows, which its model says. The long
   segments then start early and the short ones fill in behind them.
3. **Starts one process of itself for each device**, giving it the next segment on the list
   and its device by `TINYSTARK_DEVICE`. That process proves one segment exactly as the
   prover does today, writes its proofs, and ends.
4. **Gives the next segment to whichever device comes free**, until the list is empty.
5. **Puts the chain's proof together**, as today, when every segment has its proof.

- **One process for each proof** is what was measured: all sixty proofs and the proofs at
  once were made so. A process gives its memory back when it ends, and the loader's one
  device for a process stays as it is.
- **A process that fails stops the handing out.** The ones running are waited for, the
  command fails with the failed one's own words and its segment's number, and no chain
  proof is written. Run again, it goes on where it stopped: the proofs that were made are
  accepted and skipped.
- **A model that is not a chain, with one run, is one proof**: it is made on the first
  device named. With several runs, the runs are handed out as segments are.
- **What each process may take of the processor** is a number of threads. On the rented
  machine it made no difference whether two proofs divided the threads or each took all.
  Step 3 measures it here before a rule is chosen.

### More than one proof on a card

A name given twice, `("CUDA:0", "CUDA:0")`, is two proofs at once on one card. It is what
the measurement above did, and it is how the handing out is tested on a machine with one
card.

- Each process on a shared card is told its share of the card by `TINYSTARK_DEVICE_MEMORY`:
  what the card has free, less the margin, divided by how many share it.
- A proof too large for its share moves columns out and slows down. It does not fail.
- Whether it is worth offering, beyond the tests, is a decision below.

## Steps

Each ends with its tests passing and a report, and none starts without the owner's word.
Prover changes get the full treatment: each new condition removed in turn, and a timing
before and after.

| # | Step | Done when |
| --- | --- | --- |
| 1 | **A card by its number.** The loader opens the card named; the names in Python and to the prover; the refusals. [Built](#step-1-built-a-card-by-its-number) | Every test passes as today with `CUDA` and with `CUDA:0`; `CUDA:1` is refused on this machine with the count in the message; `METAL:1` and `CPU:1` are refused. Proofs the same bytes, a proof's time unchanged |
| 2 | **The handing out**, with devices named several times. The list, the order, the processes, the failure of one. [Built](#step-2-built-the-handing-out) | A chain proved on `CPU,CPU` and on `CUDA:0,CUDA:0` is the same bytes as proved in turn; a process made to fail fails the command and leaves no chain proof; a rerun goes on where it stopped. The CPU's tests light enough for CI |
| 3 | **Measured here.** Two at once on the 3080 with the shares of its memory, and the threads for each process. [Measured](#step-3-measured-several-at-once-on-this-machine) | A table, and the thread rule chosen from it |
| 4 | **Two cards**, on a rented machine. SmolLM2's chain on one card and on two, by `tools/card_run` with a device list. [Prepared](#step-4-prepared-what-to-take-and-what-to-run), and [measured](#step-4-measured-two-cards) | That the second card is the one used, every proof the same bytes, and the chain's seconds on one and two |

### Tests

- **Every refusal has a test**: a card number the machine lacks, a number on a device that
  takes none, a name that is no device's, a pack newer than one of the cards, an empty list.
- **The same bytes**: a chain proved with several devices against the same chain proved in
  turn, segment by segment and the chain's proof.
- **A failure is not hidden**: one process made to fail, by a test's own variable, with the
  others running. The command fails, names the segment, and writes no chain proof.
- **Nothing is proved twice and nothing is missed**: the handing out is tested as a list,
  without a prover, with more segments than devices and fewer.
- **In CI**, which has no card: the list's tests, the refusals, and one small existing chain
  on `CPU,CPU`. No new job, and nothing slow.
- **What cannot be tested here**: that `CUDA:1` opens the second card. This machine has one.
  Step 4 is where it is checked, and until then the step 1 report says so.

## Step 1, built: a card by its number

Built on 2026-12-31. Nothing of what is proved changed, and no file format.

**What it is.**

- **To the prover**, `TINYSTARK_DEVICE=CUDA:1` is the machine's second card, and `CUDA` and
  `CUDA:0` are the first. The loader asks the driver how many cards it has, then for the one
  named, and makes its context there. `KernelPack::device_number()` says which it opened.
- **In Python**, `device="CUDA:1"` to `Prover`, `setup`, `prove` and `prove_chain`. `setup`
  compiles the card's pack for the card named: `kernels.cuda_arch(1)` is the second card's
  capability.
- **A process has one card**, as before. Asked for a second, it refuses.

**What is refused**, each with a test:

| Asked for | Where | What is said |
| --- | --- | --- |
| A card the machine has not got, `CUDA:1` here | The prover, before anything is opened | `CUDA:1: the driver has 1 card for this process, numbered from 0` |
| The same at `setup` | Python, before a kernel is written | `CUDA:1: this machine has 1 CUDA card, numbered from 0` |
| `CPU:1`, and `METAL:1` on a Mac | The prover and Python | `takes no number but 0, a machine having one` |
| `CUDA:`, `CUDA:x`, `CUDA:-1`, `CUDA:+1`, `CUDA: 1`, `CUDA:1:2` | The prover and Python | What follows the colon is the device's number, in digits |
| `METAL:1` to a prover built for a card, `CUDA:1` to a Mac's | The prover | `unknown device`, as without a number |

- "For this process" is because the driver hides cards when `CUDA_VISIBLE_DEVICES` says so:
  the count is of the cards the process was left.
- A number refused is not what the process is left with: the count is asked before a card is
  opened, and a test goes on to compute on the card it had.

**Where the plan's words and tinygrad's differ, tinygrad's were followed.** The plan said the
CPU and a Mac's GPU take no number. tinygrad reads `CPU:0` as `CPU` and `METAL:0` as `METAL`,
and a line such as `f"METAL:{i}"` over a count of one writes exactly that. So `:0` is taken
on every device, and any other number refused on those two.

**What was left as it is.** `python -m tinystark kernels --device` takes a device's kind,
`CUDA`, and `--arch` the capability to compile for. A pack is for a kind and a capability,
not for a card.

**What was run.**

| Where | Named | Result |
| --- | --- | --- |
| The 3080, every test of the prover, release | `CUDA:0`; `CUDA`; `CUDA:0` with no room on the card | 617 passed each way |
| The same, debug | `CUDA:0` | 617 passed |
| The 3080, the pack of one size | `CUDA:0` | 597 passed |
| No device: the CPU's kernels, and the default build | | 617 and 472 passed, release and debug |
| Python through the card, four files with the slow tests | `CUDA`, `CUDA:0`, and one more card than the machine has | 94 passed; 3 skipped, which want a Mac |
| The iMac, every test of the prover, release | `METAL`; `METAL:0` | 632 passed each way |
| The iMac | `METAL:1` | Refused, with the words above |

Lint passes for the default build, the tinygrad backend, and the Mac's build; the verifier
alone still builds.

**A proof's time is unchanged**, through the 3080, the program of before the step and the one
after it in turn, four rounds, seconds:

| | Before, `CUDA` | After, `CUDA` | After, `CUDA:0` |
| --- | --- | --- | --- |
| DeiT-Tiny | 6.13 to 6.19 | 6.15 to 6.18 | 6.15 to 6.27 |
| SmolLM2, a middle segment | 5.54 to 5.58 | 5.51 to 5.53 | 5.46 to 5.50 |

Every proof is the same bytes as before the step, and SmolLM2's is the proof on disk from
before the backend. On the CPU's kernels, one round each: DeiT-Tiny 8.09 before and 8.18 and
8.69 after, SmolLM2 9.17 before and 8.95 after. One round does not tell those apart.

**Each new condition was removed in turn**, 19 on this machine in copies of the repository
and the two that are a Mac's on the iMac. The unaltered copies passed first.

| Removed | Caught by |
| --- | --- |
| That a number is there after the colon; that it is digits; that the CPU has none but 0 | The prover's test of names, with no device |
| That the number is one of the machine's cards | The prover's test that opens a device and asks for one the machine lacks |
| The number given to the loader when a pack is attached | The same |
| The number given on from a device's name, and from a name with the pack named apart | The Python test that proves on a card, which asks the prover for one card too many both ways |
| Python: the digits, the numbers on the CPU and on Metal, the check where a prover is made, the count | The Python test of names, which needs no card |
| Python: the pack compiled for the card named, and the pack's directory found by the device's kind | The Python test that proves on a card, and the test of names |
| On the Mac: that Metal has no number but 0 in a name; that its loader refuses another | The prover's two tests there |

**Three were not caught, and cannot be with one card.** They are not counted as tested:

- The refusal of a second card by a process that has one open. Removed together with the
  count it is caught, so each is enough here and only the count is shown to be needed.
- That the loader asks the driver for the card of the number, and not always the first.
- That the pack says which card it opened, and not always 0.

**What is not tested, and cannot be on a machine with one card:**

- **That `CUDA:1` opens the second card.** Every test here that names a second card is of its
  refusal. Step 4 is where it is opened. ([It was](#step-4-measured-two-cards), and the
  three conditions above that one card could not test are caught there.)
- **The refusal of a second card by a process that has one.** With one card, the count
  refuses first.
- **A pack compiled for the second card's capability** where the cards differ.

## Step 2, built: the handing out

Built on 2026-12-31. Nothing of what is proved changed, and no file format.

**What it is.**

- **To the prover**, `TINYSTARK_DEVICE=CUDA:0,CUDA:1` is two devices. `prove` then opens no
  device. It starts one process of itself for each proof, gives each one device of the
  list, and gives the next proof to whichever device comes free.
- **In Python**, `device=("CUDA:0", "CUDA:1")`, a tuple as tinygrad has it, to `Prover`,
  `setup`, `prove` and `prove_chain`. A tuple of one name is that name.
- **A chain's segments are the proofs**, each with every run that has no accepted proof of
  it, so a segment is still prepared once. They are taken largest first: by the rows of the
  segment's tallest column, and among segments of one height by the cells they commit to.
  Both are its commitment's to say, and `setup` prints them.
- **A model's runs are the proofs** where it is not a chain. One run is made on the first
  device named.
- **A device named twice has two proofs at once.** Each process on a shared card is told
  how many share it and lets its columns take that part of the card.
- **`setup` computes in one process**, on the first device named. With several cards named
  it compiles the kernels for the oldest of them.
- **One name, or none, is what it was.** The command then proves in its own process, in
  turn, and prints what it printed.

**What is printed.** A line as each proof is done, `segment 004 of 10 proved on CUDA:1`, in
the order they end, and `segment 004 of 10 proved already` for one that needed nothing. A
process's own output is kept apart and is not printed unless it fails.

**When a process fails.** The proofs being made are finished and no other is started. The
command fails, and says each segment that failed, the device it was on and the process's own
words, and how many were never started. No chain proof is written. Run again, it proves what
has no accepted proof.

**A shared card's memory.** A process alone lets its columns take what the card has free
less 2 GB. One of several takes its part of what is free, less 2 GB of its own. On the 3080:

| Processes on the card | Each one's columns may take |
| --- | --- |
| 1 | 7.4 GB |
| 2 | 2.6 GB |
| 3 | 1.0 GB |

- **This is not what the plan said.** It said what is free less the margin, divided. That
  leaves two processes one margin between them, and each needs its own for the buffers of a
  launch and the hashes on their way out.
- **The process is told how many share, not how many bytes.** `TINYSTARK_DEVICE_SHARERS` is
  set by the command for each process it starts. The command opens no device, so it cannot
  know what a card has free; the process that opens the card does. `TINYSTARK_DEVICE_MEMORY`,
  where a user sets it, is still what a process goes by.
- **A process started later sees less free** and takes a part of that. It errs on the side
  of moving columns out, never on the side of filling the card.
- On a Mac the columns of one process may take an eighth of the memory Metal recommends,
  and of several processes that eighth between them.

**On the SIMD backend** a device is the CPU, and a list is of that name alone: `CPU,CPU` is
two proofs at once on the processor. That is what continuous integration runs, which builds
no tinygrad backend and has no card.

**What is refused**, each with a test:

| Asked for | What is said |
| --- | --- |
| `CUDA:0,` or `,CUDA:0` or `CUDA:0,,CUDA:1` | a comma with no device's name on one side of it |
| A name in the list that is no device's, `CPU,GPU`, or has a space, `CPU, CPU` | `unknown device`, as for one name |
| Any device but the CPU in a list on the SIMD backend | `unknown device`, and that the SIMD backend computes on the CPU |
| In Python: a tuple of none; names of two kinds of device beyond the CPU; a list in one string, `"CUDA:0,CUDA:1"` | `ValueError` |
| A card the machine has not got among several | At `setup`, with the count, before a kernel is written. At `prove`, by the process given it: the command fails and names the segment |

**Where the build departs from the plan.**

- **The test of a failure uses no variable of its own.** The plan had one process made to
  fail by a variable for tests. A segment's witness or commitment taken away fails its
  process just as well, and the prover has nothing in it for tests.
- **A shared card's memory**, as above.
- **The parent decides what is proved already**, by verifying each proof that is there
  against the segment's commitment, as the process that proves in turn does.
- **Largest first is by the tallest column and then by cells.** The first build went by
  cells alone, and the timing showed it wrong for SmolLM2: the segment that ends in the
  argmax commits to the fewest cells of the ten, has the tallest columns, and takes the
  longest, so it was begun last and ran alone at the end. The plan's own words were "by the
  segment's rows". It is begun first now. The evidence is one model's ten segments.

**What was run.** The whole matrix was run before the order of the handing out was changed
and three tests were added; what changed after it is in the command, the scheduler and the
tests, and the second column is what was run again on the finished source.

| Where | The whole matrix | Again, on the finished source |
| --- | --- | --- |
| The 3080 named `CUDA:0`, every test of the prover, release; the same with no room on the card; debug | 626 passed each way | The library's tests and the devices' own, release: 566 passed |
| The 3080, the pack of one size | 606 passed | |
| No device: the CPU's kernels, release and debug | 626 passed | 628 passed, release |
| The default build, release and debug | 478 passed | 480 passed, release and debug |
| Python, every test not marked slow, on the default build | 1,817 passed, 46 skipped | 1,817 passed, 46 skipped |
| Python through the card, with the slow tests | 96 passed; 3 skipped, which want a Mac | The three files that changed: 36 passed |
| The iMac, the default build; and every test named `METAL:0` | 478 and 641 passed | 480; the library's tests and the devices' own named `METAL:0`: 561 passed |

Lint passes for the default build, the tinygrad backend, and the Mac's build; the verifier
alone still builds.

**The tests that are new.**

- **The scheduler, with no prover**: every unit once and no place with two at a time, with
  more units than places, as many, fewer, and one place; the first units to the first
  places; a failure stops it and what is running is finished; the order by size; the list
  of names and who shares; the process's command and what it is told; a process that fails,
  says nothing, or is killed. They run in continuous integration.
- **A chain on `CPU,CPU` on the SIMD backend**, which continuous integration runs, in under
  a second: the same proofs as in turn; nothing proved twice; one run's lost proof made
  again alone; another run's proof not taken for this run's; two segments that fail, and
  one; mended and gone on; the flag of a dishonest prover reaching each process; a model's
  runs handed out; every refusal of a list.
- **On the tinygrad backend**: a chain on the CPU's kernels named twice and three times;
  `setup` on the first named and not the last.
- **On the 3080**: a chain with every operation on the card, handed out to the card named
  twice, three times, and beside the CPU, each the SIMD backend's proofs; a card the machine
  has not got among the devices; and that a process told two or three share its card takes
  that part of its room.

**Each new condition was removed or changed in turn**, 50 on this machine in copies of the
repository and 2 that are a Mac's on the iMac. The unaltered copies passed first.

- **47 of the 50 were caught at once.** Three were not, and each was a test that was
  missing: that `setup` computes on the first device named and not the last; that the flag
  reaches each process when a model's runs are handed out; and that a proof which reads
  well and is not accepted is not taken for proved. A test was written for each, and each
  is caught now.
- **One made a test spin for ever** in place of failing it: a scheduler with one place left
  the test of a failure waiting for a second that never came. The test's waits have an end
  now.
- **One of the Mac's two was not applied the first time**, the line having been formatted
  since the pattern was written, and read as not caught. Applied, it is caught.

**Timing**, through the 3080, the prover's own command built before the step and after it.

| | Before | After |
| --- | --- | --- |
| DeiT-Tiny, one proof, `CUDA`, four rounds in turn, seconds for the command | 7.33 to 7.44 | 7.37 to 7.45 |
| SmolLM2, a middle segment, the same | 8.56 to 8.61 | 8.50 to 8.61 |
| SmolLM2's chain of ten, in turn, `CUDA` | 87.9, 92.6 | 87.2 to 91.0, four runs |
| SmolLM2's chain handed out to the card named twice | | 116.1, 116.6 |

- **One device named costs what it did.**
- **Every proof is the one on disk**: the ten segments' and the chain's, in turn and handed
  out, and DeiT-Tiny's the same bytes before and after.
- **On this card two at once is slower than in turn**, 116 seconds against 88. Each process
  has 2.6 GB of the card for columns where one alone has 7.4, and the card holds neither
  proof. On the rented card of 48 GB two at once was 1.6 times the proofs. This is one
  model on one card, twice; step 3 is where it is measured properly, and it bears on
  [decision 5](#decisions-for-the-owner).

**What is not tested, and cannot be on a machine with one card**: two cards at once. Every
test here of several devices is of one card named more than once, or of the CPU. Step 4 is
where the second card is used.

## Step 3, measured: several at once on this machine

Measured on 2027-01-01 on this machine: an AMD Ryzen 7 3700X of 8 cores and 16 threads,
60 GB, and one RTX 3080 of 10 GB. SmolLM2's segments under the draft parameters; every
proof is the one on disk.

**In one line.** On this machine several at once gain nothing: through the card it is
slower than in turn, and on the processor a tenth faster at most. The card is too small to
hold two proofs and the processor has eight cores. What the step was for it did settle:
the processes are to divide the threads, and a shared card's memory is to be divided.

**A middle segment, several at once**, each proof a process of the timing harness, two
rounds. Seconds are a proof's own, apart from loading.

| Through the 3080 | Threads each | Columns' room each | Seconds each | Columns moved out, each | Proofs against one at a time |
| --- | --- | --- | --- | --- | --- |
| 1 alone | 16 | 7.4 GB | 5.7 | 900 | 1.0 |
| 1 alone | 8 | 7.4 GB | 5.2 to 5.3 | 900 | 1.09 |
| 1 alone, with the room of one of two | 16 | 2.6 GB | 10.1 to 10.2 | 2,850 | 0.56 |
| 2 at once | 16 | 2.5 to 2.6 GB | 14.2 to 14.5 | 2,900 to 3,600 | 0.79 |
| 2 at once | 8 | 2.5 to 2.6 GB | 12.4 to 13.1 | 2,900 to 3,600 | 0.89 |
| 2 at once, neither told of the other | 16 | 7.2 to 7.4 GB | 14.4 to 18.0 | 1,300 to 2,000 | 0.70 |
| 3 at once | 16 | 0.9 to 1.0 GB | 22.6 to 24.1 | 4,700 to 5,400 | 0.73 |
| 3 at once | 5 | 0.9 to 1.0 GB | 19.6 to 20.2 | 4,700 to 5,400 | 0.86 |

| On the processor | Threads each | Seconds each | Proofs against one at a time |
| --- | --- | --- | --- |
| The CPU's kernels, 1 alone | 16 | 9.3 to 9.4 | 1.0 |
| The CPU's kernels, 1 alone | 8 | 10.4 to 10.7 | 0.88 |
| The CPU's kernels, 2 at once | 16 | 17.1 to 17.6 | 1.08 |
| The CPU's kernels, 2 at once | 8 | 16.0 to 17.0 | 1.14 |
| The SIMD backend, 1 alone | 16 | 9.0 to 9.1 | 1.0 |
| The SIMD backend, 1 alone | 8 | 9.8 to 10.5 | 0.89 |
| The SIMD backend, 2 at once | 16 | 17.7 to 18.2 | 1.01 |
| The SIMD backend, 2 at once | 8 | 16.7 to 17.0 | 1.08 |

**The chain's two largest at once**, the first segment and the argmax, which the handing
out begins with: alone 14.6 and 10.2 seconds; at once 24.1 to 24.3 and 17.9 to 18.8 with
16 threads each, 22.3 to 22.6 and 19.7 to 21.6 with 8. From the first begun to the last
ended that is what the two take in turn, 24.8. Together they held 47 GB of the host's 60.

**The whole chain**, by the prover's own command, seconds from its start to its end:

| | Seconds |
| --- | --- |
| In turn, `CUDA` | 88.8, 89.0 |
| Two at once, `CUDA:0,CUDA:0`, the threads divided, 8 each | 104.7, 105.2 |
| Two at once, 16 threads each, as step 2 left it | 114.5, 115.3 |
| Three at once, the threads divided, 5 each | 102.1 |

**What the tables say.**

- **The threads are to be divided.** Every row of two or three at once is quicker with the
  threads divided than with every thread to each: by 5 to 6 parts in a hundred on the
  processor, 11 through the card with two, 15 with three, and 9 on the whole chain. On the
  rented machine of 14 threads it made no difference either way. Nowhere was it slower.
  **The rule chosen, and built**: the processes at work at once are each given an equal
  part of the machine's threads, one at least. Where the user has set `RAYON_NUM_THREADS`,
  that is what each process goes by and the prover sets nothing.
- **A shared card's memory is to be divided.** Two processes that each took the card for
  their own were slower than two that shared it, 16.4 seconds a proof against 14.4, and
  uneven. None failed.
- **On a card that does not hold the proofs, sharing it loses.** The room alone does most
  of it: one proof, by itself, with the room it has as one of two takes 10.1 seconds where
  5.7, its columns moved out three times as often. Two at once then take 12.8 each at best.
  On the rented card of 48 GB, which held four, two at once were 1.6 times the proofs.
- **On this processor two at once gain a tenth.** Eight cores are what there is. A machine
  with more may gain more, and this says nothing of one.
- **One proof with half the threads**: through the card it was quicker here, 5.25 seconds
  against 5.71, and on the processor slower by a tenth. Sixteen threads on eight cores are
  not sixteen cores.
- **Host memory is the other limit here.** Two of the chain's segments at once held up to
  47 GB through the card. On the processor the same two would want 50 GB, and were not
  tried together.

**What it says of two cards**, which is step 4's to measure: each process has a card of
its own, whole, so nothing of the room is lost; what is left is the processor's share.
Half the threads cost a proof nothing through this card and 7 to 18 parts in a hundred on
the rented machine. The estimate of 1.85 times the proofs for two cards stands, and is
still an estimate.

**What was built in this step.** The rule for threads, in the scheduler, with its tests:
the part each process is given for any number of places and proofs; that what the user set
is left alone and is read; that each process's command carries it. The handing out of
step 2 moved from the command into the scheduler with it, so that the whole of it is
tested with no prover: each proof once, the devices, the flag, what is said of a failure
and of what was never started.

**What was run on the finished source.**

| Where | Result |
| --- | --- |
| The library's tests and the devices' own through the 3080 named `CUDA:0`, release | 569 passed |
| Every test of the prover on the CPU's kernels, release | 631 passed |
| The default build, release and debug | 483 passed |
| Python, every test not marked slow, on the default build | 1,817 passed, 46 skipped |
| Python through the card, the three files of devices, backends and chains, with the slow tests | 36 passed |
| The iMac: the default build; the library's tests and the devices' own named `METAL:0` | 483 and 564 passed |

Lint passes for the three builds, and the verifier alone still builds. The kernels and the
proofs are as step 2's whole matrix left them: nothing of them changed.

**Each new condition was removed or changed in turn**, 14 of them, with the tests that moved
with the handing out: all 14 are caught by the scheduler's own tests, with no prover.

**Timing.** The chain in turn is what it was, 88.8 and 89.0 seconds where 87.2 to 91.0. Two
at once is 105 where 115 to 116.

**For [decision 5](#decisions-for-the-owner)**, more than one proof on a card, for users.
It is there now: a device named twice. It pays on a card that holds the proofs and loses
on one that does not, by a fifth here. *Recommended:* leave it as it is, done only when a
device is named twice, never unasked, and said in the documentation with both figures.
Nothing more would be built.

## Step 4, prepared: what to take and what to run

On 2027-01-01. Nothing is measured on two cards yet: this is what makes the measurement a
matter of an hour on a rented machine. `tools/card_run` takes a list of devices, and it was
tried here from end to end with this machine's one card named twice.

**The trial**, on this machine's 3080 named twice, `DEVICES=CUDA:0,CUDA:0`: packed,
unpacked somewhere else, built there from nothing, and every stage run. Its figures are
step 3's, which is what a trial is for:

| The chain with | Seconds | Proofs the run's own | Cards whose memory rose | The host's memory rose by |
| --- | --- | --- | --- | --- |
| `CUDA:0` | 89.1, and 88.6 and 91.6 in the first trial | 11 of 11 | One, by 8.5 GB | 19 GB |
| `CUDA:0,CUDA:0` | 105.9, and 105.3 and 105.7 | 11 of 11 | One, by 8.1 GB | 39 GB |
| `CPU` | 126.2 | 11 of 11 | None | 24 GB |

**It found two faults in what was written for this step, both mended**, each of which would
have cost rented time:

- the rule that no two devices use the same card took a card named twice for two devices,
  and failed a run that was right. The rule is a function of its own now, and was tried by
  itself on sixteen cases, right and wrong, here and with the Mac's older shell;
- two of the script's messages had an apostrophe where the shell does not take one, and
  the script did not parse at all.

The chain with no card is new here: 126 seconds on the CPU's kernels where the card takes
89.

### What the scripts do now

- **`pack.sh` packs a chain whole.** With every segment taken, the tar file also has the
  chain's commitment and the run's statement, public values and chain proof, so the
  prover's own command can prove the chain there. Nothing else of it changed.
- **`DEVICES=CUDA:0,CUDA:1 ./run.sh`** is the run for a machine with several cards. The
  list is as the prover reads one. The stages are then `check build packs tests chain
  collect`: the `measure` stage, one segment at a time three ways, was
  [the rented card's](DEVICE_COLUMNS.md#step-6-measured-a-card-that-holds-a-proof) and is
  left out unless asked for by name.
- **One pack for the cards**, compiled for the oldest of those named, which is decision 6.
- **The device's tests run on each device named**, each in processes of its own, before
  anything is timed. Run as `CUDA:1`, they are the first test that a second card opens and
  computes, bit for bit what the processor computes.
- **The `chain` stage** proves the chain by the prover's own command, each time from no
  proofs: with each device by itself, then with the list. `LISTS` names others, with spaces
  between: `CUDA:0,CUDA:0,CUDA:1,CUDA:1` is two proofs at once on each of two cards, and
  `CPU` no card. `CHAIN_ROUNDS` is how many times each, 2 unless said, and which goes first
  changes each round. One chain is proved first and not counted. Every proof, the chain's
  own among them, is held to the run's, byte for byte, and one that differs stops the run.
- **The summary** has, for each list, the seconds of each round, how many chains that is
  against one device by itself, which device proved how many segments, and what the host's
  memory rose by.

### How the second card is shown to be the one used

A process cannot tell one card from another of the same kind by anything it computes, so
this is watched from outside. While a chain is proved, `nvidia-smi` is asked four times a
second what memory each card has in use. A card has held something of a proof's if that
rose by 200 MiB or more. A chain's proofs raise it by gigabytes, 8 to 9 here, and a
desktop's own use moves it by tens of MiB. Then:

- a device by itself is to raise one card and no other;
- no two devices are to raise the same card;
- a list is to raise as many cards as it names devices.

Any of these failing fails the stage, after every chain has been timed. `nvidia-smi` numbers
the cards by their slots and the driver by its own order, which is the one in a device's
name, so the summary gives `nvidia-smi`'s numbers and the rule is only that they differ.

### Step 1's three conditions, which one card could not test

- **A process that has a card open refuses another.** The test of a device by its number
  now asks for the machine's other device too. Here the count refuses it, as before; on a
  machine with two cards it is the refusal itself that is tested.
- **The pack says which card it opened.** The same test already holds that to the number
  named, and is run there as `CUDA:1`.
- **The loader asks the driver for the card of the number.** The `chain` stage's watch is
  what catches that.

Each is to be removed in turn on the rented machine, by a script kept outside the
repository with the other alteration scripts, and what catches it run: two builds of one
test and one short run of the chain stage, some ten minutes.

### The machine

| | What | Why |
| --- | --- | --- |
| The cards | Two NVIDIA cards of 24 GB or more each, of one kind | A card of 24 GB holds every segment. Two A6000s on Lambda are $2.18 an hour, and one A6000 is the card every figure so far was measured on |
| The image | NVIDIA's driver and the CUDA toolkit | As for one card: tinygrad writes the kernels with NVRTC. Lambda's own image has both |
| Host memory | 64 GB or more | Two of the largest segments at once held 47 GB of this machine's 60 |
| Processor | What comes with the cards, and its threads written down | Each proof at work gets an equal part of them. The rented card's machine had 14 threads |
| Programs, network | As for one card | `run.sh check` says what is missing, and installs nothing |
| Disk | 25 GB | The tar file, its contents, two builds, two packs and a copy of the run |

### There

```text
tar -xf tinystark-card-run.tar && cd tinystark-card-run
DEVICES=CUDA:0,CUDA:1 \
  LISTS="CUDA:0 CUDA:1 CUDA:0,CUDA:1 CUDA:0,CUDA:0 CUDA:0,CUDA:0,CUDA:1,CUDA:1 CPU" \
  CHAIN_ROUNDS=3 ./run.sh
```

| What the lists are for | |
| --- | --- |
| `CUDA:0`, `CUDA:1` | The chain in turn on each card: the figure two cards are held against, and that each name is a card of its own |
| `CUDA:0,CUDA:1` | The step: two cards at once. The estimate is 1.85 times the chains |
| `CUDA:0,CUDA:0` | One card with two proofs at once, by the prover's command: it was 1.6 times the proofs by the harness |
| `CUDA:0,CUDA:0,CUDA:1,CUDA:1` | Two proofs at once on each of two cards: whether sharing and two cards add up, which is [decision 5](#decisions-for-the-owner)'s figure for a machine like this |
| `CPU` | The chain with no card, for what the cards are worth on this machine |

By this machine's timings a chain is a minute to a minute and a half, so the six lists
three times each are under half an hour, after some twenty minutes of building, packs and
tests. With the three alterations the whole is about an hour.

**What the step is done with:** the tests passing as `CUDA:1`; every proof of every chain
the run's own; each device a card of its own by the watch; the chain's seconds on one card
and on two; and the three alterations caught.

**The owner's part**, as for the rented card: renting the machine, its entry and key for
`ssh` on this one, and stopping it at the end. Nothing is installed there without asking.

## Step 4, measured: two cards

On 2027-01-01, on a rented machine: two NVIDIA RTX A6000 of 48 GB, an AMD EPYC-Rome
processor with 28 threads, 196 GB of memory, by the tar file packed from commit `4cb7132`
with nothing uncommitted. SmolLM2's chain of ten segments, one reply, under the draft
parameters, proved by the prover's own command each time from no proofs. The machine was
rented for 65 minutes.

**Every proof was the run's own, byte for byte**: 32 chains that count, 352 proofs, the
chain's own among them, whatever the list.

**The second card is a card of its own.** With `CUDA:0` the memory of one card rose by
17 GB and the other's by 4 MiB; with `CUDA:1` it was the other card, every round; with both
named, both rose. The device's tests passed on each card, run as `CUDA:0` and as `CUDA:1`:
79 on each.

**The chain's seconds**, each round and the middle one, and how many chains that is
against one card:

| The chain with | Proofs at once | Threads each | Seconds | The middle | Against one card | The host's memory rose by |
| --- | --- | --- | --- | --- | --- | --- |
| `CUDA:0` | 1 | 28 | 81.5, 79.8, 81.7 | 81.5 | 1.0 | 17 GB |
| `CUDA:1` | 1 | 28 | 81.3, 81.7, 81.1 | 81.3 | 1.0 | 17 GB |
| `CUDA:0,CUDA:1`, **two cards** | 2 | 14 | 49.0, 48.5, 49.3, 50.1, 49.4 | 49.3 | **1.65** | 17 GB |
| `CUDA:0,CUDA:0`, one card twice | 2 | 14 | 51.0, 51.7, 51.6 | 51.6 | 1.58 | 18 GB |
| `CUDA:0,CUDA:0,CUDA:1,CUDA:1` | 4 | 7 | 30.3, 31.1, 29.8, 30.5, 31.3 | 30.5 | **2.67** | 27 GB |
| Three times each card | 6 | 4 | 28.5, 28.6 | 28.6 | 2.85 | 37 GB |
| `CPU`, no card | 1 | 28 | 94.0, 96.2, 90.1 | 94.0 | 0.87 | 26 GB |
| `CPU,CPU` | 2 | 14 | 76.6, 77.8 | 77.2 | 1.06 | 42 GB |
| `CPU,CPU,CPU,CPU` | 4 | 7 | 64.1, 63.8 | 64.0 | 1.27 | 70 GB |

And with every thread given to each proof, `RAYON_NUM_THREADS=28`, in place of the rule's
equal parts: two cards 48.6 and 48.1 seconds, and two proofs on each of two cards 31.4 and
30.1. No different.

**What it says.**

- **Two cards are 1.65 times the chains, not the 1.85 estimated.** The chain takes 49
  seconds where it took 81.
- **A second card is worth little more than a second proof on the first.** One card with
  two proofs at once is 1.58 times. The plan read the rented card's figures as saying that
  most of what two at once lose is the card's, which a second card takes away. It is not:
  nearly all of it is the host's, which two cards share as two proofs on one card do. The
  plan's other reading was the right one: if the slowdown is all the processor's, 1.6
  times.
- **It is not the count of threads.** Every thread to each proof is no quicker and no
  slower than an equal part, here as on the rented card before. What of the host two proofs
  are in each other's way for was not measured: its memory, through which 3 to 6 GB go to a
  card and up to 13 GB of hashes come back for each proof, is one thing they share.
- **Sharing and two cards do add up**: two proofs on each of two cards are 2.67 times the
  chains, 30 seconds for a chain. A third on each adds little, 2.85 times, and the chain
  cannot be shorter than its longest proof.
- **The cards are worth more at once than in turn.** In turn, a card makes 94 seconds 81.
  Four at once, the processor by itself takes 64 and the two cards 30.
- **The processor handed out is not nothing**: four at once on the CPU's kernels are 1.47
  times the chains of one at a time, on 28 threads, for 70 GB of memory.

**Step 1's three conditions that one card could not test** were each removed in turn on
the rented machine, and all three are caught:

| Removed | Caught by |
| --- | --- |
| The refusal of a second card by a process that has one open | The test of a device by its number, run as `CUDA:0`: "a process with CUDA:0 open opened CUDA:1" |
| That the pack says which card it opened, and not always 0 | The same test, run as `CUDA:1`: the pack said 0 |
| That the loader asks the driver for the card of the number, and not always the first | The chain stage's watch: "with CUDA:1 the cards whose memory rose are: 0" |

The source was put back and the prover built from it again before anything else was timed.

**What was not measured.** A machine with more than two cards, or with cards of two kinds.
Which part of the host two proofs at once share to their cost. Each list two to five
rounds, on one model and one rented machine. A card newer than `sm_86` has still not run a
pack.

**For [decision 5](#decisions-for-the-owner)**, more than one proof on a card, for users.
On this machine it is the larger part of the gain: two cards named once each are 1.65 times
the chains, and named twice each 2.67. On the 10 GB card it loses a fifth. *Recommended*,
as after step 3 and with more reason to write it down: it stays what it is, a device named
twice and never done unasked, and the documentation says that a card which holds two of
the model's proofs is worth naming twice, with both figures.

## Laya on the two cards

On 2027-01-01, on the same rented machine as step 4, at the owner's asking: Laya's decision
model at 512 tokens, every way the prover has. One inference, a yes-or-no question of 95
tokens through the padded model, which is a chain of 31 segments and so 32 proofs with the
chain's own. Proved by the prover's own command, each time from no proofs, under the draft
parameters, by the prover of commit `4cb7132`.

**Every way made the same 32 proofs, byte for byte**, nine chains in all, held to the first,
which the verifier accepts.

| The chain with | Proofs at once | Seconds | Against the SIMD backend | Against one card | A card's memory rose by | The host's memory rose by |
| --- | --- | --- | --- | --- | --- | --- |
| The SIMD backend, the processor | 1 | 578.5 | 1.0 | | | 30 GB |
| The tinygrad backend's CPU kernels | 1 | 643.9 | 0.90 | | | 30 GB |
| One card, `CUDA:0` | 1 | 452.7, 452.0 | 1.28 | 1.0 | 20 GB | 12 to 14 GB |
| Two cards, `CUDA:0,CUDA:1` | 2 | 276.9, 268.8 | 2.12 | **1.66** | 20 GB each | 20 to 21 GB |
| Two cards, each named twice | 4 | 172.6, 172.1 | **3.36** | 2.62 | 40 GB each | 46 to 49 GB |
| The SIMD backend, two at once, `CPU,CPU` | 2 | 476.5 | 1.21 | | | 56 GB |

Where a way has two rounds, its figure is the middle of them. The others have one.

- **Two cards are 1.66 times one card**, which is SmolLM2's 1.65 again, on a model of three
  times the segments and five times the seconds.
- **Two proofs at once on each of two cards are 3.36 times the SIMD backend**: under three
  minutes for a proof that takes the processor under ten.
- **One card by itself is 1.28 times the SIMD backend.** Most of what the cards gain here
  is in proofs made side by side, and the processor by itself gains less from that: two at
  once on the SIMD backend are 1.21 times one, where two cards are 1.66 times one card.
- **Two of this model's proofs fit a card of 48 GB, and a third would not.** A card's
  memory rose by 20 GB with one proof on it and 40 GB with two.
- **The CPU's kernels are a tenth slower than the SIMD backend**, as they have been.
- **The host's memory is less through a card**: 12 to 14 GB in turn where the processor's
  ways take 30, since the columns are the card's.

**What it is not.** One question, one or two rounds, one machine. The model's own inference
is not what is timed: the chain was run there in 56 seconds, writing 20 GB of witnesses,
and that is apart from every figure above. The chain was set up anew there, in 57 seconds:
the one kept on the development machine was set up by the arithmetizer of before,
`tinystark-air/m26`, which this prover refuses. Nothing of the repository changed for this
measurement, and its two scripts are kept outside it with the results.

## Decisions for the owner

The owner approved the plan on 2026-12-31 with what is recommended in each: 1, 2, 3 and 6
as recommended; 4, the tuple, with the line that builds it in the documentation; 5, decided
after step 3; 7, the rental for step 4, when step 3 is done. Decision 5 was made on
2027-01-01, after step 4.

1. **The unit is a proof, not a column.** *Recommended.* Segments and runs are handed out
   whole. Spreading one proof's columns over cards is
   [not this plan](#what-this-plan-is-not).
2. **A process for each proof, not threads in one process.** *Recommended.* It is what was
   measured, it leaves the loader's one device for a process alone, and a process's memory
   is the system's again when it ends. Threads in one process would mean several devices
   open at once in the prover, which touches everything built to keep columns on a card.
3. **The handing out is the prover's, not Python's.** *Recommended.* The command line and
   Python then both have it, and the rule for skipping a proof that is there stays in one
   place. The other way is some fifty lines of Python that start the prover once for each
   segment, and a command-line user has nothing.
4. **How "every card" is said.** The owner's aim is every card a machine has. tinygrad has
   no name for that, and `"CUDA"` means the first card there. Three ways:
   - *Recommended:* the tuple, with the line that builds it written in the documentation:
     `tuple(f"CUDA:{i}" for i in range(Device["CUDA"].count()))`, as tinygrad's examples do.
     Nothing is invented.
   - A name of tinystark's own for every card, on the command line, where no such line can
     be written. It would be a name tinygrad has not got.
   - `"CUDA"` meaning every card when a chain is proved. Not recommended: it is not what
     tinygrad means by it, and a machine's second card would be taken without being named.
5. **More than one proof on a card, for users.** *Recommended: decide after step 3.* It
   gave 1.6 times the proofs on the rented card. On a card that does not hold two proofs it
   may give nothing. The tests use it either way.
   **Decided by the owner on 2027-01-01, as recommended after steps 3 and 4:** it stays
   what it is, done only when a device is named twice and never unasked, and
   [the documentation](TINYGRAD_BACKEND.md) says that a card which holds two of a model's
   proofs is worth naming twice, with the figures of both machines. Nothing was built.
6. **Cards of different kinds in one machine share one pack, compiled for the oldest.**
   *Recommended.* Every card loads it, by the rule the loader has today. A pack for each
   kind, each with the sizes that suit it, is a later change if anyone has such a machine.
   No machine with two kinds has been run, and none is planned.
7. **The rental for step 4.** Two A6000s on Lambda are $2.18 an hour, and the run is an
   hour or two. Without it the second card is untested, and the plan's gain is unmeasured.
   (Rented on 2027-01-01, for 65 minutes.)

## Risks and things not known

- **The processor may be the limit.** Every proof's part on the host takes every thread it
  is given, and two proofs at once share them. Two cards may give well under twice the
  proofs. Step 3 measures the processor's share on this machine, and step 4 the whole.
  (The host is the limit: 1.65 times for two cards, by step 4.)
- **Host memory adds up.** The argmax segment keeps 14 GB of host memory through a card
  that holds it, and on a card too small for it, as here, 16. Four such at once is a large
  machine's.
- **What was measured was one model on one rented machine**, two rounds, with the proofs
  sharing a card. None of it is two cards.
- **A card's context has a cost of its own** in the card's memory for each process. It was
  not measured apart.
- **The copies share the host's memory too.** A proof sends 3 to 6 GB to its card and
  fetches up to 13 GB of hashes back. Two at once do that over the same memory.
- **Process output interleaves.** What each proof prints is kept apart and given in order,
  or the log of a chain is unreadable.
- **This machine's rule has been one long run at a time**, for its own sake. Steps 2 and 3
  run two, on small models and for minutes.
- **Stwo moves.** Nothing here touches its surface, which is the reason for decision 2.

## What this plan is not

- **One proof spread over several cards.** A tree's leaf hashes one row of every column of
  a commitment, so the columns must come together on one card or be copied between cards,
  and the part of a proof that is the host's gains nothing from a second card. It would be
  its own plan, after this one says what the host's share is.
- Proofs on several machines.
- A second GPU on a Mac. The Metal loader is for the one an Apple-silicon Mac has.
- A change to what is proved, to any constraint, to the commitment, to a file format or to
  the verifier.
- A claim about speed before it is measured.
