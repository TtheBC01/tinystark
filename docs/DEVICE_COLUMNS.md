# Columns that live on the card

Step 9 of [the tinygrad backend's plan](TINYGRAD_BACKEND.md), which that plan left as "its own
plan". This is it.

Status on 2026-12-26: **approved by the owner, with decision 6 changed to a measured one.
[Step 1 is measured](#step-1-measured), and on the owner's word
[step 2](#step-2-built-the-backends-own-column),
[step 3](#step-3-built-a-commitment-without-a-round-trip),
[step 4](#step-4-built-what-follows-a-commitment-on-the-card) and
[step 5](#step-5-built-a-tables-constraints-and-its-lookup-columns-on-the-card) are built:
a commitment's columns are interpolated, extended and hashed on the card and left there; a
column at a point, FRI's quotient and FRI's folds are made from them there; and a table's
constraints are evaluated there and its lookup fractions made there. Step 6, a card that
holds a proof, was [measured on a rented machine](#step-6-measured-a-card-that-holds-a-proof)
on 2026-12-31 and built nothing. Every step of this plan is done.**

## The short version

- **What step 8 left.** The prover launches tinygrad's kernels on a CUDA card, and every kernel
  is right there. A proof is no faster, because every column is sent to the card and fetched
  back for each operation, and the copies take as long as the CPU takes to do the work.
- **What this step does.** A column stays on the card from the moment it is first needed there
  until something on the host reads it. A commitment becomes: send the trace once, interpolate,
  extend, hash, and fetch the hashes. The evaluations, which are four times the trace, never
  come back.
- **What it costs.** The backend needs a column type of its own. Until step 2 its columns were
  the SIMD backend's, in host memory, and that is what made every earlier step small. This is
  the largest change to the backend since step 1.
- **What it may gain.** Not known. [The reading](TINYGRAD_BACKEND.md#a-reading-on-this-machines-card)
  measured a commitment 4.5 to 5.8 times faster with nothing sent or returned, and each
  operation 4 to 30 times faster on the card. How much of a whole proof that reaches depends
  on what is left on the host, which step 1 below measures before anything is built.
- **What it gained on this machine**, measured as steps 3 to 5 were built: a proof of
  SmolLM2's three segments takes 15.5, 6.0 and 13.8 seconds through the card, against 18.1,
  9.7 and 21.8 on the CPU's kernels, on a card too small for any of them.
- **What a card that holds a proof gains**, measured at step 6 on a rented card of 48 GB:
  SmolLM2's whole chain of ten segments takes 63 seconds through the card, against 95 on
  the SIMD backend and 110 on the CPU's kernels of the same machine, every proof the same
  bytes. A proof there keeps a third to two thirds of the host memory it keeps on the
  processor.
- **This machine's card holds none of SmolLM2's three measured segments whole**, and a card of
  24 GB holds all three, with the hashes on the host: measured at step 1. The estimate this
  was first written with had the smallest fitting, and was wrong.

## What is known

**Stwo's own code reads a column on the host in few places.** Read in its source, 2.3.0:

| Where | What it reads | How much |
| --- | --- | --- |
| Opening a tree at the queries | a column's value at each queried row, and the hashes beside the path | tens of rows of each column |
| FRI's last layer | the whole layer | a few values |
| A line's interpolation, at the end of FRI | the whole line | a few values |
| The proof of work, the channel | hashes and field values | a few |

Everything else goes through the backend's operations, which are ours. So a column that is
only on the card is asked for by Stwo a value at a time, at the queries, and nowhere in bulk.

**Stwo keeps the evaluations and drops the coefficients.** A committed tree holds each
polynomial's evaluations on the larger domain for the rest of the proof. The coefficients are
kept only if asked, and this prover does not ask: a column's value at a point outside the
domain is a sum over the evaluations.

**What a proof holds.** Measured at [step 1](#step-1-measured), which has the table. The
evaluations of the three trees are 15.3, 10.4 and 5.6 GB for the three segments, and the most a
proof holds in columns is 16.9, 10.6 and 8.8 GB: the composition, FRI and the weights of a
point are large where a table is tall. The hashes are another 6.4, 0.8 and 12.9 GB.

**What tinygrad can write for a card**, probed at the pin with no card opened:

| | As one kernel that reads each value once |
| --- | --- |
| A row-at-a-time operation over a whole column | Yes: step 8's kernels, launched block after block at places in a column |
| A smaller column lifted to a larger one | Yes: a reshape and an expand |
| A sum in blocks, and then of the blocks | Yes, as two kernels: what the reading found |
| A gather by a buffer of indices | **No.** Two kernels, and not a read for each value |
| A running sum over a column, as tinygrad's own `cumsum` | **No.** Three kernels at 2^16 rows |
| A neighbouring row's values, written as the moves they are | **Yes**, found at step 1: turn the bits of the index round, roll each half, turn them back |
| A running sum, a layer at a time | **Yes**, found at step 1: each value plus the one `2^k` before it, for each `k` |

What a constraint needs from a neighbouring row and what the lookup argument's running sum
needs can both be written. Neither has been run on a card yet.

## The design

### A column of the backend's own

A column is a length and where its values are: **in host memory, on the card, or both.**

- **An operation with a kernel for the card** reads its columns on the card, sending any that
  are not there, and leaves its result on the card alone.
- **A read on the host** fetches: one value for a read of one value, the column for a read of
  the column, which is then in both places.
- **A write on the host** makes the card's copy stale, and it is dropped.
- **On the CPU, with no device named**, a column is always in host memory, and the backend
  does what it does today.

Stwo asks a backend for a column type with a handful of methods: make one, read a value, write
a value, copy to the host, split in two. Those are the fetches above. Nothing in Stwo needs
changing, and nothing reaches past those methods.

**What goes.** The backend's columns stop being the SIMD backend's type, so the views that
hand a borrowed column to the SIMD backend's code go with them. The operations still left to
the SIMD backend take a column that is in host memory, fetched first if it was not: adding
columns, the powers of a challenge, bit reversal, the proof of work.

### Memory

A card has a budget, which is its free memory less a margin. When a column is to be put on the
card and the budget is spent, **the columns used longest ago are moved to the host** until it
fits: fetched if the host has no copy, and freed. A proof larger than the card then runs, more
slowly, and a proof that fits never moves anything.

- **Hashes are fetched when a tree is built**, and live on the host, to begin with: nothing on
  the card reads them again, they take a gigabyte of the card for a large tree, and Stwo reads
  them at the queries. The fetch is timed at step 3, and they stay on the card instead if it
  shows in a proof.
- **Twiddles** are sent once for a domain and kept for the proof.
- **Columns below 2^16 values** stay on the host. A launch for one costs more than the CPU's
  kernels, and they are a small part of a proof.

### Kernels

Step 8's kernels are for blocks of 2^16 and 2^20 rows, and are launched at a place in a
column: a column on the card needs no kernel of its own size. New ones:

- **The sums**, in two stages: a column at a point outside its domain, and the lookup
  argument's sum.
- **A tree's upper layers**, reading the layer below on the card.
- **The lifts**: a smaller column's values repeated to a larger one's rows, for the leaves and
  for the quotients.
- **Copies on the card**, from a column to the block a constraint's kernel reads. These are the
  driver's, not kernels.

## Steps

Each ends with its tests passing and a report, and none starts without the owner's word.

| # | Step | Done when |
| --- | --- | --- |
| 1 | **Measure before building.** What a proof holds at its peak, by logging what the backend allocates. Where a proof's time goes that no kernel does: building traces, gathering entries. Whether tinygrad can write a neighbouring row's gather and a running sum for a card. **[Measured](#step-1-measured)** | A table of bytes for the three segments, a figure for the time that would stay on the host, and an answer for each of the two kernels. **The owner decides whether to go on** |
| 2 | **The backend's own column**, in host memory alone. The column type, the conversions, the prover's own code that builds columns. **[Built](#step-2-built-the-backends-own-column)** | Every Rust and Python test passes, proofs are byte for byte the SIMD backend's, and a proof takes what it takes today |
| 3 | **A commitment without a round trip.** Columns on the card, the budget and the moving out. Interpolate, extend and hash from columns on the card; fetch the hashes. **[Built](#step-3-built-a-commitment-without-a-round-trip)** | Whole proofs identical, with the budget unlimited and with it too small for anything. Timed |
| 4 | **FRI and the quotients** from columns on the card, and a column at a point by the sums' kernels, with the point's weights made on the card: step 1 found them to be the host's largest part. **[Built](#step-4-built-what-follows-a-commitment-on-the-card)** | Whole proofs identical. Timed |
| 5 | **The constraints and the lookup columns** from columns on the card. **[Built](#step-5-built-a-tables-constraints-and-its-lookup-columns-on-the-card)** | Whole proofs identical. Timed |
| 6 | **A card that holds a proof.** The three segments on a rented machine, and the whole chain. **[Prepared](#step-6-prepared-what-to-take-and-what-to-run)**, and **[measured](#step-6-measured-a-card-that-holds-a-proof)** | The timings, and what is still on the host |

**The decision at step 1.** If most of what is left of a proof is the host's own work, a card
cannot make the proof much faster whatever lives on it, and the step says so before the column
type is touched.

### Tests

- **The same tests, three ways**: no device; a card with the budget unlimited; a card with a
  budget so small that every column is moved out at once. Proofs are the same bytes in all.
- **The column type against the SIMD backend's**, method by method, on the host alone: these
  run without a card.
- **A changed kernel must fail a test**, and so must a stale copy: an alteration that reads the
  card's copy after a write on the host.
- **No card in continuous integration**, as now.

## Step 1, measured

On 2026-12-25. Nothing was built, and nothing in the repository's code was changed: the
measurements are from a copy of the prover outside the repository, with a clock inside its
kernels, and a harness that counts what is allocated. SmolLM2's three segments under the draft
parameters, on the tinygrad backend's CPU kernels, 16 threads.

**In one line.** As things are, a card that held a whole proof would take over a half to two
thirds of it. The other third to a half is the prover's own work on the host, which no kernel
does today, and most of that is in two places that were not expected. A proof would be some
two to four times faster by estimate, and nearer two unless the host's part moves too.

### What a proof holds

The most held at one time, in allocations of 256 kB and more, in GB:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| The tallest column | 2^22 rows | 2^19 | 2^23 |
| **Columns, at the most** | **16.9** | **10.6** | **8.8** |
| of which the model's own tree, held before a proof is begun | 3.9 | 2.2 | 1.6 |
| **Hashes, at the most** | **6.4** | **0.8** | **12.9** |
| of which the model's own tree | 1.1 | 0.1 | 2.1 |
| Fits this machine's card, 10 GB with about 9 free | no | no | no: no room to work in |
| Fits a card of 16 GB, hashes on the host | no | yes | yes |
| Fits a card of 24 GB, hashes on the host | yes | yes | yes |
| Fits a card of 24 GB, hashes on the card | no, 23.3 | yes | no, 21.7 with nothing to spare |

- **A tree's hashes are 64 bytes a leaf**, whatever the tree holds. A tall tree of few columns
  has more bytes of hashes than of columns: the argmax segment's trees have 2^25 leaves, and
  five of them are 12.9 GB.
- **So the hashes do not belong on the card**, which is what decision 6 began with, and
  **fetching them is not small**: 5.4 GB of a proof for the first segment and 10.7 for the
  argmax, 0.6 and 1.2 seconds at the measured rate. Step 3 measures it.
- **On this machine every SmolLM2 segment moves columns out.** The test models fit whole.

### Where a proof's time goes

Seconds of a proof, and for the parts that are partly kernels, the kernels' share of the CPU
time spent in the part:

| | The embedding and four blocks | A middle segment | The argmax | On a card |
| --- | ---: | ---: | ---: | --- |
| Committing the three trees: interpolate, extend, hash | 4.3 | 2.7 | 3.5 | All of it: these are kernels' drivers |
| FRI: quotients, folds, the layers' trees | 1.3 | 0.3 | 1.6 | All of it |
| **Columns at a point outside the domain** | **5.9**, 68% | **2.4**, 86% | **6.8**, 32% | The sums. The point's weights are the SIMD backend's |
| The lookup columns | 3.0, 45% | 1.7, 55% | 4.7, 40% | The fractions. The entries are gathered on the host |
| The constraints | 2.0, 49% | 1.3, 55% | 1.1, 40% | The kernels. The values are gathered on the host |
| The host alone: building columns, the proof of work, the queries, giving memory back | 2.3 | 1.6 | 2.6 | None |
| **A proof** | **18.9** | **9.9** | **20.3** | |

The clocks make a proof about a tenth slower than it is.

- **The kernels' own drivers are a quarter to a third of a proof.** That part a card takes
  whole, and it is what steps 3 and 4 move.
- **Evaluating columns at a point is the largest part of every proof**, and was not looked at
  before. A seventh to two thirds of its CPU time is outside the kernels. The weights of each
  point are made there, by the SIMD backend's code, which the backend still leaves them to;
  what else is there was not separated.
- **The argmax segment's lookup columns take 4.7 seconds on two threads' worth of work.** The
  likely cause, not confirmed, is that each table is given an equal share of the threads, and
  this segment has one table far taller than the rest. That is the prover's own code, and a
  card does not help it.
- **What would stay on the host**, of a proof of 18.9, 9.9 and 20.3 seconds: 2.3, 1.6 and 2.6
  if the host's share of the three mixed parts moves to the card as well, and 6.8, 3.3 and
  10.7 if only the kernels' share does. To either, add the copies, a third of a second to send
  the traces and up to 1.2 to fetch the hashes, and the card's own time for what it took over.

### The two kernels

Both can be written, by rendering for CUDA with no card opened. Neither has been launched.

- **A neighbouring row's values** are one kernel that reads a value or two for each it
  writes, at 2^16, 2^20 and 2^24 values. It is the moves the index is made of: the bits turned
  round, each half rolled, the bits turned back. Run on the CPU, it gives Stwo's own index at
  2^5, 2^6 and 2^9 values for four offsets.
- **A running sum** is a kernel for each layer, each value plus the one `2^k` before it: 22
  launches for 2^22 rows. Run on the CPU, it is the sum of every value up to each.

So decision 5's other way, the host doing these, is not needed as far as is known.

### What it says

- **The plan stands, with its gain smaller than hoped unless the host's part moves.** Moving
  the columns takes a proof to about half. Getting to a quarter needs the weights of a point,
  the lookup entries and the constraints' values on the card too, which steps 4 and 5 now say.
- **Two of the host's parts can be made faster with no card at all**: the weights of a point,
  and the one-thread table. They would speed a proof on the CPU today, on every backend, and
  they raise what a card can reach.
- **This machine's card cannot show the gain on SmolLM2.** It can hold the test models, and
  that is enough to build and to hold every step to the proof library.

## Step 2, built: the backend's own column

On 2026-12-26. The tinygrad backend's columns of the base field are now a type of its own,
`DeviceColumn`, in place of the SIMD backend's. It is in host memory alone: no column is on a
card, and nothing a card does is changed. No change to what is proved, to a file a proof or a
commitment is made of, or to the verifier: the proofs are the same bytes, and take the same
time.

**What a column is now.** A `DeviceColumn` holds a column in host memory as the SIMD backend
holds one. Everything that reads or writes it goes through three doors: borrow it on the host,
borrow it to write, or take it to the host for good. Those are the three places where a column
on a card will be fetched, and where its copy there will be let go. Stwo's own code reaches a
column through the handful of methods it asks of any column type, and each is the SIMD
backend's own for the column in host memory.

**What went.** The backend used to hand a value to the SIMD backend by reading its own types
as that backend's: ten pairs of types that were the same bytes only because the columns were
the same type. They are gone, all but the twiddles, which are the same type in both backends
still. An operation left to the SIMD backend is now handed its values one of three ways:

| The SIMD backend takes the value | How it is handed over |
| --- | --- |
| For good | Taken apart and put together again around the column, which is moved. Nothing is copied |
| To read | Lent: a value of the SIMD backend's is made around the same memory and never dropped, so the memory is freed once, by its owner |
| To write | The columns are taken out, handed over, and put back when the SIMD backend returns, or does not |

**The constraints of a table with no kernels** were the one hard place. The constraint
framework's code for the SIMD backend takes that backend's accumulator, which keeps its powers
of the random coefficient to itself. It is now handed a new accumulator made to give the
table the same powers, holding the same column:

- The powers a table is given are powers of one coefficient, one after another. From them the
  coefficient and how many came before are found again, and a new accumulator is made from
  those.
- What the new accumulator will give out is compared with what the table was given before it
  is used, and a difference stops the proof.
- The column for the table's domain is moved into the new accumulator and back, so the
  framework's code adds to what the tables before left there, by its own arithmetic. That is
  what keeps the bytes the same: a sum made another way can hold a zero as P where the SIMD
  backend holds 0.

**The prover's side was small**, which was this plan's second risk. The prover builds its
columns in host memory as it always has, and hands each to the backend in one place,
`ProverBackend::column`, which moves it. The lookup columns are now the backend's own columns
as they are made, where they were made as the SIMD backend's and handed back.

### What was checked

| What was compared | Result |
| --- | --- |
| SmolLM2's three segments: the backend before the step and after, the SIMD backend, through the card, and the proofs on disk from before the backend was begun | The same bytes |
| Every Rust test with every proof made on the backend, optimized and with debug checks | 569 pass, 15 of them new |
| The same through this machine's card, with every operation's kernels, optimized and with debug checks | 569 pass |
| The same through the card with kernels of one size | 558 pass |
| Every Rust test on the default build, optimized and with debug checks | 472 pass, as before |
| The light Python suite with every proof made on the backend | 1,824 pass |
| The Python tests of the kernels, the backends and the devices, the slow ones too, with this machine's card | 87 pass |
| The light Python suite on the default build | 1,807 pass; the tests that need the backend or a card skip themselves there |

The new tests hold the column to the SIMD backend's method by method, each way of handing a
value over, each operation still left to the SIMD backend against that backend's result, and
tables with no kernels among one that has them in one accumulator: with powers before theirs,
with one constraint alone, too small for the SIMD backend's vectors, and sharing a column with
the table the kernels do.

**Each new piece made wrong in turn.** 45 alterations in copies of the prover: 44 fail a
test, one of them by a double free that stops the test program. One changes nothing and is
not counted: it reorders the lookup columns of a table of fewer than 16 rows or with no
entries, and the prover makes no such table with a column to reorder.

### What a proof takes

Seconds for one proof of each segment, 16 threads, the backend's CPU kernels, the program
built before the step and the one built after run in turn, three times each:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| Before the step | 17.4, 17.1, 17.8 | 9.4, 8.9, 9.4 | 18.9, 18.8, 18.4 |
| After | 16.9, 16.9, 16.9 | 9.5, 8.8, 9.7 | 18.4, 19.1, 19.0 |
| After, the SIMD backend | 17.8, 17.8 | 8.9, 9.0 | 20.3, 20.2 |
| After, through the card with its default kernels | 16.6, 16.5 | 9.2, 9.0 | 18.0, 18.1 |

The same, within what two runs of one program differ by.

### What is not done

- **The weights of a point are still the SIMD backend's column**, and the hashes a vector on
  the host. The weights move at step 4, where they are made on the card; the hashes are on the
  host by decision 6.
- **A table left to the SIMD backend is lent every column of the proof**, where it reads only
  its own. That costs nothing while lending is free. It is to be only the table's own when
  lending a column can mean fetching it.
- **Two of the three doors are not yet doing anything.** Nothing can be stale until a column
  is on a card, so the test the plan asks for, of a copy read after a write on the host, is
  step 3's.

## Step 3, built: a commitment without a round trip

On 2026-12-26. A commitment's columns are interpolated, extended and hashed on the card and
left there. What comes back is the tree's hashes. No change to what is proved, to a file a
proof or a commitment is made of, or to the verifier: the proofs are the same bytes.

**In one line.** The commitment alone is two to three and a half times faster on the card than
on the CPU's kernels, for columns of 2^17 values and more. A whole proof of SmolLM2 on this
machine is a seventh faster for the segment with the tallest trees, a twentieth slower for
the middle one, and a fifth slower for the first: everything after the commitment still reads
each column on the host, which fetches it, and no segment fits this card, so columns are
moved out as well. That is what steps 4 and 5, and a larger card, move.

### What a column is now

A `DeviceColumn` is in host memory, on the card, or both, and the three doors of step 2 now do
what they were made for:

| The host | What happens |
| --- | --- |
| Reads the column | It is fetched, once, and is then in both places |
| Reads one value | One value is fetched, and the column stays where it is |
| Writes | The card's copy is let go before the host's is handed out |
| Takes the column for good | It is fetched if need be, and the card's copy is let go |

A column made to be written has no memory until it is asked for, and none of the host's ever
if the card makes it: the buffers the proof library hands an extension are of that kind.

A layer of a tree's hashes is a type of its own too, `HashColumn`: its hashes in host memory,
always, and on the card as well for the moment between two layers being made.

### The card's memory

- **A budget.** The card's columns may take what was free when the card was opened less
  2 GB, which is left for a launch's buffers and a tree's hashes on their way out.
  `TINYSTARK_DEVICE_MEMORY` says another number of bytes. `0` keeps nothing on the card past
  the operation that made it, which is step 8's behaviour.
- **Moving out.** When a column is to be kept and the budget is spent, the columns used longest
  ago are moved out until it fits: fetched, if the host has no copy, and their memory given
  back. Room is made before a column is made, so the columns never hold more than the budget
  unless one operation's own do.
- **A column in use stays.** A driver asks where a column is when it comes to it, and the
  column is not moved out while the driver holds the answer.
- **A full card.** If the card itself refuses memory, whatever the budget says, the same
  columns are moved out until it gives some.
- **What is counted**: how many columns were kept, moved out, fetched whole and read a value at
  a time, the most they held, and the bytes and seconds of hashes fetched.

### What is done on the card

| Operation | Read | Left on the card | Fetched |
| --- | --- | --- | --- |
| Interpolate | The trace, sent once | The coefficients | Nothing |
| Extend | The coefficients, where they are | The evaluations | Nothing |
| Hash the leaves | The evaluations, where they are | The leaves' hashes, for one call | The leaves' hashes |
| Hash a layer | The layer below, where it is | The layer, for one call | The layer |

- **Coefficients are on the card in their natural order**, which is how a kernel reads them.
  The host keeps those of more than 2^16 terms with its vectors transposed, as the SIMD backend
  does, and a fetch puts them in that order.
- **A column in host memory is hashed as before**: sent a launch's rows at a time. A tree may
  have columns in both places.
- **Twiddles are sent for each call**, not kept for a proof: they are tens of megabytes for
  the largest domain, and a call is a whole tree's columns.

**Two kernels are new**, both written by tinygrad and both a card's alone:

- **A lift**: a column's rows as the rows of a column so many times larger, for the leaves of
  a tree whose columns are of several sizes. It does no arithmetic: a reshape and an expand.
- **The hashing of a layer from the one below**: the compression it already wrote, reading a
  row's sixteen words from one buffer in place of sixteen.

A pack without them still works: a column is then lifted in host memory and sent, and a layer
is sent to be hashed.

**A card's pack by default** now has the FFT's layers for columns of 2^16 to 2^24 values and
what hashes a tree at 2^16 and 2^20 rows: 441 kernels where it had 225. It was the FFT of 2^20
values and more.

### What was checked

| What was compared | Result |
| --- | --- |
| SmolLM2's three segments: before the step and after, on the CPU's kernels and through the card, the SIMD backend, the card with no room, and the proofs on disk | The same bytes |
| Every Rust test with every proof made through the card, with room for every column, optimized and with debug checks | 580 pass |
| The same with room for none, optimized and with debug checks | 580 pass |
| The same through the card with kernels of one size | 567 pass |
| Every Rust test on the backend's CPU kernels, optimized and with debug checks | 580 pass, 11 of them new |
| Every Rust test on the default build, optimized and with debug checks | 472 pass, as before |
| The Python tests of the kernels, the backends and the devices, the slow ones too, with this machine's card | 87 pass |
| The light Python suite with every proof made on the backend | 1,824 pass |
| The light Python suite on the default build | 1,807 pass |

The new tests hold a commitment to the SIMD backend's, hash for hash and value for value:

- for trees of several shapes, with room for every column, for about a third of them, and for
  none;
- with what was fetched counted: hashes, and nothing else;
- with every lift the pack has run against the proof library's own lifting;
- with a pack that lacks the lifts, the hashing of a layer, both, or the compression;
- with a column written on the host and then hashed and interpolated again, which is the test
  the plan asked for of a copy gone stale, and the same for a layer of hashes;
- and with a card that says it has no memory left.

**Each new piece made wrong in turn.** 79 alterations in copies of the prover, five
of them in what tinygrad writes. Of the first 77, 68 failed a test as the tests stood. The
other 9 found tests that were missing, among them a column moved out while it was being read,
a value read from coefficients in the card's order, and a budget made smaller with columns on
the card. With those tests written, and run again on the code as it now is, all 79 fail one.

**What the timings found that the tests could not.** The first timing of whole proofs showed
the CPU's kernels, with no card, two to four seconds slower than before the step on the two
segments with the most hashes. The rewritten hashing driver copied every tree's hashes once
more than the old one did, 12.9 GB of them for the argmax segment. The values were right, so
no test saw it. The hashes are written where they stay again, and the times below are from
after that.

### What a commitment takes

Seconds for the tree alone, from the trace to the root: 2^24 values of trace in columns of one
size, committed on four times as many, the best of three. Nothing of a column is read back.

| Columns | The SIMD backend | The CPU's kernels | The card | The card against the CPU's kernels |
| --- | ---: | ---: | ---: | --- |
| 4,096 of 2^12 | 0.069 | 0.134 | 0.643 | 4.8 times slower |
| 1,024 of 2^14 | 0.058 | 0.082 | 0.191 | 2.3 times slower |
| 512 of 2^15 | 0.059 | 0.085 | 0.110 | 1.3 times slower |
| 256 of 2^16 | 0.063 | 0.093 | 0.068 | 1.4 times faster |
| 128 of 2^17 | 0.078 | 0.103 | 0.048 | 2.1 |
| 64 of 2^18 | 0.104 | 0.131 | 0.046 | 2.8 |
| 16 of 2^20 | 0.209 | 0.296 | 0.086 | 3.4 |
| 4 of 2^22 | 0.568 | 0.932 | 0.257 | 3.6 |

- **2^16 values is where the card draws level**, as the plan guessed, and is where a card's
  pack now begins. Below it the launches for a column cost more than the CPU's kernels.
- **What is sent is the trace**, 64 MB here, and the twiddles.

### The hashes' fetch, which decision 6 asked to have timed

The hashes come back at about 9 GB a second from memory that is not pinned.

| Columns | Hashes fetched | Seconds | Of the card's commitment |
| --- | ---: | ---: | ---: |
| 256 of 2^16 | 16 MB | 0.002 | 3% |
| 16 of 2^20 | 256 MB | 0.030 | 35% |
| 4 of 2^22 | 1,024 MB | 0.114 | 44% |

- **It shows where a tree is tall and has few columns.** A tree's hashes are 64 bytes a leaf
  whatever it holds, so four columns of 2^22 values have more bytes of hashes than of trace.
- **In a whole proof of SmolLM2** the hashes fetched are 6.4, 0.8 and 12.9 GB for the three
  segments, and take 0.68, 0.09 and 1.36 seconds: a twenty-fifth, a hundredth and a
  thirteenth of the proof as it is today.
- **Leaving them on the card costs the card's memory**, which step 1 found to be the scarcer
  thing: 12.9 GB for the argmax segment, which with its columns is 21.7 GB of a 24 GB card.
  So they are fetched, as decision 6 began, and the owner may say otherwise.

### What a proof takes

Seconds for one proof of each segment, 16 threads. The program built before the step and the
one built after were run in turn, three times each on the CPU's kernels and through the card,
twice on the SIMD backend and with no room.

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| The CPU's kernels, before the step | 16.8, 17.1, 16.9 | 9.1, 9.1, 9.2 | 20.5, 21.5, 20.6 |
| The CPU's kernels, after | 17.1, 16.9, 17.6 | 9.0, 9.6, 9.0 | 21.6, 22.4, 22.5 |
| The SIMD backend, after | 17.7, 17.8 | 8.9, 8.8 | 24.0, 21.4 |
| Through the card, before: the FFT of 2^20 values and more, columns in host memory | 16.4, 17.1, 16.9 | 8.9, 9.0, 9.1 | 21.4, 20.1, 19.9 |
| **Through the card, after: its columns left there** | **20.7, 20.5, 20.8** | **9.8, 9.5, 9.6** | **17.9, 17.9, 17.8** |
| Through the card with no room | 23.8, 23.6 | 12.7, 12.6 | 21.1, 23.8 |

- **On the CPU's kernels a proof takes what it took.** The argmax segment reads a second
  slower after than before in the table, and the proof library's own parts are equal in both.
  Run again with the order turned round, four times each, it is 20.8 seconds after and 21.0
  before: that segment's lookup columns, which are the host's work, move by more than a second
  from one run to the next.
- **The argmax segment is 3 seconds faster through the card**, a seventh. Its trees are tall
  and have few columns, so its commitments are mostly hashing, and little is fetched back.
- **The first segment is 3.6 seconds slower**, a fifth, and the middle one half a second. Their
  trees are wide. What the card saves on the commitment, the fetching back costs again and
  more.

What the card was sent and gave back in one proof, with the room this card has, 7.3 GB:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| Columns left on the card | 6,830 | 4,088 | 674 |
| Of them moved out for want of room | 3,080 | 924 | 32 |
| Fetched whole for the host to read | 1,254 | 1,126 | 343 |
| Sent, GB | 7.4 | 3.0 | 3.3 |
| Fetched, GB | 23.6 | 11.0 | 20.3 |
| of which hashes, GB | 6.4 | 0.8 | 12.9 |
| Seconds in copies to the card, and from it | 1.2, 3.4 | 0.5, 1.3 | 0.8, 2.8 |

Where a proof's seconds went, the CPU's kernels and then the card:

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| The main trace's columns and commitment | 1.8, 1.3 | 1.3, 0.8 | 1.6, 1.2 |
| The lookup columns and their commitment | 6.1, 8.5 | 3.8, 3.5 | 9.3, 5.3 |
| The proof library's own part | 9.1, 10.9 | 3.8, 5.5 | 10.7, 11.3 |

- **The commitments are quicker on the card in every segment**, as the table of a commitment
  alone says they should be.
- **The loss is after them.** The proof library's part is where each column is first read on
  the host, and fetched: 1.6 to 1.8 seconds more for the two wide segments.
- **And in moving out.** The first segment's columns are more than twice the room, so while
  its lookup columns are committed, 3,080 older columns are fetched to make room for them.
- **On a card that held a proof nothing would be moved out**, and the fetching back is what
  steps 4 and 5 are for. Neither has been measured.

**So a card's default pack is now a wager on those steps.** As it stands, naming a card makes
one of these three segments faster and one slower than before the step, on a card too small
for any of them. Whether a card's pack should be this one before steps 4 and 5 are built, or
the one it was, is the owner's to say: see the decisions.

### What is not done

- **Everything after the commitment reads on the host.** A column's value at a point, the
  constraints and FRI's quotients each read a column whole, and the first to do so fetches it.
  Steps 4 and 5.
- **A tree's own columns are all held while it is hashed.** If one tree's columns and its
  hashes together are more than the card has, and nothing else is there to move out, the
  proof stops with the card's refusal in place of moving a column out. The 2 GB left free are
  for this; a tree of 2^26 leaves needs 3.
- **Twiddles are sent for each call**, and pinned memory is not used for any copy.
- **Reads of one value from the card are a test's so far.** In a proof every column is in host
  memory by the time the trees are opened.
- **One card, one process.** Two provers on one card each think the free memory is theirs.

## Step 4, built: what follows a commitment, on the card

On 2026-12-26. Once its trees are committed, a proof evaluates every column at a point or two,
makes FRI's quotient from them, and folds it layer after layer. Those are now done on the
card, from the columns where they lie, and what each makes is left there. No change to what
is proved, to a file a proof or a commitment is made of, or to the verifier: the proofs are
the same bytes.

**In one line.** Through the card a proof of SmolLM2 takes 18.5, 8.7 and 13.5 seconds for the
three segments, where at step 3 it took 21.9, 10.0 and 18.7: nearly a sixth, an eighth and
over a quarter less. Evaluating every column at a point, the largest part of a proof, is 2.2 to 14
times faster. Against the CPU's kernels the card is now two fifths faster for the segment
with the tallest trees and a tenth faster for the middle one, and still a twenty-fifth slower
for the first, whose columns are more than twice what this card holds. On the CPU's kernels
a proof takes what it took.

### What is done on the card

| Operation | Read | Left on the card | Fetched |
| --- | --- | --- | --- |
| A point's weights for a domain | The domain's points, sent once | The weights | Nothing |
| A column at a point | The column and the weights, where they are | Nothing | The sum's parts: four words for each 256 rows |
| A sample point's numerators | The first coset of each column, where it is | The sums | Nothing |
| A smaller sum lifted and added to a larger | Both, where they are | The sum | Nothing |
| The quotient | The sums and the domain's points | The quotient, on the first coset and then, by the FFT's kernels, on the whole domain | Nothing |
| A fold of FRI | The line, or the quotient, where it is | The line it folds into | Nothing |
| A layer's tree | The line, as at step 3 | Nothing | The hashes |
| The queries | One value at a time, of each column that is on the card alone | | A value |

- **A column that is in host memory is sent**, for the call alone. That is a column moved out
  for want of room, and one too small for the card's kernels.
- **A point's weights are a column type of their own**, `WeightColumn`: the one column of the
  extension field the proof library asks a backend for. In host memory it is the SIMD
  backend's. On the card it is the weights as the card made them, and the host has them only
  if it asks. Weights written on the host let the card's go, as a column's do.
- **A domain's points are made once**, by the proof library's own walk of the domain, sent to
  the card and kept for as long as weights made from them are. FRI's quotient is made at the
  first quarter of the largest domain's.
- **The sum of a column is finished by the CPU's kernel.** The card sums each 256 rows; the
  parts come back, 64 kB for 2^20 rows, and the CPU's kernel for a sum of rows adds them up.
- **Below 2^16 rows everything is as it was**: the CPU's kernels, on columns in host memory.
  FRI's lines are folded on the card down to 2^16 values, and from there on the host.

**Two kernels are new**, both written by tinygrad and both a card's alone:

- **A point's weights**: at each row, a scale times `(1 + h.x) / h.y`, where `h` is the point
  less the row's point of the domain, and the scale's sign turns at every other row. It is
  the proof library's formula for its SIMD backend, with the inverse the lookup argument's
  kernels already had.
- **A sum in parts**: a column times the weights, summed over each 256 rows.

The kernels for the numerators, the quotient and the folds are the ones a card's pack was
already written with for tests. A lift of a column's rows is step 3's. Copies from what a
launch wrote to its place in each of a column's four coordinates are the driver's, on the
card.

**A card's pack by default** now has these too, for 2^16 and 2^20 rows a launch: 457 kernels
where it had 441. A pack without them still works: what it lacks is done by the CPU's
kernels, as before.

### What was checked

| What was compared | Result |
| --- | --- |
| SmolLM2's three segments: before the step and after, on the CPU's kernels and through the card, the SIMD backend, the card with no room, and the proofs on disk | The same bytes |
| The proof library's own opening of a commitment, with every column sampled, on the SIMD backend and through the card, with room for every column, for a third and for none | The same proof |
| Every Rust test with every proof made through the card, with room for every column, optimized and with debug checks | 588 pass |
| The same with room for none, optimized and with debug checks | 588 pass |
| The same through the card with kernels of one size | 573 pass |
| Every Rust test on the backend's CPU kernels, optimized and with debug checks | 588 pass, 8 of them new |
| Every Rust test on the default build, optimized and with debug checks | 472 pass, as before |
| The Python tests of the kernels, the backends and the devices, the slow ones too, with this machine's card | 87 pass |
| The light Python suite with every proof made on the backend | 1,824 pass |
| The light Python suite on the default build | 1,807 pass |

The new tests hold what follows a commitment to the SIMD backend's values, word for word:

- **A point's weights**, each as the SIMD backend's value, for domains of one launch's rows
  and of several; a column summed with them where it is, and one sent; the weights read on
  the host, and written there, after which the card's are not used again: the plan's test of
  a stale copy, for the new column type.
- **The numerators, the lifted sum, the quotient and both folds**, each from columns that are
  on the card, with what was fetched counted: nothing, not one word, until the values are
  asked for.
- **Each driver against the CPU's kernels** from columns of which some are on the card and
  some are sent, for one launch and for several, and by a pack without the card's lifts.
- **A whole opening** by the proof library's own code, with what came back counted: the
  hashes, the sums' parts and the values at the queries, and no column.
- **Room**: each result has room made for it before it is kept, and with no room nothing
  stays on the card past the call that made it.
- **A pack that says something else of the two new kernels is refused**, 18 ways, and so is
  either in a pack for the CPU.

**Each new piece made wrong in turn.** 93 alterations in copies of the prover, eleven of them
in what tinygrad writes. Of the first 92, 90 failed a test as the tests stood. One did not:
weights the card had let go were sent back to it for every column, with every value right,
and no test counted what was sent. It does now. One was a fault that tinygrad could not
write as one kernel, and two others were put in its place. All three fail a test. The 90
were not run again after that: what changed since is one check in a test, and comments.

**What the first full run found.** Step 3's test of a card with no memory left failed in
every run through the card, with the new drivers beside it: no column was moved out. Other
tests on the same card could upset it two ways, by the buffers they gave back and by the
columns they let go, and which it was was not found out. The test was at fault, not the
card's handling of a full card: it now says the card is full each time it asks, while it
holds the card, and it passes in every run.

**A fault found by running it.** The first quotient made on the card stopped with the
driver's "misaligned address". A kernel may read several words of a small buffer at once,
and the sample points' constants were ten words apart. They are sixteen apart now.

### What a proof takes

Seconds for one proof of each segment, 16 threads. The program built before the step and the
one built after were run in turn, three times each on the CPU's kernels and through the card,
twice on the SIMD backend and with no room. Before the step is step 3 as it was left: the
commitment on the card, and everything after it on the host.

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| The CPU's kernels, before the step | 18.1, 18.0, 18.0 | 9.4, 10.3, 10.0 | 21.9, 21.0, 23.2 |
| The CPU's kernels, after | 17.9, 18.0, 17.6 | 9.5, 9.6, 9.9 | 23.7, 23.3, 23.2 |
| The SIMD backend, after | 18.8, 18.4 | 9.4, 9.3 | 22.9, 24.1 |
| Through the card, before | 21.8, 22.0, 21.9 | 10.0, 9.9, 10.0 | 18.7, 18.9, 18.6 |
| **Through the card, after** | **18.5, 18.5, 18.4** | **8.7, 8.7, 8.6** | **13.6, 13.4, 13.6** |
| Through the card with no room | 23.4, 23.6 | 13.2, 13.5 | 20.4, 19.9 |

- **Compare within this table.** The programs step 3 timed took 0.3 to 1.2 seconds more
  today than in its table, on the CPU and through the card alike.
- **On the CPU's kernels a proof takes what it took.** The argmax segment reads over a second
  slower after than before. Run again with the order turned round, four times each, it is
  21.7 seconds after and 22.4 before: whichever of the two runs second is the slower, and all
  of it is in making the lookup columns, which this step does not touch. The proof library's
  own part is 10.8 to 11.3 seconds in all sixteen runs.
- **With no room two of the three are a third slower than on the CPU's kernels.** Everything
  is then sent for each call and fetched after it, and weights the card cannot keep are
  fetched to be summed with on the host. The argmax segment is a tenth faster even so.

Where the proof library's own part went, in seconds: through the card before the step, then
after it, and on the CPU's kernels.

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| Every column at a point | 5.5, **2.0**, 5.3 | 2.3, **1.0**, 2.3 | 5.7, **0.4**, 5.7 |
| FRI's quotient | 0.5, **0.6**, 0.6 | 0.2, **0.2**, 0.2 | 0.4, **0.3**, 0.6 |
| FRI's folds and its layers' trees | 0.7, **0.7**, 0.6 | 0.1, **0.1**, 0.1 | 1.3, **1.1**, 1.0 |
| The constraints, which are step 5's | 4.3, **4.3**, 2.5 | 2.8, **2.9**, 1.4 | 3.1, **3.1**, 2.0 |
| The proof library's part in all | 11.8, **8.4**, 9.5 | 5.6, **4.4**, 4.1 | 12.1, **6.4**, 10.9 |

- **A column at a point is where the step is.** The argmax segment's columns are few and
  tall and nearly all are on the card: 5.7 seconds became 0.4. The first segment's are many,
  and about half of what was left on the card was moved out again, so each of those is sent
  to be summed: 5.5 became 2.0.
- **FRI itself was small and stays small.** Its quotient and its folds are within a tenth of
  a second of what they were: its time is the layers' trees, whose hashes are fetched.
- **The constraints are now the largest part through the card**, and are 1.2 to 1.8 seconds
  slower there than on the CPU, because the first read of each column fetches it. That is
  what step 5 is for.

What the card was sent and gave back in one proof, with the room this card has, 7.2 GB. In
brackets, the same at step 3.

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| Columns left on the card | 6,982 | 4,228 | 766 |
| Of them moved out for want of room | 3,353 | 927 | 277 |
| Fetched whole for the host to read | 1,234 | 1,115 | 335 |
| Values read one at a time, at the queries | 8,352 | 5,568 | 9,280 |
| Sent, GB | 20.9 (7.4) | 9.0 (3.0) | 4.4 (3.3) |
| Fetched, GB | 23.7 (23.6) | 11.1 (11.0) | 19.9 (20.3) |
| Seconds in copies to the card, and from it | 2.8, 4.1 | 1.2, 1.7 | 1.0, 2.6 |

- **Nothing more is fetched than at step 3**, and the columns the constraints read are still
  all of it but the hashes.
- **Much more is sent**, on a card too small: 13.5 GB more for the first segment. A column
  that was moved out is sent again to be summed with a point's weights, and a quarter of it
  again for the numerators. On a card that held the proof none of that would be sent. That
  has not been measured.

### What is not done

- **The constraints and the lookup columns read on the host**, and the first of them to read
  a column fetches it whole: step 5. Until then every column of the model's trees comes back
  once, and only the composition's columns and FRI's stay on the card to the end.
- **A card too small for a proof sends its moved-out columns again**, once to be summed and
  once, a quarter of each, for the numerators. On this machine that is 1.6 seconds of the
  first segment's 18.5, 0.7 of the middle one's 8.7 and 0.2 of the argmax's 13.5.
- **The CPU's kernels have no kernel for a point's weights.** With no card they are the SIMD
  backend's, as before: step 1 found them to be a large part of the host's time, and a kernel
  for the CPU would speed a proof on every machine. That is not this plan's.
- **Twiddles are sent for each fold**, as for each commitment, and no copy uses pinned memory.
- **Values at the queries are read from the card one at a time**: 5,568 to 9,280 of them in a
  proof. What they take was not separated from the rest; if it shows on a card that holds a
  proof, the queried rows are fetched together.
- **One card, one process**, as at step 3.

## Step 5, built: a table's constraints and its lookup columns, on the card

On 2026-12-26. A table's constraints are evaluated on the card from its columns where they
lie, and its lookup columns' fractions are made there and left for the commitment that
follows. With that, no column of a proof's trees is fetched for the host to read: a column
is opened at the queries by a few values read together. No change to what is proved, to a
file a proof or a commitment is made of, or to the verifier: the proofs are the same bytes.

**In one line.** Through the card a proof of SmolLM2 takes 15.5, 6.0 and 13.8 seconds for the
three segments, where at step 4 it took 18.6, 8.7 and 14.4: a sixth and three tenths less for
the two wide segments, and for the argmax a difference inside its own spread from run to
run. All three are now faster through the card than on the CPU's kernels, by a seventh,
nearly two fifths and over a third, on a card that holds none of them whole. Evaluating the
constraints is three to five and a half times faster than it was through the card. On the
CPU's kernels a proof takes what it took.

### What is done on the card

| Operation | Read | Left on the card | Fetched |
| --- | --- | --- | --- |
| A table's constraints | The first half of each of its columns, where it is; the accumulator's column | The accumulator's column | Nothing |
| A column's values at a neighbouring row | The column | The column moved a row on or back, for the table alone | Nothing |
| A table's lookup fractions | The entries' columns, sent once for the table | Every column of fractions | Nothing |
| The last lookup column's sum and running sum | The column, fetched | Nothing: it is the host's from then on | The column |
| A column at the queries | Its queried rows, sixteen to a launch | Nothing | Those values |

- **A constraint's kernel is the one the CPU has**, launched on 2^16 rows. It reads its
  values gathered into one buffer with each row's coefficient after them, as before. On the
  card the gathering is copies from each column, and the coefficient is a fill: both are the
  driver's, and nothing is computed outside a kernel.
- **A value from the row before or after** is of the column moved there whole, once for the
  table, by a kernel of the card's own.
- **The accumulator's column stays on the card** from one table to the next, and through
  the lifting and the interpolation that end the composition polynomial, which step 4
  already did there.
- **The lookup columns' two sums are still the CPU's kernels'.** The fractions of every
  column of a table are made on the card in one call. The last column is then fetched, summed
  and made its own running sum on the host, as before, and is sent again to be committed.
  The plan had the running sum on the card as a kernel for each layer; it is not built: see
  below.
- **The queries.** A proof's queries ask every column of one size for the same rows. The
  first column asked is read a value at a time, which is how the rows are learnt; each one
  after it has them read together, a launch for each sixteen and one copy back.
- **Below 2^16 rows a table is as it was**: the CPU's kernels, its columns in host memory.

**Two kernels are new**, both written by tinygrad, both a card's alone, and neither does any
arithmetic:

- **Neighbouring rows**: a column's values each from the row a step on. It is the moves the
  proof library's index for it is made of: the index's bits turned round, each half of the
  domain rolled, one forwards and one backwards, and the bits turned back.
- **A pick**: sixteen values, each from a place of its own. tinygrad writes one kernel for
  up to sixteen buffers and two for thirty-two.

**A card's pack by default** now has a model's constraint kernels too, of 2^16 rows a launch,
the fractions for 2^16 and 2^20 rows, the neighbouring rows for every size of table and the
pick: for SmolLM2, 590 kernels where it had 457, written in about five minutes where it took
two. A pack without any of these still works: what it lacks is the CPU's kernels' to do.

### What was checked

| What was compared | Result |
| --- | --- |
| SmolLM2's three segments: before the step and after, on the CPU's kernels and through the card, the SIMD backend, the card with no room, and the proofs on disk | The same bytes |
| Every Rust test with every proof made through the card, with room for every column, optimized and with debug checks | 595 pass |
| The same with room for none, optimized and with debug checks | 595 pass |
| The same through the card with kernels of one size | 576 pass |
| Every Rust test on the backend's CPU kernels, optimized and with debug checks | 595 pass, 7 of them new |
| Every Rust test on the default build, optimized and with debug checks | 472 pass, as before |
| The Python tests of the kernels, the backends and the devices, the slow ones too, with this machine's card | 87 pass |
| The light Python suite with every proof made on the backend | 1,824 pass |
| The light Python suite on the default build | 1,807 pass |

The prover's own tests make whole proofs of small models and refuse every altered one. Run
through the card with kernels for tables of 32 rows and more, they are the test of this
step that matters most: the same proofs, and the same refusals. The new tests are of what
those cannot say:

- **That the card did it.** A proof's tables are counted: those whose constraints the card
  evaluated, and those whose lookup columns it made.
- **The constraints' driver against the CPU's kernels**, word for word: columns on the card
  and columns sent, one column read at a row, the row before and the row after, a table of
  one launch's rows and of several, a launch whose rows are of both cosets, and a second
  table added to what the first left on the card.
- **The lookup columns' driver against the CPU's kernels**: entries of every kind, a column
  two entries read, a table with an odd entry left over; and through the backend, that every
  column but the last is on the card alone and the last alone was fetched.
- **The queries**: a tree of forty columns opened at thirty rows gives the SIMD backend's
  values, with the launches and the bytes that came back counted: the first column a value
  at a time, the rest together, and no column fetched. Opened again at other rows it gives
  those.
- **Room**: a second table's lookup columns are not on the card with the first's when there
  is room for one.
- **A pack that says something else of the two new kernels is refused**, 16 ways, and so is
  either in a pack for the CPU; a pack without them, or without the fractions, still opens,
  and the card is then not given what it has no kernel for.

**Each new piece made wrong in turn.** 52 alterations in copies of the prover, five of them
in what tinygrad writes. Of the first 51, 48 failed a test as the tests stood. Of the other
three:

- **One found a check that was missing.** A table smaller than a launch was said to be the
  card's, and no pack the tests have presents such a table. A test asks it directly now.
- **One the run had passed over.** Reversing the order of the words a pick reads left the
  kernel's image the same and changed only its manifest, and the run compared images alone.
  Run, it fails two tests.
- **One changes nothing that can be seen.** The kernel for two entries, given one entry and
  no sign for the second, makes the same column as the kernel for one. Its opposite was put
  in its place, the kernel for one given two, and fails a test.

So all 51 that change anything fail a test. The 48 were not run again after the one check
was added.

**What the first full run found.** One of this step's own tests failed with no room on the
card: it took a column it had just sent to be on the card still. The test was at fault, and
says now what it expects with no room.

### What a proof takes

Seconds for one proof of each segment, 16 threads. The program built before the step and the
one built after were run in turn, three times each on the CPU's kernels and through the card,
twice on the SIMD backend and with no room. Before the step is step 4 as it was left.

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| The CPU's kernels, before the step | 18.2, 17.9, 18.3 | 9.9, 9.9, 10.0 | 24.0, 21.6, 22.3 |
| The CPU's kernels, after | 18.1, 18.0, 18.2 | 9.5, 10.1, 9.5 | 22.2, 20.8, 22.3 |
| The SIMD backend, after | 18.8, 19.0 | 9.6, 9.6 | 23.4, 22.9 |
| Through the card, before | 18.6, 18.6, 18.7 | 8.8, 8.7, 8.7 | 14.3, 15.2, 13.6 |
| **Through the card, after** | **15.5, 15.5, 15.4** | **5.9, 6.0, 6.0** | **14.9, 12.9, 13.6** |
| Through the card with no room | 24.5, 24.8 | 13.6, 13.5 | 19.6, 21.2 |

- **On the CPU's kernels a proof takes what it took.** Nothing of the CPU's path was
  changed but a table's lookup columns being given to the kernels as a list.
- **The argmax segment's three runs are two seconds apart, before and after.** What moves is
  its lookup phase, which is mostly the prover's own code on the host. Its part that this
  step changed is steady: see the next table.

Where a proof's seconds went: through the card before the step, then after it, and on the
CPU's kernels.

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| The main trace's columns and commitment | 1.4, **1.4**, 1.9 | 0.8, **0.8**, 1.4 | 1.3, **1.2**, 1.7 |
| The lookup columns and their commitment | 8.9, **8.5**, 6.5 | 3.5, **2.9**, 4.0 | 7.4, **7.0**, 8.3 |
| The proof library's part | 8.3, **5.6**, 9.6 | 4.3, **2.3**, 4.2 | 6.5, **4.7**, 10.8 |
| of which the constraints | 3.7, **1.2**, 1.9 | 2.8, **0.7**, 1.4 | 2.2, **0.4**, 1.0 |
| of which every column at a point | 2.0, **2.2**, 5.3 | 1.0, **1.0**, 2.4 | 0.4, **0.7**, 5.6 |

- **The constraints are where the step is**: 3.7, 2.8 and 2.2 seconds became 1.2, 0.7 and
  0.4, where the CPU's kernels take 1.9, 1.4 and 1.0. Before, each column was fetched for
  them.
- **The lookup phase gained half a second.** The fractions are made on the card, and their
  columns need not be sent to be committed. Most of the phase is not kernels.
- **The first segment's lookup phase is still slower through the card than on the CPU**, 8.5
  seconds against 6.5: its columns are more than twice the room, and committing the lookup
  columns moves 3,255 older columns out, each fetched as it goes.
- **A column at a point is a little slower for the argmax**, 0.7 seconds where it was 0.4.
  It was not looked into. Its columns were in host memory as well before this step, and are
  on the card alone now, so one that is moved out is fetched and sent where it was only sent.

What the card was sent and gave back in one proof, with the room this card has, 7.2 GB. In
brackets, the same at step 4.

| | The embedding and four blocks | A middle segment | The argmax |
| --- | ---: | ---: | ---: |
| Columns left on the card | 9,026 | 5,396 | 802 |
| Of them moved out for want of room | 3,255 | 928 | 299 |
| Fetched whole for the host to read | 352 (1,233) | 192 (1,114) | 20 (335) |
| Values read at the queries | 138,040 | 133,864 | 13,340 |
| Sent, GB | 26.0 (20.9) | 11.6 (9.0) | 4.8 (4.4) |
| Fetched, GB | 18.6 (23.7) | 5.6 (11.1) | 15.4 (19.9) |
| of which hashes, GB | 6.4 | 0.8 | 12.9 |
| Seconds in copies to the card, and from it | 3.9, 3.7 | 1.7, 1.2 | 0.9, 2.1 |

- **What is fetched whole is now the last lookup column of each table**, four coordinates
  each, and nothing of a tree's own columns.
- **What is still fetched beyond the hashes is 12.1, 4.8 and 2.5 GB.** A column moved out
  for want of room is fetched unless the host has it, and since this step the host has none:
  that is likely most of it, and it was not separated from the last lookup columns and the
  composition's coefficients. On a card that held the proof nothing would be moved out. That
  is step 6, [measured since](#step-6-measured-a-card-that-holds-a-proof): nothing was.
- **More is sent**: the lookup entries' columns, the accumulator's zeros, and moved-out
  columns sent again for the constraints.

### What is not done

- **The last lookup column's running sum is the CPU's**, and so that column makes a round
  trip: fetched, summed and sent again. Step 1 found that tinygrad can write the running sum
  for a card as a kernel for each layer. It was left because it is small where it was
  measured: the tallest table, of 2^23 rows, has its two sums made in 0.95 seconds on the
  four threads the prover gives it, and the card makes all its fractions in 0.07.
- **What the host builds is the largest part left.** A table's lookup entries are gathered
  by the prover's own code, in host memory, and the traces are built there. The argmax
  segment's lookup phase is 7 of its 13.8 seconds, and its one tall table's kernels are one
  of the 7: the rest is the commitment and the prover's own code, which were not separated.
  No step of this plan moves that, and it is not the backend's.
- **A card too small for a proof sends its moved-out columns again**, as at step 4, and now
  for the constraints as well.
- **The entries' columns are sent for each table.** With the accumulator's zeros and the
  columns sent again, 5.2, 2.6 and 0.4 GB more is sent in a proof than at step 4. An entry
  owns its column, so a column that two entries read is sent twice.
- **A table whose constraints read a row two or more away, or are evaluated on more than
  twice its rows, is the CPU's kernels'**, with its columns fetched. No table of the
  prover's does either.
- **The first column of each size is opened a value at a time**, 116 reads of 6 microseconds
  each for a size: that is how its rows are learnt.
- **The accumulator's column is sent as zeros** for the first table of each size, because
  the proof library makes it in host memory.
- **One card, one process**, as before.

## Step 6, prepared: what to take and what to run

On 2026-12-27. Nothing is measured yet: this is the two scripts that make the measurement a
matter of an hour on a rented machine, and what that machine has to be. They were tried here
from end to end, on this machine's card, with one segment: packed, unpacked somewhere else,
built there from nothing, and run. The trial's figures for that segment are the ones step 5
measured, 13.6 seconds through the card and 21.8 on the CPU's kernels, and its summary says,
rightly, that this card did not hold the segment.

**The trial found three faults in the scripts, all mended**, each of which would have cost
rented time:

- the check for the driver's library and for NVRTC used a program that is not on every
  user's path, and said both were missing. It loads them now, as the prover does;
- a variable of the script's was named `PYTHON`, which tinygrad reads as a setting of its own
  and failed on;
- the harness in the bundle was built without the repository's flags for the processor, so
  the SIMD backend took 31 seconds where it takes 22, and the CPU's kernels were slower too.
  The proofs were right; the comparison would have flattered the card. The bundle carries the
  flags now, and the build refuses to go on without them.

### Here, before renting

- **`tools/card_run/pack.sh [OUT.tar]`** packs one tar file: the repository as it stands,
  the timing harness, the ten segments of SmolLM2 with a run's witnesses and proofs, and the
  model's constraint structures. About 3 GB. Nothing has to be committed or pushed for it:
  it takes every tracked file and every new one that is not ignored, and writes beside them
  the commit they are on, how many files differ from it, and a hash of what was packed.
- **Commit first if the measurement is to name its code by a commit.** Otherwise it names
  the hash of what was packed.
- **The harness is not in the repository.** It is a crate of 150 lines kept in
  `~/.cache/tinystark/profile` on this machine, and `pack.sh` takes it from there. It names
  the `tracing` crate, which the prover has only by way of the proof library: moving it into
  the repository is a named dependency of a tool, and waits on the owner's word.

### The machine

| | What | Why |
| --- | --- | --- |
| The card | One NVIDIA card of 24 GB or more | Step 1 measured: 24 GB holds all three segments with the hashes on the host, 16 GB holds two. The prover uses the machine's first card |
| The image | NVIDIA's driver and the CUDA toolkit, an image named "devel" | tinygrad writes a card's kernels with NVRTC, which is the toolkit's. A "runtime" image may lack it |
| Host memory | 64 GB | This machine has 60, and every proof here ran in it. Less was not tried |
| Processor | As many cores as can be had cheaply | The CPU's kernels are the comparison, and what is left of a proof on the host is the processor's. Its name and thread count are written down with the results |
| Programs | `rustup`, a C compiler, and `uv` or a Python of 3.12 to 3.14 | `run.sh check` says which is missing, and installs nothing |
| The network | Reaches crates.io, PyPI and GitHub | The build fetches the pinned nightly, the crates in the lock file, and tinygrad at the repository's pin |
| Disk | 20 GB | The tar file, its contents, two builds and two packs |

### There

```text
tar -xf tinystark-card-run.tar && cd tinystark-card-run
./run.sh
```

It runs six stages in turn and stops at the first that fails. Any stage can be run again by
name, `./run.sh measure collect`.

| Stage | What it does | Here, with one segment |
| --- | --- | --- |
| `check` | Writes down the machine, and says what it lacks | Seconds |
| `build` | The Python environment from the lock file, and the harness | Under a minute, with every crate already fetched; some minutes on a new machine |
| `packs` | A card's pack for the model, written for that card, and the pack of the prover's own tests | 4 and 3 minutes |
| `tests` | The prover's tests of a card, on that card, before anything is timed | 2 minutes |
| `measure` | Each segment through the card three times, on the CPU's kernels twice and on the SIMD backend once, in turn; every proof compared with the run's own, byte for byte | 4 minutes for seven proofs |
| `collect` | `results/summary.txt`, `results/rows.jsonl`, and `results.tar.gz` to bring back | Seconds |

- **The tests come before the timings on purpose.** A pack is compiled for the card of the
  machine that writes it, and only this machine's card has run one. If a test of the card
  fails there, nothing is timed and the log says which.
- **A proof that is not the run's own, byte for byte, stops the run.**
- **Ten segments and seven proofs of each** is some twenty minutes of proofs by this
  machine's timings. `SEGMENTS="000 004 009"` times the three that were measured here, and
  `ROUNDS`, `CPU_ROUNDS` and `SIMD_ROUNDS` say how many of each.

- **Since 2026-12-31 the two scripts take a device and a model that is not a chain**, for
  [the measurement on a Mac](METAL_ONE_MEMORY.md#step-56-what-a-mac-gains). `DEVICE` names
  the device to `run.sh`: `CUDA`, which it is unless said, or `METAL`, which it is on macOS.
  `MODEL`, `RUN` and `PROOF` name a model that is one directory to `pack.sh`, which packs
  it as a chain of one segment. Which way goes first now changes each round. For a card
  and SmolLM2 the commands above are as they were, and the scripts were tried here again
  from end to end, on the 3080.

### What comes back, and what it answers

`results/summary.txt` has, for each segment: the seconds of every proof each way and the
middle one; the chain, as the middle runs added up; the most memory a proof held; where a
proof's seconds went each of the three ways; what the device held, was sent and gave back;
and which operations the device's pack has no kernel for, which are the host's. It says in
a line whether the device held every segment, which is whether any column was moved out.

That answers what the plan asks of this step, the timings and what is still on the host,
and what earlier steps left open:

- what a proof takes with nothing moved out and nothing sent twice, which on this machine is
  seconds of each proof ([step 4](#step-4-built-what-follows-a-commitment-on-the-card),
  [step 5](#step-5-built-a-tables-constraints-and-its-lookup-columns-on-the-card));
- whether a card of 24 GB holds what step 1 said it would;
- what the fetch of the hashes is on another machine's memory;
- how much of a proof is then the prover's own code on the host, which no kernel does.

### Not known until it is run

- **Whether a pack is written and loaded for a newer card.** The kernels are compiled for the
  card's own capability by its own toolkit's NVRTC. One card and one toolkit have done it.
- **How the driver's copies and launches cost there.** Every figure for them is this
  machine's.
- **Whether more than a 3080's room changes what is worth doing.** The pack's sizes, the 2 GB
  left free and the launch sizes were all chosen here.

## Step 6, measured: a card that holds a proof

On 2026-12-31, on a machine rented from Lambda for about an hour and a half: one NVIDIA RTX
A6000 of 48 GB, an AMD EPYC (Rome) of 14 threads, 98 GB of memory, Ubuntu 24.04 with
Lambda's own stack, driver 580.105.08. The code is commit `c01e68a`, packed with nothing
uncommitted, and the two scripts above ran as written: `./run.sh`, all ten segments, 32
minutes from the check to the summary. Nothing was built for this step.

- **Every proof is the run's own, byte for byte**: 60 of 60, thirty of them through the
  card and thirty by the SIMD backend and the CPU's kernels of a machine that had never
  made one.
- **The card held every segment.** No column was moved out for want of room, in any of the
  ten.
- **The prover's own tests of a card pass on it**, 76 of them, before anything was timed.

### What a proof takes

Seconds for one proof, the middle run of three through the card, of two on the CPU's
kernels, and the SIMD backend's one, the three ways taking turns:

| Segment | Through the card | The CPU's kernels | The SIMD backend |
| --- | --- | --- | --- |
| 000, the first | 9.84 | 15.69 | 16.24 |
| 001 | 4.64 | 9.11 | 7.14 |
| 002 | 5.61 | 8.75 | 7.39 |
| 003 | 4.85 | 9.00 | 7.23 |
| 004 | 4.81 | 8.52 | 6.91 |
| 005 | 4.74 | 9.29 | 7.67 |
| 006 | 4.91 | 9.48 | 7.39 |
| 007 | 4.70 | 8.95 | 7.05 |
| 008 | 3.97 | 5.69 | 4.86 |
| 009, the argmax | 15.36 | 25.36 | 22.65 |
| **The chain** | **63.4** | **109.8** | **94.5** |

- **The chain through the card takes two thirds of what the quicker way on the processor
  takes**, 63 seconds against 95, and each segment between 0.62 and 0.82 of it.
- **The three runs of a segment through the card agree to within half a second.**
- **On that machine the SIMD backend is quicker than the CPU's kernels** for nine segments
  of ten, where on this machine the two are level or the kernels lead. The difference is
  in making the lookup columns, 4.0 seconds against 2.5 for a middle segment. It was not
  looked into.

### What holding the proof gains

The same packed code proved three segments on this machine the same evening, whose card of
10 GB holds none of them. The two machines' processors differ, so each card is set against
the quicker way on its own processor:

| Segment | | This machine, 3080 | Rented, A6000 |
| --- | --- | --- | --- |
| 000 | Through the card, seconds | 14.79 | 9.84 |
| | The quicker way on the processor | 17.25 | 15.69 |
| | The card's share of that | 0.86 | 0.63 |
| | Columns moved out; GB sent | 3,176; 25.7 | none; 5.9 |
| | Host memory the proof held, GB | 21.0 | 10.7 |
| 004 | Through the card, seconds | 5.67 | 4.81 |
| | The quicker way on the processor | 8.91 | 6.91 |
| | The card's share of that | 0.64 | 0.70 |
| | Columns moved out; GB sent | 913; 11.4 | none; 3.7 |
| | Host memory the proof held, GB | 8.8 | 4.7 |
| 009 | Through the card, seconds | 13.28 | 15.36 |
| | The quicker way on the processor | 21.07 | 22.65 |
| | The card's share of that | 0.63 | 0.68 |
| | Columns moved out; GB sent | 299; 4.5 | none; 3.2 |
| | Host memory the proof held, GB | 16.1 | 14.3 |

- **The first segment gains**: it takes 0.63 of its processor's time where it took 0.86.
  It is the one this machine's card is smallest for, with 3,176 columns moved out and
  26 GB sent where 6 are.
- **A middle segment and the argmax gain nothing that can be told apart from the two
  processors.** A middle segment is 0.9 seconds quicker through the rented card, and that
  machine's processor is two seconds quicker at it too. The argmax segment is two seconds
  slower there through the card and 1.6 slower on the processor: its time is the lookup
  columns', 9.5 seconds of 15.4, which are mostly the host's.
- **So room on the card is worth what was being moved**, and no more. Where little was
  moved, this machine's card was already doing what a card can.
- **Two machines, one evening, three runs of each**: the shares are not finer than that.
- **The host keeps half the memory** for the segments that were moved most, because a
  column moved out is a column the host holds.

### What the card held, and what crossed

For the first segment, a middle one and the argmax:

| | 000 | 004 | 009 |
| --- | --- | --- | --- |
| Columns kept on the card | 9,026 | 5,396 | 802 |
| The most it held at once, GB | 17.1 | 11.6 | 9.1 |
| Sent, GB | 5.9 | 3.7 | 3.2 |
| Fetched, GB | 7.6 | 1.2 | 13.4 |
| Of which hashes | 6.4 | 0.8 | 12.9 |
| Seconds copying to the card and from it | 1.0, 1.6 | 0.5, 0.6 | 0.7, 1.8 |

- **A card of 24 GB would hold every segment**, by these figures: the most any holds is
  17.1 GB, and the prover leaves 2 GB free. That is what step 1 estimated, 16.9. No card of
  24 GB was run.
- **The hashes are still what is fetched**, 13 of the argmax segment's 13.4 GB, in under
  two seconds. Decision 6 stands as it was left.
- **What is sent is the traces and the lookup entries**, once: 1.5 GB for the FFT and 1.3
  for the lookup columns of a middle segment.

### What is still the host's

Where a proof's seconds go through the card, the second run:

| | 000 | 004 | 009 |
| --- | --- | --- | --- |
| The main trace's columns and commitment | 1.48 | 0.81 | 1.24 |
| The lookup columns and their commitment | 3.92 | 1.83 | 9.48 |
| The proof library's part | 4.43 | 2.15 | 4.77 |
| In all, the trees | 3.12 | 0.70 | 4.99 |

- **No kernel on the card**: the running sum and the sum by rows, which the CPU's kernels
  do, and the witness, the traces, the channel and the queries, which are the prover's own
  code.
- **The argmax segment is the host's for most of its time.** Its lookup columns take 9.5
  seconds through the card against 8.7 on the SIMD backend: the card gains nothing there.
  It is the one segment where what is left to do is not on a card at all.

### Several proofs at once

Tried before the machine was given back, for [the plan that follows](MULTI_GPU.md): middle
segments proved two, three and four at a time, all on the one card and the fourteen
threads, two rounds, every proof the run's own bytes.

| At once | Seconds for each |
| --- | --- |
| 1 | 4.9 |
| 2 | 5.8 to 6.2 |
| 3 | 8.3 to 9.0 |
| 4 | 9.5 to 10.7 |

Two at once is 1.6 times the proofs in the same time. It does not by itself say how much
of the slowdown is the card's and how much the processor's; the threads, below, say most of
it is the card's.

### What was tried on the card with nothing built

Before the machine was given back, on the owner's question of what else could be gained
there. Every proof in these is the run's own bytes. **None of the four found a gain.**

| Tried | Seconds for one proof | What it says |
| --- | --- | --- |
| A pack with every operation from 2^12 rows, where the default keeps columns on the card from 2^16 values | A middle segment 8.8 and 12.2 against 4.8; the first 14.8 and 15.3 against 9.9; the argmax 17.8 and 20.2 against 14.7 and 15.6 | Worse everywhere. Small columns cost more in launches than they save, with room to spare or without |
| Fewer of the processor's threads, `RAYON_NUM_THREADS` | A middle segment 4.7 to 5.0 with 14, 5.1 to 5.2 with 7, 6.1 to 6.3 with 4, 7.8 with 2. The first 9.8 with 14 and 11.5 with 7; the argmax 15.1 and 16.2 | A proof through the card loses 7 to 18 parts in a hundred with half the threads |
| Two at once, each with 14 threads or each with 7 | 6.3 to 6.4 each, and 6.0 to 6.5 | No difference. What two proofs on one card wait for is the card |
| The FFT's layers for columns of 2^25 values, by one constant changed in the pack's writer on that machine's copy | The argmax 14.0 to 15.4 against 15.1 to 15.3; the first segment 9.6 and 9.8 against 9.4 and 9.9 | Nothing: the card did the same rows in the same launches, to the row. No column of these segments is that large on the way to the card, and I had read that one was |

And on this machine's card the same evening: glibc asked to back large allocations with
huge pages (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`). A proof took a twentieth of the page
faults and the same time, through the card and on the SIMD backend.

- **So the pack's sizes, chosen on a card of 10 GB, are right on one of 48.**
- **What is left of a proof through the card is not a setting.** For the chain's 63
  seconds: the lookup columns and their commitment are 29, of which the argmax segment's
  are 9.5 and mostly the host's own code; the trees are 14 in all, where the card's hashing
  and the fetch of the hashes are; and the traces are sent once, 1.5 to 3 GB a proof.
  Each is something to build, on this machine, and measure again.

### What the run answered of what was not known

- **Whether a pack is written and loaded for a newer card: not answered.** The A6000 has
  the 3080's compute capability, `sm_86`. A second machine, a second driver and a second
  toolkit wrote a pack and loaded it, which is less than was asked.
- **How the copies cost there**: as the table has them. The argmax segment's 13 GB of
  hashes come back at 7 GB a second, as they do here.
- **Whether more room changes what is worth doing: not looked into.** The pack's sizes and
  the 2 GB margin were this machine's, unchanged.

### What the run cost

- **An hour and twenty minutes of the machine** until nothing more was needed of it, at
  $1.09 an hour. The scripts took 32 minutes.
  Writing the two packs was eleven of them, slower than here: 6.7 and 4.2 minutes.
- **Twenty-five minutes were wasted**: what watched for the run's end from this machine
  looked for the script's name among the rented machine's processes, and found its own
  command each time. The results were fetched when the owner asked what was happening.
- **The machine came with everything but `rustup` and `uv`**, which were installed in the
  user's home on the owner's word. NVIDIA's driver, NVRTC, a C compiler and Python 3.12
  were on the image, Lambda Stack 24.04.

## Decisions for the owner

Approved as recommended on 2026-12-25, with decision 6 as it now reads.

1. **A column type of the backend's own.** *Recommended.* The other way keeps the SIMD
   backend's columns and a table of which are on the card. Stwo would then read host memory
   that the card had made stale, with nothing to stop it, and a wrong proof would be the only
   sign.
2. **One backend, not two.** *Recommended:* the tinygrad backend gets the new column, and with
   no device named it behaves as today. A second backend type would double the tests.
3. **A proof larger than the card runs, by moving columns out.** *Recommended.* The other way
   refuses it. Moving out is what lets this be built and tested on this machine's card.
4. **Build on this machine, rent for step 6 alone.** *Recommended.* The test models fit this
   card whole, and the argmax segment should. Steps 2 to 5 need no larger card.
5. **If tinygrad cannot write a kernel, the host does that part.** *Recommended:* a
   neighbouring row's values are fetched, gathered and sent for the few columns that need
   them, and the running sum stays the CPU's kernels'. No kernel is written by hand. *At
   step 5: tinygrad writes the neighbouring rows, and they are a kernel on the card. The
   running sum it can write too, and it was left on the CPU because it measured small: the
   owner may ask for it.*
6. **Hashes on the host to begin with, and measured.** *Measured at step 3, and left as it
   is unless the owner says otherwise.* They come back at 9 GB a second: 0.7, 0.1 and 1.4
   seconds of a proof for the three segments. On the card they would take 6.4, 0.8 and
   12.9 GB of it, and the argmax segment would then fill a card of 24 GB. As first written:
   changed on the owner's question: the
   fetch is about half a second for the largest segment by estimate, which is little today and
   a tenth of a proof that had come down to five seconds. Step 3 times it, and the hashes stay
   on the card if it shows.
7. **What a card's pack is before steps 4 and 5.** *New at step 3. Settled on 2026-12-26:
   the owner went on to step 4 with the pack as built, and step 4 added to it. Through the
   card the three segments now take 18.5, 8.7 and 13.5 seconds against 17.8, 9.7 and about
   22 on the CPU's kernels.* As it was put at step 3: as built, a
   card's pack leaves a commitment's columns on the card from 2^16 values up. On this
   machine that makes the argmax segment's proof a seventh faster and the first segment's a
   fifth slower than before the step, because every column is still fetched back once and no
   segment fits the card. *Recommended:* leave it, since it is what steps 4 and 5 build on
   and a card is only used when it is named. The other way puts the pack back to the FFT of
   2^20 values and more until those steps are built, and writes the new kernels only when
   asked.

## Risks and things not known

- **The gain may be small.** Building the traces and gathering the lookup entries are the
  prover's own code on the host, and no step here moves them. Step 1 measures them first.
- **The column type may be a larger change than it reads.** The prover's own code builds
  columns as the SIMD backend's vectors in many places. Step 2 exists to find out before any
  column is on a card.
- **Reads of one value may add up.** Opening three trees at the queries is tens of thousands
  of single values, each a call to the driver. If that is seconds, the queried rows are
  fetched together by a kernel. They are, since step 5: a proof reads 13,340 to 138,040
  values at the queries, each column's together but for the first column of each size.
- **Fetching back is slower than the reading had it.** Columns come back at 4 to 9 GB a
  second from memory that is not pinned, and a column moved out for want of room is fetched
  whether or not anything reads it. On a card too small for a proof that is seconds.
- **A column moved out is sent back each time the card works on it**, since step 4: once to
  be summed with a point's weights, and a quarter of it for the numerators. On this card
  that is up to 13.5 GB more sent in a proof. A card that holds the proof sends none of it.
- **The running sum has no kernel for a card.** A neighbouring row's values have one since
  step 5. The last lookup column of each table is fetched to be summed on the host.
- **A kernel's buffers have to lie where a card can read several words at once.** One fault
  of that kind was met at step 4, and stopped the proof with the driver's own words for it.
  A place that is a multiple of sixteen words is enough for every kernel so far.
- **The estimate of what fits is an estimate.** A proof that does not fit moves columns out and
  slows down; it does not fail.
- **One card has been run.** A pack is compiled for the card of the machine that writes it.
- **Stwo moves.** Its unreleased 2.4.0 is incompatible with 2.3.0, and this touches more of its
  surface than anything before.

## What this plan is not

- A change to what is proved, to any constraint, to the commitment or to the verifier.
- A second device. Metal, WebGPU, OpenCL and AMD are each their own loader.
- Faster trace building, quantizing or replies.
- A claim about speed before it is measured.
