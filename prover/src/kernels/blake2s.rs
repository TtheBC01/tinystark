//! Merkle hashing on the pack's BLAKE2s kernels.
//!
//! The pack has one operation for it: BLAKE2s's compression function on a
//! block of rows, a hash's state to a row, written by tinygrad
//! (`blake2s_compress_rows` in `python/tinystark/kernels.py`). Everything a
//! Merkle tree of the proof library needs is that function and the moving of
//! values to where it reads them, which is what is here:
//!
//! - [`KernelPack::blake2s_leaves`]: the proof library's lifted leaves. A
//!   leaf is the hash of its row of every column, each value as four bytes,
//!   the columns in order of size. A column smaller than the tree gives each
//!   of its values to a run of leaves.
//! - [`KernelPack::blake2s_next_layer`]: each pair of hashes of one layer,
//!   hashed into one of the next.
//!
//! What the kernels compute is held to the proof library's own hashes by
//! `tests/kernels.rs`, and to its proofs by the prover's tests.

use std::sync::atomic::Ordering;

use stwo::core::vcs::blake2_hash::Blake2sHash;
use stwo::prover::backend::simd::blake2s::IV;

use super::card;
use super::resident::{CardWords, Layout, Place, Placed};
use super::secure::MAX_DEVICE_LOG_ROWS;
use super::traffic::For;
use super::{ArgumentJson, KernelJson, KernelPack, Shared, Wanted};

// A hash is kept as its 32 bytes, and the kernels work on words: the two are
// the same memory only where a word's low byte comes first.
#[cfg(not(target_endian = "little"))]
compile_error!("the tinygrad backend's hashing is written for little-endian machines");

/// The most rows a compression kernel for the CPU may do in a call, as a
/// power of two: the prover keeps buffers of a block's size for each of its
/// threads.
pub const MAX_LOG_ROWS: u32 = 12;

/// The fewest rows a compression kernel for a device does in a launch, as a
/// power of two: a launch is not for a row or two.
const MIN_DEVICE_LOG_ROWS: u32 = 4;

/// The fewest rows a thread is started for, as a power of two: a quarter of
/// a millisecond of hashing, against the tens of microseconds a thread costs
/// to start.
const THREAD_LOG_ROWS: u32 = 13;

/// The bytes in a block of BLAKE2s.
const BLOCK_BYTES: usize = 64;
/// The words of a block, and the most columns hashed in one compression.
const BLOCK_WORDS: usize = 16;
/// The words of a state, and of a hash.
const STATE_WORDS: usize = 8;

/// What every hash starts from: BLAKE2s with no key and 32 bytes out.
const INITIAL_STATE: [u32; STATE_WORDS] = [
    IV[0] ^ 0x0101_0020,
    IV[1],
    IV[2],
    IV[3],
    IV[4],
    IV[5],
    IV[6],
    IV[7],
];

/// The compression as tinygrad wrote it: the states out, then eighteen
/// buffers in, in the order the manifest gives.
pub(super) type Function = unsafe extern "C" fn(
    *mut u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
);

/// The buffers the compression reads: the states, the sixteen columns of
/// message words, and the two parameters.
pub(super) const INPUTS: usize = 1 + BLOCK_WORDS + 1;
const STATE: usize = 0;
const PARAMETERS: usize = 1 + BLOCK_WORDS;

#[derive(Clone, Copy)]
pub(super) struct Compress {
    pub function: Function,
    /// Which input each of the function's eighteen is, in its own order:
    /// [`STATE`], `1 + j` for word `j` of the message, or [`PARAMETERS`].
    pub order: [u8; INPUTS],
}

/// The compression of a pack for a card, which takes its inputs in the same
/// way.
pub(super) struct CardCompress {
    pub kernel: card::Kernel,
    pub order: [u8; INPUTS],
}

/// The buffers that a card's hashing of a layer from the one below reads:
/// the states, the layer below, and the two parameters.
pub(super) const PAIR_INPUTS: usize = 3;
const PAIR_STATE: u8 = 0;
const PAIR_MESSAGE: u8 = 1;
const PAIR_PARAMETERS: u8 = 2;

/// A card's hashing of a layer of a tree from the one below, where that
/// lies: the compression, reading each row's sixteen words together.
pub(super) struct CardPairs {
    pub kernel: card::Kernel,
    /// Which input each of the function's three is, in its own order.
    pub order: [u8; PAIR_INPUTS],
}

/// What the manifest entry of a hashing of pairs is, if it is one this
/// prover can launch.
pub(super) fn pairs_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    let log_rows = kernel.log_size;
    if !kernel.on_device
        || !(MIN_DEVICE_LOG_ROWS..=MAX_DEVICE_LOG_ROWS).contains(&log_rows)
        || kernel.layer.is_some()
    {
        return Err(format!(
            "{name}: no hashing of 2^{log_rows} pairs; they are a device's, of              2^{MIN_DEVICE_LOG_ROWS} to 2^{MAX_DEVICE_LOG_ROWS} rows, and have no layer"
        ));
    }
    let rows = 1usize << log_rows;
    let takes = [
        ArgumentJson::uint32("state", STATE_WORDS * rows),
        ArgumentJson::uint32("pairs", BLOCK_WORDS * rows),
        ArgumentJson::uint32("parameters", 2),
    ];
    let refused = || format!("{name} does not take what a hashing of 2^{log_rows} pairs takes");
    let Some((output, inputs)) = kernel.arguments.split_first() else {
        return Err(refused());
    };
    if *output != ArgumentJson::uint32("output", STATE_WORDS * rows) || inputs.len() != PAIR_INPUTS
    {
        return Err(refused());
    }
    // Every input once, in any order.
    let mut order = [0u8; PAIR_INPUTS];
    let mut seen = [false; PAIR_INPUTS];
    for (place, argument) in inputs.iter().enumerate() {
        let which = takes
            .iter()
            .position(|known| known == argument)
            .ok_or_else(refused)?;
        if std::mem::replace(&mut seen[which], true) {
            return Err(refused());
        }
        order[place] = which as u8;
    }
    const { assert!(PAIR_PARAMETERS as usize == PAIR_INPUTS - 1) };
    Ok((
        Wanted::CompressPairs(log_rows, order),
        format!("the hashing of 2^{log_rows} pairs"),
    ))
}

/// What a lift's manifest entry is, if it is one this prover can launch.
/// The sizes of its two buffers give the words of a row and the ratio.
pub(super) fn lift_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    let log_rows = kernel.log_size;
    if !kernel.on_device
        || !(MIN_DEVICE_LOG_ROWS..=MAX_DEVICE_LOG_ROWS).contains(&log_rows)
        || kernel.layer.is_some()
    {
        return Err(format!(
            "{name}: no lift to 2^{log_rows} rows; they are a device's, to              2^{MIN_DEVICE_LOG_ROWS} to 2^{MAX_DEVICE_LOG_ROWS} rows, and have no layer"
        ));
    }
    let refused = || format!("{name} does not take what a lift to 2^{log_rows} rows takes");
    let [output, values] = kernel.arguments.as_slice() else {
        return Err(refused());
    };
    let width = output.size >> log_rows;
    let log_ratio = (output.size / values.size.max(1))
        .checked_ilog2()
        .unwrap_or(0);
    let right = [1, STATE_WORDS].contains(&width)
        && (1..log_rows).contains(&log_ratio)
        && *output == ArgumentJson::uint32("output", width << log_rows)
        && *values == ArgumentJson::uint32("values", width << (log_rows - log_ratio));
    if !right {
        return Err(refused());
    }
    Ok((
        Wanted::Lift(log_rows, log_ratio, width),
        format!("the lift of rows of {width} words by 2^{log_ratio} to 2^{log_rows} rows"),
    ))
}

/// The order a compression kernel takes its inputs in, if its manifest
/// entry is of a compression this prover can launch.
pub(super) fn order_of(kernel: &KernelJson) -> Result<[u8; INPUTS], String> {
    let name = &kernel.function;
    let log_rows = kernel.log_size;
    let fits = if kernel.on_device {
        (MIN_DEVICE_LOG_ROWS..=MAX_DEVICE_LOG_ROWS).contains(&log_rows)
    } else {
        log_rows <= MAX_LOG_ROWS
    };
    if !fits || kernel.layer.is_some() {
        let sizes = if kernel.on_device {
            format!("a device's are of 2^{MIN_DEVICE_LOG_ROWS} to 2^{MAX_DEVICE_LOG_ROWS}")
        } else {
            format!("the most is 2^{MAX_LOG_ROWS}")
        };
        return Err(format!(
            "{name}: no compression of 2^{log_rows} rows; {sizes}, and it has no layer"
        ));
    }
    let rows = 1usize << log_rows;
    let mut takes = vec![ArgumentJson::uint32("state", STATE_WORDS * rows)];
    takes.extend((0..BLOCK_WORDS).map(|j| ArgumentJson::uint32(&format!("message_{j}"), rows)));
    takes.push(ArgumentJson::uint32("parameters", 2));
    let refused = || format!("{name} does not take what a compression of 2^{log_rows} rows takes");
    let Some((output, inputs)) = kernel.arguments.split_first() else {
        return Err(refused());
    };
    if *output != ArgumentJson::uint32("output", STATE_WORDS * rows) || inputs.len() != INPUTS {
        return Err(refused());
    }
    // Every input once, in any order.
    let mut order = [0u8; INPUTS];
    let mut seen = [false; INPUTS];
    for (place, argument) in inputs.iter().enumerate() {
        let which = takes
            .iter()
            .position(|known| known == argument)
            .ok_or_else(refused)?;
        if std::mem::replace(&mut seen[which], true) {
            return Err(refused());
        }
        order[place] = which as u8;
    }
    Ok(order)
}

/// Where row `index` of a column `2^log_ratio` times larger is in the
/// column itself: the proof library's lifting. The values are in
/// bit-reversed order, where the smaller domain's points are the larger's
/// taken in runs, a pair to a run.
pub(super) fn lifted(index: usize, log_ratio: u32) -> usize {
    ((index >> (log_ratio + 1)) << 1) | (index & 1)
}

/// A column where a compression reads it.
#[derive(Clone, Copy)]
enum Source<'a> {
    /// In the prover's memory.
    Host(&'a [u32]),
    /// On a card: where, and how many values.
    Card(card::Address, usize),
}

impl Source<'_> {
    const fn len(&self) -> usize {
        match self {
            Self::Host(values) => values.len(),
            Self::Card(_, words) => *words,
        }
    }
}

/// The sixteen words a compression reads for each row.
enum Message<'a> {
    /// A column to a word. Each is `(values, log_ratio)`: the row's value is
    /// the column's at the row lifted by `2^log_ratio`. Words past the last
    /// column are zero.
    Columns(Vec<(Source<'a>, u32)>),
    /// The words of two hashes, a row after another: sixteen words a row.
    Pairs(&'a [u32]),
}

/// One compression of every row.
struct Step<'a> {
    message: Message<'a>,
    /// The bytes hashed so far, this block's included.
    counter: u32,
    /// Whether this is the hash's last block.
    last: bool,
}

/// The state every row starts from.
enum Start<'a> {
    /// A new hash.
    Initial,
    /// `(states, log_ratio)`: the row's state is the one at the row lifted
    /// by `2^log_ratio`, eight words a state.
    States(&'a [u32], u32),
    /// The same for states that are on a card: where, how many of them,
    /// and the ratio.
    CardStates(card::Address, usize, u32),
}

/// The states a run of compressions left, where it left them: a run that a
/// device's kernels fit is done there, and leaves them there.
enum States {
    /// In the prover's memory, a state to a hash: the last run's are the
    /// tree's hashes as they are, with nothing copied.
    Host(Vec<Blake2sHash>),
    Card(card::Buffer),
}

/// Hashes as the words a compression reads and writes: eight to a hash.
fn words_of(hashes: &[Blake2sHash]) -> &[u32] {
    const {
        assert!(std::mem::size_of::<Blake2sHash>() == STATE_WORDS * 4);
        assert!(std::mem::align_of::<Blake2sHash>() >= std::mem::align_of::<u32>());
    }
    // SAFETY: a hash is 32 bytes with no padding, aligned for a word: the
    // same memory is eight words a hash, for as long as it is borrowed.
    unsafe { std::slice::from_raw_parts(hashes.as_ptr().cast::<u32>(), STATE_WORDS * hashes.len()) }
}

/// Where a compression reads one of a message's sixteen words, for a block
/// of rows.
#[derive(Clone, Copy)]
enum Word {
    /// Nowhere: a word past the last column, which is zero.
    Zero,
    /// In the prover's memory, a block of them: a column's own values
    /// where they lie, or values gathered.
    Host(*const u32),
    /// On a card: a column there, from its first value, whose rows are
    /// lifted by this ratio.
    Card(card::Address, u32),
}

/// Where a compression reads each of a message's sixteen words for the
/// block of rows at `at`. `words` has `cap` rows for each word, for those
/// that are gathered, and is made when something first is: a tree of
/// columns of one size gathers nothing. `room` asks for it whatever is
/// gathered: the caller will write to it.
fn gather(
    message: &Message,
    at: usize,
    block: usize,
    cap: usize,
    words: &mut Vec<u32>,
    room: bool,
) -> [Word; BLOCK_WORDS] {
    let mut sources = [Word::Zero; BLOCK_WORDS];
    let gathers = match message {
        Message::Columns(columns) => columns
            .iter()
            .any(|(source, log_ratio)| matches!(source, Source::Host(_)) && *log_ratio != 0),
        Message::Pairs(_) => true,
    };
    if (gathers || room) && words.len() < BLOCK_WORDS * cap {
        words.resize(BLOCK_WORDS * cap, 0);
    }
    match message {
        Message::Columns(columns) => {
            for (word, (column, log_ratio)) in columns.iter().enumerate() {
                sources[word] = match column {
                    Source::Card(address, _) => Word::Card(*address, *log_ratio),
                    Source::Host(column) if *log_ratio == 0 => {
                        Word::Host(column[at..at + block].as_ptr())
                    }
                    Source::Host(column) => {
                        let into = &mut words[word * cap..][..block];
                        for (row, value) in into.iter_mut().enumerate() {
                            *value = column[lifted(at + row, *log_ratio)];
                        }
                        Word::Host(into.as_ptr())
                    }
                };
            }
        }
        Message::Pairs(pairs) => {
            // A word of every pair at a time: sixteen passes over a block.
            let pairs = &pairs[BLOCK_WORDS * at..BLOCK_WORDS * (at + block)];
            let (pairs, _) = pairs.as_chunks::<BLOCK_WORDS>();
            for (word, source) in sources.iter_mut().enumerate() {
                let into = &mut words[word * cap..][..block];
                for (value, pair) in into.iter_mut().zip(pairs) {
                    *value = pair[word];
                }
                *source = Word::Host(into.as_ptr());
            }
        }
    }
    sources
}

/// The rows `at..at + block` of a column on a card whose rows are `width`
/// words each, lifted by `2^log_ratio`, into `into`: the few rows they are
/// lifted from are fetched, and lifted here. `fetched` is working space.
pub(super) fn fetch_lifted(
    session: &card::Session<'_>,
    address: card::Address,
    width: usize,
    at: usize,
    log_ratio: u32,
    into: &mut [u32],
    fetched: &mut Vec<u32>,
) -> Result<(), String> {
    let block = into.len() / width;
    let first = lifted(at, log_ratio);
    let rows = lifted(at + block - 1, log_ratio) - first + 1;
    let from = address.further(width * first);
    if log_ratio == 0 {
        // SAFETY: a slice borrowed uniquely is good for writing all of
        // itself; the caller's column has these rows.
        return unsafe { session.fetch_from(from, into.as_mut_ptr(), into.len()) };
    }
    fetched.resize(width * rows, 0);
    // SAFETY: the vector has that many words; the caller's column has
    // these rows.
    unsafe { session.fetch_from(from, fetched.as_mut_ptr(), fetched.len())? };
    for (row, into) in into.chunks_exact_mut(width).enumerate() {
        let source = width * (lifted(at + row, log_ratio) - first);
        into.copy_from_slice(&fetched[source..source + width]);
    }
    Ok(())
}

/// A thread's working space for the blocks it hashes.
#[derive(Default)]
struct Scratch {
    /// A block of each of a message's sixteen words.
    words: Vec<u32>,
    /// A block of states, lifted.
    states: Vec<u32>,
    /// What was fetched to be lifted.
    fetched: Vec<u32>,
}

impl KernelPack {
    /// How many rows the pack's compression kernels do in a call, as powers
    /// of two.
    pub fn blake2s_log_rows(&self) -> Vec<u32> {
        self.compress.keys().copied().collect()
    }

    /// How many rows a device's compression kernels do in a launch, as
    /// powers of two: none, for a pack with no device or with a device that
    /// is sent no hashing.
    pub fn device_blake2s_log_rows(&self) -> Vec<u32> {
        self.device_compress.keys().copied().collect()
    }

    /// How many rows a device's kernels write in a launch that hashes a
    /// layer of a tree from the one below, as powers of two; and how many a
    /// launch of its lifts writes.
    pub fn device_tree_log_rows(&self) -> (Vec<u32>, Vec<u32>) {
        let mut lifts: Vec<u32> = self.device_lifts.keys().map(|key| key.0).collect();
        lifts.dedup();
        (self.device_pairs.keys().copied().collect(), lifts)
    }

    /// Whether the pack can hash: it has the compression for a single row,
    /// with which any number of rows can be done.
    pub fn has_blake2s(&self) -> bool {
        self.compress.contains_key(&0)
    }

    /// How many compressions the pack's kernels have done since it was
    /// opened, in hashing leaves and in hashing layers: a row through one
    /// block of its hash is one. They say that hashes came from the
    /// kernels, which the hashes themselves cannot.
    pub fn blake2s_compressions(&self) -> (u64, u64) {
        let [leaves, layers] = &self.compressions;
        (
            leaves.load(Ordering::Relaxed),
            layers.load(Ordering::Relaxed),
        )
    }

    fn needs_blake2s(&self) -> Result<(), String> {
        if self.has_blake2s() {
            return Ok(());
        }
        Err(
            "the kernel pack has no BLAKE2s compression of a single row: write the kernels again"
                .into(),
        )
    }

    /// The largest of a device's compressions that `rows` rows fit, by its
    /// rows as a power of two.
    fn of_card(&self, rows: usize) -> Option<(u32, &CardCompress)> {
        self.device_compress
            .range(..=rows.ilog2())
            .next_back()
            .map(|(&log_rows, compress)| (log_rows, compress))
    }

    /// A device's lift of rows of `width` words to `2^log_rows` rows of a
    /// column `2^log_ratio` times larger. A lift by more than the pack
    /// wrote one for reads one pair of rows, as the largest it wrote does.
    pub(super) fn lift_kernel(
        &self,
        log_rows: u32,
        log_ratio: u32,
        width: usize,
    ) -> Option<&card::Kernel> {
        let known = log_ratio.min(log_rows.checked_sub(1)?);
        self.device_lifts.get(&(log_rows, known, width))
    }

    /// Takes every row from its starting state through `steps`, and
    /// returns the eight words of each row's last state.
    ///
    /// Rows that a device's compression fits are done there, a launch's
    /// rows at a time, and their states are left there: nothing of them is
    /// fetched. Other rows are done by the CPU's kernels, a block at a
    /// time, each block through every step before the next is begun, so
    /// that its states stay in the cache of the core that has them.
    fn run(
        &self,
        rows: usize,
        start: &Start,
        steps: &[Step],
        threads: usize,
    ) -> Result<States, String> {
        self.check_run(rows, start, steps);
        if self.of_card(rows).is_none() {
            let mut states: Vec<Blake2sHash> = Vec::with_capacity(rows);
            // SAFETY: the vector has room for `rows` hashes, which are
            // `8 * rows` words with no padding, aligned for a word.
            // `cpu_rows` writes all of them before the length says they
            // are there, and any bytes are a hash.
            unsafe {
                self.cpu_rows(
                    rows,
                    start,
                    steps,
                    states.as_mut_ptr().cast::<u32>(),
                    threads,
                )?;
                states.set_len(rows);
            }
            return Ok(States::Host(states));
        }
        let card = card::device()?;
        let states = card.session_for(For::Hashing)?.buffer(STATE_WORDS * rows)?;
        let done = self
            .card_rows(rows, start, steps, states.at(0), threads)
            .and_then(|()| card.failure());
        if let Err(why) = done {
            card.session_for(For::Hashing)?.release(states);
            return Err(why);
        }
        Ok(States::Card(states))
    }

    /// What a run is asked, held to what its drivers take for granted, and
    /// counted.
    fn check_run(&self, rows: usize, start: &Start, steps: &[Step]) {
        assert!(rows >= 1 && !steps.is_empty() && self.has_blake2s());
        match start {
            Start::Initial => {}
            Start::States(states, log_ratio) => {
                assert!(lifted(rows - 1, *log_ratio) < states.len() / STATE_WORDS);
            }
            Start::CardStates(_, states, log_ratio) => {
                assert!(lifted(rows - 1, *log_ratio) < *states);
            }
        }
        for step in steps {
            match &step.message {
                Message::Columns(columns) => {
                    assert!(columns.len() <= BLOCK_WORDS);
                    for (column, log_ratio) in columns {
                        assert!(lifted(rows - 1, *log_ratio) < column.len());
                    }
                }
                Message::Pairs(words) => assert_eq!(words.len(), BLOCK_WORDS * rows),
            }
            let of_pairs = matches!(step.message, Message::Pairs(_));
            self.compressions[usize::from(of_pairs)].fetch_add(rows as u64, Ordering::Relaxed);
        }
    }

    /// [`KernelPack::run`] by the CPU's kernels, writing the states at
    /// `out`. A column that is on a card is fetched a block at a time.
    ///
    /// # Safety
    ///
    /// `out` must be good for writing `8 * rows` words, which nothing else
    /// reads or writes during the call. They need not be initialized, and
    /// all of them are written unless an error is returned.
    unsafe fn cpu_rows(
        &self,
        rows: usize,
        start: &Start,
        steps: &[Step],
        out: *mut u32,
        threads: usize,
    ) -> Result<(), String> {
        let largest = *self.compress.keys().next_back().expect("checked before");
        let cap = 1usize << largest;
        let out = Shared(out);
        // The rows `from..to`, on the calling thread.
        let work = |from: usize, to: usize| -> Result<(), String> {
            let out = out.get();
            let mut scratch = Scratch::default();
            let zeros = vec![0u32; cap];
            let initial = match start {
                Start::Initial => INITIAL_STATE.repeat(cap),
                Start::States(..) | Start::CardStates(..) => Vec::new(),
            };
            // Two blocks of states, written in turn between the steps.
            let mut spare = [vec![0u32; STATE_WORDS * cap], vec![0u32; STATE_WORDS * cap]];
            let mut at = from;
            while at < to {
                let log_rows = *self
                    .compress
                    .range(..=(to - at).ilog2())
                    .next_back()
                    .expect("there is a kernel for one row")
                    .0;
                let block = 1usize << log_rows;
                let kernel = self.compress[&log_rows];
                let mut held = None;
                let mut state: *const u32 = match start {
                    Start::Initial => initial.as_ptr(),
                    Start::States(states, log_ratio) => {
                        for (row, into) in spare[0]
                            .chunks_exact_mut(STATE_WORDS)
                            .enumerate()
                            .take(block)
                        {
                            let source = STATE_WORDS * lifted(at + row, *log_ratio);
                            into.copy_from_slice(&states[source..source + STATE_WORDS]);
                        }
                        held = Some(0);
                        spare[0].as_ptr()
                    }
                    Start::CardStates(address, _, log_ratio) => {
                        let session = card::device()?.session_for(For::Hashing)?;
                        fetch_lifted(
                            &session,
                            *address,
                            STATE_WORDS,
                            at,
                            *log_ratio,
                            &mut spare[0][..STATE_WORDS * block],
                            &mut scratch.fetched,
                        )?;
                        held = Some(0);
                        spare[0].as_ptr()
                    }
                };
                for (index, step) in steps.iter().enumerate() {
                    let mut inputs = [zeros.as_ptr(); INPUTS];
                    inputs[STATE] = state;
                    let on_card = match &step.message {
                        Message::Columns(columns) => columns
                            .iter()
                            .any(|(source, _)| matches!(source, Source::Card(..))),
                        Message::Pairs(_) => false,
                    };
                    let Scratch { words, fetched, .. } = &mut scratch;
                    let gathered = gather(&step.message, at, block, cap, words, on_card);
                    for (word, source) in gathered.into_iter().enumerate() {
                        match source {
                            Word::Zero => {}
                            Word::Host(source) => inputs[1 + word] = source,
                            Word::Card(address, log_ratio) => {
                                let into = &mut words[word * cap..][..block];
                                let session = card::device()?.session_for(For::Hashing)?;
                                fetch_lifted(&session, address, 1, at, log_ratio, into, fetched)?;
                                inputs[1 + word] = into.as_ptr();
                            }
                        }
                    }
                    let parameters = [step.counter, if step.last { u32::MAX } else { 0 }];
                    inputs[PARAMETERS] = parameters.as_ptr();
                    let target: *mut u32 = if index + 1 == steps.len() {
                        // SAFETY: inside the `8 * rows` words the caller gave.
                        unsafe { out.add(STATE_WORDS * at) }
                    } else {
                        let other = held.map_or(0, |held: usize| 1 - held);
                        held = Some(other);
                        spare[other].as_mut_ptr()
                    };
                    // The kernel is promised that what it writes is none of
                    // what it reads. A block written over itself would give
                    // the same hashes today, and break that promise.
                    assert!(!std::ptr::eq(target, state));
                    let a = kernel.order.map(|which| inputs[which as usize]);
                    // SAFETY: the function is the pack's compression of
                    // `block` rows, taking its inputs in `order`. Each input
                    // is good for what the manifest says the kernel reads:
                    // `8 * block` words of states, `block` words of each
                    // message word, two parameters; the bounds are those of
                    // the slices they were taken from, or of this thread's
                    // buffers of `cap >= block` rows. The target is good for
                    // `8 * block` words, is not one of the inputs, and no
                    // other thread has these rows.
                    unsafe {
                        (kernel.function)(
                            target, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                            a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
                        );
                    }
                    state = target;
                }
                at += block;
            }
            Ok(())
        };
        // A thread is worth its starting only for a few thousand rows.
        let workers = threads.min(rows >> THREAD_LOG_ROWS).max(1);
        if workers == 1 {
            return work(0, rows);
        }
        let each = rows.div_ceil(workers).next_multiple_of(cap);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..rows)
                .step_by(each)
                .map(|from| {
                    let work = &work;
                    scope.spawn(move || work(from, (from + each).min(rows)))
                })
                .collect();
            handles
                .into_iter()
                .try_for_each(|handle| handle.join().expect("a kernel's thread panicked"))
        })
    }

    /// [`KernelPack::run`] by a device's kernels, a launch's rows at a
    /// time, writing the states to the card's memory at `out`: `8 * rows`
    /// words. `rows` must be those a device's compression fits.
    fn card_rows(
        &self,
        rows: usize,
        start: &Start,
        steps: &[Step],
        out: card::Address,
        threads: usize,
    ) -> Result<(), String> {
        let (largest, _) = self
            .of_card(rows)
            .expect("a device's kernel fits these rows");
        let cap = 1usize << largest;
        // The rows `from..to`, on the calling thread: a power of two of
        // them, as many as the largest kernel does or more, so launches of
        // that kernel are all of them.
        let work = |from: usize, to: usize| -> Result<(), String> {
            let mut scratch = Scratch::default();
            let mut at = from;
            while at < to {
                let (log_rows, compress) = self
                    .of_card(to - at)
                    .ok_or("rows that no kernel of the device's fits")?;
                self.card_block(compress, log_rows, at, cap, start, steps, out, &mut scratch)?;
                at += 1 << log_rows;
            }
            Ok(())
        };
        // Threads are for what is gathered in the prover's memory to be
        // sent. Columns that are on the card are read there, and a launch
        // waits for nothing.
        let gathers = !matches!(start, Start::Initial | Start::CardStates(..))
            || steps.iter().any(|step| match &step.message {
                Message::Columns(columns) => columns
                    .iter()
                    .any(|(source, _)| matches!(source, Source::Host(_))),
                Message::Pairs(_) => true,
            });
        let workers = if gathers {
            threads.min(rows >> THREAD_LOG_ROWS).max(1)
        } else {
            1
        };
        let done = if workers == 1 {
            work(0, rows)
        } else {
            let each = rows.div_ceil(workers).next_multiple_of(cap);
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..rows)
                    .step_by(each)
                    .map(|from| {
                        let work = &work;
                        scope.spawn(move || work(from, (from + each).min(rows)))
                    })
                    .collect();
                handles
                    .into_iter()
                    .try_for_each(|handle| handle.join().expect("a kernel's thread panicked"))
            })
        };
        self.device_work
            .fetch_add((rows * steps.len()) as u64, Ordering::Relaxed);
        done
    }

    /// One block of `2^log_rows` rows through every step, on a card: the
    /// states stay there from the first compression to the last, which
    /// writes them at `out`. A column that is on the card is read where it
    /// is, or lifted there; one in the prover's memory is sent as its step
    /// is come to.
    #[allow(clippy::too_many_arguments)]
    fn card_block(
        &self,
        compress: &CardCompress,
        log_rows: u32,
        at: usize,
        cap: usize,
        start: &Start,
        steps: &[Step],
        out: card::Address,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let card = card::device()?;
        let block = 1usize << log_rows;
        // What is taken of the card for the block, each when it is first
        // needed: two blocks of states written in turn, a block of each of
        // the sixteen words, and the two parameters.
        const MESSAGE: usize = 2;
        const GIVEN: usize = MESSAGE + BLOCK_WORDS;
        let mut held: [Option<card::Buffer>; GIVEN + 1] = std::array::from_fn(|_| None);
        fn taken(
            held: &mut [Option<card::Buffer>],
            session: &mut card::Session<'_>,
            which: usize,
            words: usize,
        ) -> Result<card::Address, String> {
            if held[which].is_none() {
                held[which] = Some(session.buffer(words)?);
            }
            Ok(held[which].as_ref().expect("taken above").at(0))
        }
        let done = (|| -> Result<(), String> {
            // Where the states are, and which of the two blocks that is:
            // neither, before the first step of a new hash.
            let (mut state, mut which): (card::Address, Option<usize>) = match start {
                Start::Initial => {
                    let mut session = card.session_for(For::Hashing)?;
                    let initial = session.constant(
                        "the state a hash starts from",
                        STATE_WORDS * block,
                        || INITIAL_STATE.repeat(block),
                    )?;
                    (initial, None)
                }
                Start::States(states, log_ratio) => {
                    scratch.states.resize(STATE_WORDS * block, 0);
                    for (row, into) in scratch.states.chunks_exact_mut(STATE_WORDS).enumerate() {
                        let source = STATE_WORDS * lifted(at + row, *log_ratio);
                        into.copy_from_slice(&states[source..source + STATE_WORDS]);
                    }
                    let mut session = card.session_for(For::Hashing)?;
                    let into = taken(&mut held, &mut session, 0, STATE_WORDS * block)?;
                    // SAFETY: the vector has a block of states, and so has
                    // the buffer just taken.
                    unsafe { session.send_to(into, scratch.states.as_ptr(), STATE_WORDS * block)? };
                    (into, Some(0))
                }
                Start::CardStates(address, _, log_ratio) => {
                    let mut session = card.session_for(For::Hashing)?;
                    let first = STATE_WORDS * lifted(at, *log_ratio);
                    if *log_ratio == 0 {
                        (address.further(first), None)
                    } else {
                        let into = taken(&mut held, &mut session, 0, STATE_WORDS * block)?;
                        match self.lift_kernel(log_rows, *log_ratio, STATE_WORDS) {
                            Some(lift) => session.launch(lift, &[into, address.further(first)])?,
                            None => {
                                scratch.states.resize(STATE_WORDS * block, 0);
                                fetch_lifted(
                                    &session,
                                    *address,
                                    STATE_WORDS,
                                    at,
                                    *log_ratio,
                                    &mut scratch.states,
                                    &mut scratch.fetched,
                                )?;
                                // SAFETY: as for states sent above.
                                unsafe {
                                    session.send_to(
                                        into,
                                        scratch.states.as_ptr(),
                                        STATE_WORDS * block,
                                    )?;
                                }
                            }
                        }
                        (into, Some(0))
                    }
                }
            };
            for (index, step) in steps.iter().enumerate() {
                // Whether a column on the card is lifted in the prover's
                // memory, for want of the kernel: then there is room for it.
                let lifted_here = match &step.message {
                    Message::Columns(columns) => columns.iter().any(|(source, log_ratio)| {
                        matches!(source, Source::Card(..))
                            && *log_ratio != 0
                            && self.lift_kernel(log_rows, *log_ratio, 1).is_none()
                    }),
                    Message::Pairs(_) => false,
                };
                // Gathered before the card is taken: other threads' blocks
                // are sent meanwhile.
                let Scratch { words, fetched, .. } = &mut *scratch;
                let gathered = gather(&step.message, at, block, cap, words, lifted_here);
                let mut session = card.session_for(For::Hashing)?;
                let zeros = session.constant("zeros", block, || vec![0; block])?;
                let mut message = [zeros; BLOCK_WORDS];
                for (word, source) in gathered.into_iter().enumerate() {
                    message[word] = match source {
                        Word::Zero => zeros,
                        Word::Host(source) => {
                            let into = taken(&mut held, &mut session, MESSAGE + word, block)?;
                            // SAFETY: `gather` gives a block of each word it
                            // gives: of a column's own values, or of
                            // `words`.
                            unsafe { session.send_to(into, source, block)? };
                            into
                        }
                        Word::Card(address, 0) => address.further(at),
                        Word::Card(address, log_ratio) => {
                            let into = taken(&mut held, &mut session, MESSAGE + word, block)?;
                            match self.lift_kernel(log_rows, log_ratio, 1) {
                                Some(lift) => {
                                    let first = lifted(at, log_ratio);
                                    session.launch(lift, &[into, address.further(first)])?;
                                }
                                None => {
                                    let here = &mut words[word * cap..][..block];
                                    fetch_lifted(
                                        &session, address, 1, at, log_ratio, here, fetched,
                                    )?;
                                    // SAFETY: a block of `words`, and a
                                    // buffer of a block.
                                    unsafe { session.send_to(into, here.as_ptr(), block)? };
                                }
                            }
                            into
                        }
                    };
                }
                let parameters = taken(&mut held, &mut session, GIVEN, 2)?;
                let given = [step.counter, if step.last { u32::MAX } else { 0 }];
                // SAFETY: two words, to a buffer of two.
                unsafe { session.send_to(parameters, given.as_ptr(), 2)? };
                let (target, written) = if index + 1 == steps.len() {
                    (out.further(STATE_WORDS * at), None)
                } else {
                    let other = which.map_or(0, |which| 1 - which);
                    let target = taken(&mut held, &mut session, other, STATE_WORDS * block)?;
                    (target, Some(other))
                };
                let mut addresses = vec![target];
                addresses.extend(compress.order.iter().map(|&input| match input as usize {
                    STATE => state,
                    PARAMETERS => parameters,
                    word => message[word - 1],
                }));
                session.launch(&compress.kernel, &addresses)?;
                state = target;
                which = written;
            }
            Ok(())
        })();
        if held.iter().any(Option::is_some) {
            let mut session = card.session_for(For::Hashing)?;
            for buffer in held.into_iter().flatten() {
                session.release(buffer);
            }
        }
        done
    }

    /// A run's states as hashes in the prover's memory, a hash to a row:
    /// fetched, if a device made them. With `keep`, what was on the device
    /// is returned too, to be read there again.
    fn hashes_of(
        &self,
        states: States,
        rows: usize,
        keep: bool,
        threads: usize,
    ) -> Result<(Vec<Blake2sHash>, Option<CardWords>), String> {
        match states {
            States::Host(hashes) => {
                assert_eq!(hashes.len(), rows);
                Ok((hashes, None))
            }
            States::Card(buffer) => {
                assert_eq!(buffer.words(), STATE_WORDS * rows);
                let mut hashes: Vec<Blake2sHash> = Vec::with_capacity(rows);
                let into = hashes.as_mut_ptr().cast::<u32>();
                // SAFETY: the vector has room for `rows` hashes, which are
                // `8 * rows` words with no padding, aligned for a word:
                // see `words_of`.
                unsafe { super::fft::touch_unwritten(into, STATE_WORDS * rows, threads) };
                let mut session = card::device()?.session_for(For::Hashing)?;
                // The copy alone is timed: what the kernels take to run is
                // waited for first.
                let fetched = session.wait().and_then(|()| {
                    let start = std::time::Instant::now();
                    // SAFETY: room for `8 * rows` words, as above, and the
                    // buffer has as many.
                    let done = unsafe { session.fetch_into(&buffer, 0, into, STATE_WORDS * rows) };
                    let [bytes, nanoseconds] = &self.hashes_fetched;
                    bytes.fetch_add((4 * STATE_WORDS * rows) as u64, Ordering::Relaxed);
                    nanoseconds.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    done
                });
                if let Err(why) = fetched {
                    session.release(buffer);
                    return Err(why);
                }
                // SAFETY: the fetch wrote every word.
                unsafe { hashes.set_len(rows) };
                if keep {
                    return Ok((hashes, Some(CardWords::new(buffer))));
                }
                session.release(buffer);
                Ok((hashes, None))
            }
        }
    }

    /// Whether a device makes the layer above one of `hashes` hashes from
    /// it where it lies.
    fn pairs_on_card(&self, hashes: usize) -> bool {
        hashes >= 2
            && self
                .device_pairs
                .range(..=(hashes / 2).ilog2())
                .next_back()
                .is_some()
    }

    /// The proof library's lifted leaves: for each of the
    /// `2^lifting_log_size` leaves, the BLAKE2s hash of its row of every
    /// column, each value as its four bytes, low byte first.
    ///
    /// `columns` are in order of size, smallest first, each a power of two
    /// of at least 2 values and at most the leaves. A leaf's row of a
    /// smaller column is the column's value at the leaf's place lifted, as
    /// [`lifted`] has it. With no columns there is one hash, of nothing.
    ///
    /// A value is hashed as it is held: the proof library's SIMD backend
    /// may hold zero as P, and hashes what it holds.
    ///
    /// Columns are hashed sixteen to a compression, at the size of the
    /// largest of the sixteen, and the states are lifted where the size
    /// grows: a small column is hashed once for each of its values, and not
    /// once for each leaf.
    pub fn blake2s_leaves(
        &self,
        columns: &[&[u32]],
        lifting_log_size: u32,
        threads: usize,
    ) -> Result<Vec<Blake2sHash>, String> {
        let columns: Vec<&dyn Placed> = columns.iter().map(|column| column as _).collect();
        let (hashes, _) = self.blake2s_leaves_of(&columns, lifting_log_size, threads)?;
        Ok(hashes)
    }

    /// [`KernelPack::blake2s_leaves`] of columns that are each where they
    /// are. One that is on a device is hashed there, with nothing sent, and
    /// the hashes are fetched. They are returned on the device too, where
    /// it has the kernels to make the layer above from them there: for
    /// [`KernelPack::blake2s_next_layer_of`].
    pub fn blake2s_leaves_of(
        &self,
        columns: &[&dyn Placed],
        lifting_log_size: u32,
        threads: usize,
    ) -> Result<(Vec<Blake2sHash>, Option<CardWords>), String> {
        self.needs_blake2s()?;
        let finish = |counter: usize| {
            u32::try_from(counter).map_err(|_| format!("{} columns are too many", columns.len()))
        };
        if columns.is_empty() {
            let step = Step {
                message: Message::Columns(Vec::new()),
                counter: 0,
                last: true,
            };
            let states = self.run(1, &Start::Initial, &[step], 1)?;
            return self.hashes_of(states, 1, false, 1);
        }
        if lifting_log_size >= usize::BITS - 4 {
            return Err(format!("2^{lifting_log_size} leaves are too many"));
        }
        let leaves = 1usize << lifting_log_size;
        let mut smallest = 2;
        for column in columns {
            let size = column.rows();
            if !size.is_power_of_two() || size < smallest || size > leaves {
                return Err(format!(
                    "a column of {size} values, after one of {smallest}, for {leaves} leaves: \
                     columns are powers of two of at least 2 values, in order of size"
                ));
            }
            smallest = size;
        }
        let total = finish(4 * columns.len())?;

        // Sixteen columns to a compression, done at the size of the last of
        // them. Compressions of one size after another are a run: its rows
        // go through all of them a block at a time.
        let chunks: Vec<&[&dyn Placed]> = columns.chunks(BLOCK_WORDS).collect();
        let log_of = |chunk: &[&dyn Placed]| chunk[chunk.len() - 1].rows().ilog2();
        /// A compression of `2^log_rows` rows whose message is these
        /// columns, each where it is.
        fn step_of<'a>(
            places: &'a [Place<'a>],
            log_rows: u32,
            counter: u32,
            last: bool,
        ) -> Step<'a> {
            let columns = places.iter().map(|column| {
                let source = match column {
                    Place::Host(values) => Source::Host(values),
                    Place::Card(pinned) => {
                        assert!(pinned.layout().is(Layout::Held, pinned.words()));
                        Source::Card(pinned.address(), pinned.words())
                    }
                };
                (source, log_rows - column.len().ilog2())
            });
            Step {
                message: Message::Columns(columns.collect()),
                counter,
                last,
            }
        }
        let counter_of = |index: usize| {
            if index + 1 == chunks.len() {
                total
            } else {
                (BLOCK_BYTES * (index + 1)) as u32
            }
        };
        let mut states: Option<States> = None;
        let mut states_log = 0;
        let mut first = 0;
        while first < chunks.len() {
            let log_rows = log_of(chunks[first]);
            let run = chunks[first..]
                .iter()
                .take_while(|chunk| log_of(chunk) == log_rows)
                .count();
            // Each column of the run where it is now, and held there for as
            // long as the run is hashed: the columns of the runs before and
            // after are the device's to move out meanwhile.
            let places: Vec<Vec<Place<'_>>> = chunks[first..first + run]
                .iter()
                .map(|chunk| {
                    let places = chunk.iter().map(|column| column.place(Layout::Held));
                    places.collect()
                })
                .collect();
            let steps: Vec<Step> = (first..first + run)
                .zip(&places)
                .map(|(index, places)| {
                    step_of(
                        places,
                        log_rows,
                        counter_of(index),
                        index + 1 == chunks.len(),
                    )
                })
                .collect();
            let start = match &states {
                None => Start::Initial,
                Some(States::Host(states)) => {
                    Start::States(words_of(states), log_rows - states_log)
                }
                Some(States::Card(states)) => {
                    Start::CardStates(states.at(0), 1 << states_log, log_rows - states_log)
                }
            };
            let next = self.run(1 << log_rows, &start, &steps, threads);
            if let Some(States::Card(before)) = states.take() {
                card::device()?.session_for(For::Hashing)?.release(before);
            }
            states = Some(next?);
            states_log = log_rows;
            first += run;
        }
        let states = states.expect("there is a column, and so a run");
        let keep = self.pairs_on_card(leaves);
        if states_log == lifting_log_size {
            return self.hashes_of(states, leaves, keep, threads);
        }

        // The largest column is smaller than the tree: each of the hashes
        // is the hash of a run of leaves.
        let log_ratio = lifting_log_size - states_log;
        let states = match states {
            States::Card(states) => match self.lift_states(&states, leaves, log_ratio) {
                Ok(Some(lifted)) => {
                    return self.hashes_of(States::Card(lifted), leaves, keep, threads)
                }
                // No kernel lifts them there: they are fetched, as any
                // device's hashes are, and lifted here.
                Ok(None) => {
                    self.hashes_of(States::Card(states), 1 << states_log, false, threads)?
                }
                Err(why) => {
                    card::device()?.session_for(For::Hashing)?.release(states);
                    return Err(why);
                }
            },
            States::Host(states) => {
                self.hashes_of(States::Host(states), 1 << states_log, false, threads)?
            }
        }
        .0;
        let mut hashes = vec![Blake2sHash::default(); leaves];
        let copy = |from: usize, into: &mut [Blake2sHash]| {
            for (offset, hash) in into.iter_mut().enumerate() {
                *hash = states[lifted(from + offset, log_ratio)];
            }
        };
        let each = leaves.div_ceil(threads.clamp(1, (leaves >> 14).max(1)));
        if each == leaves {
            copy(0, &mut hashes);
        } else {
            std::thread::scope(|scope| {
                for (group, into) in hashes.chunks_mut(each).enumerate() {
                    let copy = &copy;
                    scope.spawn(move || copy(group * each, into));
                }
            });
        }
        Ok((hashes, None))
    }

    /// The states of a tree's largest columns, which are on a card, lifted
    /// there to the tree's `leaves` leaves, `2^log_ratio` times as many: by
    /// the device's lifts, if it has them for these leaves. The states it
    /// is given are given back once they are lifted, and not otherwise.
    fn lift_states(
        &self,
        states: &card::Buffer,
        leaves: usize,
        log_ratio: u32,
    ) -> Result<Option<card::Buffer>, String> {
        let kernel_for = |left: usize| {
            self.device_lifts
                .range(..=(left.ilog2(), u32::MAX, usize::MAX))
                .rev()
                .map(|(key, _)| key.0)
                .find_map(|log_rows| {
                    let lift = self.lift_kernel(log_rows, log_ratio, STATE_WORDS)?;
                    Some((log_rows, lift))
                })
        };
        // Every launch's rows are found before any is launched: the leaves
        // are a power of two, and so is what each kernel writes.
        let mut launches = Vec::new();
        let mut at = 0;
        while at < leaves {
            let Some((log_rows, lift)) = kernel_for(leaves - at) else {
                return Ok(None);
            };
            launches.push((at, lift));
            at += 1 << log_rows;
        }
        let mut session = card::device()?.session_for(For::Hashing)?;
        let lifted_to = session.buffer(STATE_WORDS * leaves)?;
        let done = launches.into_iter().try_for_each(|(at, lift)| {
            let from = states.at(STATE_WORDS * lifted(at, log_ratio));
            session.launch(lift, &[lifted_to.at(STATE_WORDS * at), from])
        });
        if let Err(why) = done {
            session.release(lifted_to);
            return Err(why);
        }
        self.device_work.fetch_add(leaves as u64, Ordering::Relaxed);
        Ok(Some(lifted_to))
    }

    /// The next layer of a Merkle tree: hash `i` is the BLAKE2s hash of
    /// hashes `2i` and `2i + 1` of `layer`, 64 bytes.
    pub fn blake2s_next_layer(
        &self,
        layer: &[Blake2sHash],
        threads: usize,
    ) -> Result<Vec<Blake2sHash>, String> {
        let (hashes, _) = self.blake2s_next_layer_of(layer, None, threads)?;
        Ok(hashes)
    }

    /// [`KernelPack::blake2s_next_layer`], of a layer that may be on a
    /// device as well: `on_device` is `layer` there, as the call that made
    /// the layer returned it. A device with the kernels for it makes the
    /// next layer from the layer where it lies, or sends the layer first if
    /// it is not there, and the hashes are fetched. They are returned on
    /// the device too, where the layer above them can be made there.
    pub fn blake2s_next_layer_of(
        &self,
        layer: &[Blake2sHash],
        on_device: Option<&CardWords>,
        threads: usize,
    ) -> Result<(Vec<Blake2sHash>, Option<CardWords>), String> {
        self.needs_blake2s()?;
        if layer.len() < 2 || !layer.len().is_power_of_two() {
            return Err(format!(
                "a layer of {} hashes has no next layer",
                layer.len()
            ));
        }
        let rows = layer.len() / 2;
        let words = words_of(layer);
        let keep = self.pairs_on_card(rows);
        if self.pairs_on_card(layer.len()) {
            let states = self.card_layer(words, on_device, rows)?;
            return self.hashes_of(States::Card(states), rows, keep, threads);
        }
        let step = Step {
            message: Message::Pairs(words),
            counter: BLOCK_BYTES as u32,
            last: true,
        };
        let states = self.run(rows, &Start::Initial, &[step], threads)?;
        self.hashes_of(states, rows, false, threads)
    }

    /// A layer's `rows` hashes on a card, each made of two of the layer
    /// below where those lie there: `below` are that layer's words, which
    /// are sent first unless `on_card` is the layer.
    fn card_layer(
        &self,
        below: &[u32],
        on_card: Option<&CardWords>,
        rows: usize,
    ) -> Result<card::Buffer, String> {
        self.compressions[1].fetch_add(rows as u64, Ordering::Relaxed);
        let card = card::device()?;
        let mut session = card.session_for(For::Hashing)?;
        let mut held: Vec<card::Buffer> = Vec::with_capacity(2);
        let done = (|| -> Result<(), String> {
            held.push(session.buffer(STATE_WORDS * rows)?);
            let read = match on_card {
                Some(there) if there.words() == below.len() => there.buffer().at(0),
                Some(there) => {
                    return Err(format!(
                        "a layer of {} words that is on the device as {}",
                        below.len(),
                        there.words()
                    ))
                }
                None => {
                    held.push(session.buffer(below.len())?);
                    session.send(&held[1], 0, below)?;
                    held[1].at(0)
                }
            };
            let parameters = session.constant("the parameters of a pair of hashes", 2, || {
                vec![BLOCK_BYTES as u32, u32::MAX]
            })?;
            let mut at = 0;
            while at < rows {
                let (&log_rows, pairs) = self
                    .device_pairs
                    .range(..=(rows - at).ilog2())
                    .next_back()
                    .ok_or("rows that no kernel of the device's fits")?;
                let block = 1usize << log_rows;
                let initial = session.constant(
                    "the state a hash starts from",
                    STATE_WORDS * block,
                    || INITIAL_STATE.repeat(block),
                )?;
                let mut addresses = vec![held[0].at(STATE_WORDS * at)];
                addresses.extend(pairs.order.iter().map(|&input| match input {
                    PAIR_STATE => initial,
                    PAIR_MESSAGE => read.further(BLOCK_WORDS * at),
                    _ => parameters,
                }));
                session.launch(&pairs.kernel, &addresses)?;
                at += block;
            }
            Ok(())
        })();
        let mut held = held.into_iter();
        let states = held.next();
        for buffer in held {
            session.release(buffer);
        }
        self.device_work.fetch_add(rows as u64, Ordering::Relaxed);
        match (done.and_then(|()| card.failure()), states) {
            (Ok(()), Some(states)) => Ok(states),
            (done, states) => {
                if let Some(buffer) = states {
                    session.release(buffer);
                }
                Err(done.err().unwrap_or_else(|| "no buffer was taken".into()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every lift a device's pack has, against the proof library's lifting
    /// done here: a row of the larger column is the row [`lifted`] names of
    /// the smaller, word for word.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says. Without
    /// one there is no lift to run.
    #[test]
    fn a_devices_lifts_are_the_proof_librarys_lifting() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device_lifts.is_empty() {
            eprintln!("no device has a lift: not run");
            return;
        }
        let mut seed = 91u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let card = card::device().unwrap();
        for (&(log_rows, log_ratio, width), lift) in &pack.device_lifts {
            let rows = 1usize << log_rows;
            let values: Vec<u32> = (0..width << (log_rows - log_ratio))
                .map(|_| next())
                .collect();
            let mut ours = vec![0xDEAD_BEEFu32; width * rows];
            {
                let mut session = card.session().unwrap();
                let from = session.buffer(values.len()).unwrap();
                let into = session.buffer(ours.len()).unwrap();
                session.send(&from, 0, &values).unwrap();
                session.launch(lift, &[into.at(0), from.at(0)]).unwrap();
                session.fetch(&into, 0, &mut ours).unwrap();
                session.release(from);
                session.release(into);
            }
            let theirs: Vec<u32> = (0..rows)
                .flat_map(|row| {
                    let source = width * lifted(row, log_ratio);
                    values[source..source + width].iter().copied()
                })
                .collect();
            assert!(
                ours == theirs,
                "rows of {width} words lifted by 2^{log_ratio} to 2^{log_rows}"
            );
            // The same kernel is the lift by any greater ratio, when it is
            // the one that reads a single pair of rows.
            if log_ratio + 1 == log_rows {
                for greater in [log_rows, log_rows + 3] {
                    assert!(std::ptr::eq(
                        pack.lift_kernel(log_rows, greater, width).unwrap(),
                        lift
                    ));
                    for row in 0..rows {
                        assert_eq!(lifted(row, greater), lifted(row, log_ratio));
                    }
                }
            }
        }
    }
}
