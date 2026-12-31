//! The lookup argument's columns, on the kernels tinygrad wrote for them.
//!
//! A table's interaction columns are running sums of fractions, one
//! fraction for each of the table's entries at each row: the entry's
//! multiplicity over its values combined with the proof's lookup elements.
//! The proof library's `LogupTraceGenerator` makes them for its SIMD
//! backend; here they are made by three kernels:
//!
//! - [`KernelPack::lookup_fractions`]: a column of the running sum across a
//!   row, from one entry or two and the column before;
//! - [`KernelPack::sum_rows`]: the sum of a column over its rows, which for
//!   the last column is the table's claimed sum;
//! - [`KernelPack::prefix_sum`]: the last column's running sum down the
//!   rows, in the table's own order.
//!
//! This file hands them a column a block of rows at a time, moves each
//! entry's values to where a kernel reads them, and finds a row's place in a
//! column that is stored in bit-reversed order. It does no arithmetic.
//!
//! **On a device** a table's fractions are made for all its columns in one
//! call, and left there: [`KernelPack::lookup_columns_on_device`]. The
//! entries' columns are sent once, and the copies and fills that put a
//! launch's values where the kernel reads them are the device's driver's.
//! The two sums are the CPU's kernels' still: the last column is fetched
//! for them.

use std::sync::atomic::Ordering;

use stwo::core::utils::{bit_reverse_index, coset_index_to_circle_domain_index};

use super::card;
use super::opening::{spread, Held, Lending};
use super::resident::{self, CardColumn, Layout};
use super::secure::{copy_out, in_runs_of, order_of, MAX_DEVICE_LOG_ROWS, MIN_SECURE_LOG_ROWS};
use super::traffic::For;
use super::{ArgumentJson, KernelJson, KernelPack, Shared, Wanted};

/// A value of the extension field is four of the base field.
const COORDINATES: usize = 4;

/// The most values an entry has: what the prover's relation combines.
pub const LOOKUP_TUPLE: usize = 6;

/// What a kernel reads of an entry at a row: its values, and its
/// multiplicity.
const WIDTH: usize = LOOKUP_TUPLE + 1;

/// The words of the lookup elements a kernel is given: the six powers and
/// then `z`, four coordinates each.
pub const LOOKUP_ELEMENTS: usize = COORDINATES * WIDTH;

/// The rows a kernel of fractions or of a sum does in a call, as powers of
/// two, the largest first.
const BLOCK_LOG_ROWS: [u32; 3] = [12, 8, 4];

/// The rows a kernel of the running sum does in a call, the larger first:
/// 32, and 16 for a table of 16 rows.
const PREFIX_LOG_ROWS: [u32; 2] = [5, 4];

/// The fewest rows a thread is started for, as a power of two: a row of
/// fractions is some two hundred products.
const THREAD_LOG_ROWS: u32 = 11;

/// The most stretches a running sum is cut into, which is the rows of the
/// smallest kernel of a running sum: the stretches' ends are summed by it.
const STRETCHES: usize = 1 << MIN_SECURE_LOG_ROWS;

/// The fewest rows of a stretch, as a power of two.
const STRETCH_LOG_ROWS: u32 = 13;

/// The field's modulus.
const P: u32 = (1 << 31) - 1;

/// One value of an entry: the same at every row, or a column's.
#[derive(Clone, Copy)]
pub enum LookupValue<'a> {
    Constant(u32),
    Column(&'a [u32]),
}

/// An entry's multiplicity at each row: one, a column's value, or its
/// negative.
#[derive(Clone, Copy)]
pub enum Multiplicity<'a> {
    One,
    Column(&'a [u32]),
    Negated(&'a [u32]),
}

/// One entry of a table's lookup argument.
pub struct LookupEntry<'a> {
    pub multiplicity: Multiplicity<'a>,
    /// Its values, six at most, in the order the relation combines them.
    pub values: Vec<LookupValue<'a>>,
}

const FRACTIONS: &str = "column of fractions";

fn block_rows(kernel: &KernelJson, sizes: &[u32], what: &str) -> Result<usize, String> {
    let (name, log_rows) = (&kernel.function, kernel.log_size);
    // A device's fractions are for blocks of its own sizes. It has no sums:
    // a record of one is refused as that when its pack is attached.
    let fits = if kernel.on_device && what == FRACTIONS {
        (MIN_SECURE_LOG_ROWS..=MAX_DEVICE_LOG_ROWS).contains(&log_rows)
    } else {
        sizes.contains(&log_rows)
    };
    if !fits || kernel.layer.is_some() {
        return Err(format!(
            "{name}: no {what} of 2^{log_rows} rows, and none has a layer"
        ));
    }
    Ok(1 << log_rows)
}

/// What a kernel of fractions' manifest entry is, if it is one this prover
/// can launch. How many entries it adds up is how many signs it takes.
pub(super) fn fractions_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let rows = block_rows(kernel, &BLOCK_LOG_ROWS, FRACTIONS)?;
    let name = &kernel.function;
    let entries = kernel
        .arguments
        .iter()
        .find(|argument| argument.role == "signs")
        .map_or(0, |argument| argument.size);
    if !(1..=2).contains(&entries) {
        return Err(format!(
            "{name}: no column of {entries} entries' fractions; they are of 1 and of 2"
        ));
    }
    let takes = [
        ArgumentJson::uint32("previous", COORDINATES * rows),
        ArgumentJson::uint32("values", WIDTH * entries * rows),
        ArgumentJson::uint32("elements", LOOKUP_ELEMENTS),
        ArgumentJson::uint32("signs", entries),
    ];
    let order = order_of(kernel, COORDINATES * rows, &takes).ok_or_else(|| {
        format!("{name} does not take what a column of {entries} entries' fractions takes")
    })?;
    Ok((
        Wanted::Fractions(kernel.log_size, entries, order),
        format!("the fractions of {entries} entries over {rows} rows"),
    ))
}

/// What a kernel of a sum over rows' manifest entry is, if it is one this
/// prover can launch.
pub(super) fn sum_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let rows = block_rows(kernel, &BLOCK_LOG_ROWS, "sum of rows")?;
    let takes = [
        ArgumentJson::uint32("carry", COORDINATES),
        ArgumentJson::uint32("values", COORDINATES * rows),
    ];
    let name = &kernel.function;
    let order = order_of(kernel, COORDINATES, &takes)
        .ok_or_else(|| format!("{name} does not take what a sum of {rows} rows takes"))?;
    Ok((
        Wanted::SumRows(kernel.log_size, order),
        format!("the sum of {rows} rows"),
    ))
}

/// What a kernel of a running sum's manifest entry is, if it is one this
/// prover can launch.
pub(super) fn prefix_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let rows = block_rows(kernel, &PREFIX_LOG_ROWS, "running sum")?;
    let takes = [
        ArgumentJson::uint32("carry", COORDINATES),
        ArgumentJson::uint32("values", COORDINATES * rows),
        ArgumentJson::uint32("shift", COORDINATES),
    ];
    let name = &kernel.function;
    let order = order_of(kernel, COORDINATES * rows, &takes)
        .ok_or_else(|| format!("{name} does not take what a running sum of {rows} rows takes"))?;
    Ok((
        Wanted::PrefixSum(kernel.log_size, order),
        format!("the running sum of {rows} rows"),
    ))
}

/// A column's rows as a number a kernel here can do: a power of two, 16 at
/// least, the same in each coordinate.
fn rows_of(column: &[&[u32]; COORDINATES], what: &str) -> Result<usize, String> {
    let rows = column[0].len();
    let fits = rows.is_power_of_two() && rows >= 1 << MIN_SECURE_LOG_ROWS;
    if !fits || column.iter().any(|coordinate| coordinate.len() != rows) {
        return Err(format!(
            "{what} of {rows} rows: a power of two of them, 16 at least, in each coordinate"
        ));
    }
    Ok(rows)
}

/// The largest block of `sizes` that fits `rows`, as a power of two.
fn block_log(rows: usize, sizes: &[u32]) -> u32 {
    let log_rows = rows.ilog2();
    sizes
        .iter()
        .copied()
        .find(|&log_block| log_block <= log_rows)
        .expect("a column of 16 rows or more")
}

/// A block of a column's four coordinates, one after another, into `into`.
fn gather(column: &[&[u32]; COORDINATES], rows: std::ops::Range<usize>, into: &mut [u32]) {
    let block = rows.len();
    for (c, coordinate) in column.iter().enumerate() {
        into[c * block..(c + 1) * block].copy_from_slice(&coordinate[rows.clone()]);
    }
}

impl KernelPack {
    /// Whether the pack has every kernel of the lookup argument's columns.
    pub fn has_lookup(&self) -> bool {
        BLOCK_LOG_ROWS.into_iter().all(|log_rows| {
            (1..=2).all(|entries| self.fractions.contains_key(&(log_rows, entries)))
                && self.sums_of_rows.contains_key(&log_rows)
        }) && PREFIX_LOG_ROWS
            .into_iter()
            .all(|log_rows| self.prefix_sums.contains_key(&log_rows))
    }

    /// How much this pack's kernels have done of each: rows of an entry's
    /// fractions; rows summed; and rows of a running sum.
    pub fn lookup_rows(&self) -> (u64, u64, u64) {
        let [fractions, summed, running] = &self.lookup_rows;
        (
            fractions.load(Ordering::Relaxed),
            summed.load(Ordering::Relaxed),
            running.load(Ordering::Relaxed),
        )
    }

    /// At each row of `column`: the fractions of `entries`, one or two,
    /// plus `previous`, the column before, if there is one.
    ///
    /// `column` is the four coordinates of a column of the extension field,
    /// a power of two of at least 16 rows, and what is written is below P.
    /// An entry's columns and `previous` have as many rows, values in
    /// `[0, P]`; a constant is below P. `elements` are the relation's six
    /// powers and then its `z`, four words each, below P.
    pub fn lookup_fractions(
        &self,
        entries: &[LookupEntry<'_>],
        elements: &[u32; LOOKUP_ELEMENTS],
        previous: Option<[&[u32]; COORDINATES]>,
        column: [&mut [u32]; COORDINATES],
        threads: usize,
    ) -> Result<(), String> {
        let rows = rows_of(&column.each_ref().map(|c| &**c), "a column of fractions")?;
        if !(1..=2).contains(&entries.len()) {
            return Err(format!(
                "a column of {} entries' fractions: it is of one or of two",
                entries.len()
            ));
        }
        for entry in entries {
            if entry.values.len() > LOOKUP_TUPLE {
                return Err(format!(
                    "an entry of {} values: the relation combines {LOOKUP_TUPLE} at most",
                    entry.values.len()
                ));
            }
            let columns = entry.values.iter().filter_map(|value| match value {
                LookupValue::Column(of) => Some(*of),
                LookupValue::Constant(_) => None,
            });
            let multiplicity = match entry.multiplicity {
                Multiplicity::One => None,
                Multiplicity::Column(of) | Multiplicity::Negated(of) => Some(of),
            };
            if columns.chain(multiplicity).any(|of| of.len() != rows) {
                return Err(format!(
                    "an entry's column is not of the {rows} rows of its fractions"
                ));
            }
        }
        if previous.is_some_and(|before| before.iter().any(|c| c.len() != rows)) {
            return Err(format!(
                "the column before is not of the {rows} rows of this one"
            ));
        }
        let found = super::secure::block_log(rows, |log_block| {
            self.fractions.contains_key(&(log_block, entries.len()))
        });
        let Some(log_block) = found else {
            return Err(format!(
                "the kernel pack has no column of {} entries' fractions that fits {rows} rows: \
                 write the kernels again",
                entries.len()
            ));
        };
        let kernel = &self.fractions[&(log_block, entries.len())];
        let block = 1usize << log_block;
        let signs: Vec<u32> = entries
            .iter()
            .map(|entry| match entry.multiplicity {
                Multiplicity::Negated(_) => P - 1,
                _ => 1,
            })
            .collect();
        let out = Shared(column.map(|coordinate| coordinate.as_mut_ptr()));
        in_runs_of(rows / block, rows >> THREAD_LOG_ROWS, threads, |run| {
            let mut wrote = vec![0u32; COORDINATES * block];
            let mut before = vec![0u32; COORDINATES * block];
            let mut values = vec![0u32; WIDTH * entries.len() * block];
            for index in run {
                let rows = block * index..block * (index + 1);
                if let Some(previous) = &previous {
                    gather(previous, rows.clone(), &mut before);
                }
                // Each entry's six values and then its multiplicity, a
                // block of rows each: a value it does not have is zero.
                let mut places = values.chunks_exact_mut(block);
                for entry in entries {
                    for slot in 0..LOOKUP_TUPLE {
                        let into = places.next().expect("a place for each value");
                        match entry.values.get(slot) {
                            Some(LookupValue::Column(of)) => {
                                into.copy_from_slice(&of[rows.clone()])
                            }
                            Some(LookupValue::Constant(value)) => into.fill(*value),
                            None => into.fill(0),
                        }
                    }
                    let into = places.next().expect("a place for the multiplicity");
                    match entry.multiplicity {
                        Multiplicity::One => into.fill(1),
                        Multiplicity::Column(of) | Multiplicity::Negated(of) => {
                            into.copy_from_slice(&of[rows.clone()])
                        }
                    }
                }
                let inputs = [
                    before.as_ptr(),
                    values.as_ptr(),
                    elements.as_ptr(),
                    signs.as_ptr(),
                ];
                // SAFETY: the kernel reads four blocks of the column
                // before, seven blocks for each entry, the 28 words of the
                // elements and a sign for each entry, and writes four
                // blocks, which is what its manifest said and `open`
                // checked: the buffers are of those lengths. The block's
                // place in each coordinate is this thread's alone, and the
                // column is borrowed uniquely for the whole of this call.
                unsafe {
                    kernel.call(wrote.as_mut_ptr(), &inputs);
                    copy_out(&wrote, out.get(), rows.start, block);
                }
            }
        });
        self.lookup_rows[0].fetch_add((rows * entries.len()) as u64, Ordering::Relaxed);
        self.device_done(kernel.on_device(), rows * entries.len())
    }

    /// The rows of a launch of the device's fractions for columns of `rows`
    /// rows, as a power of two, if it has them for columns of one entry and
    /// of two.
    fn fractions_block(&self, rows: usize) -> Option<u32> {
        self.device_block(rows, |log_block| {
            (1..=2).all(|entries| {
                self.fractions
                    .get(&(log_block, entries))
                    .is_some_and(|kernel| kernel.on_device())
            })
        })
    }

    /// Whether the device makes the fractions of a table of `rows` rows and
    /// leaves them there: [`KernelPack::lookup_columns_on_device`].
    pub fn device_fractions(&self, rows: usize) -> bool {
        self.fractions_block(rows).is_some()
    }

    /// [`KernelPack::lookup_fractions`] for every column of a table at
    /// once, on the device: each of `columns` is the entries of one column,
    /// one or two, and its fractions are added to the column before it.
    /// Returns the four coordinates of each, left on the device.
    ///
    /// An entry's columns are in the prover's memory, where the prover
    /// built them, and each is sent once for the table, however many
    /// entries read it. A launch's rows of each value are copied on the
    /// device to where the kernel reads them, and a value that is the same
    /// at every row is filled in. Nothing is fetched.
    pub fn lookup_columns_on_device(
        &self,
        columns: &[&[LookupEntry<'_>]],
        elements: &[u32; LOOKUP_ELEMENTS],
        rows: usize,
    ) -> Result<Vec<[CardColumn; COORDINATES]>, String> {
        if !rows.is_power_of_two() || rows < 1 << MIN_SECURE_LOG_ROWS {
            return Err(format!(
                "columns of fractions of {rows} rows: a power of two of them, 16 at least"
            ));
        }
        for entries in columns {
            if !(1..=2).contains(&entries.len()) {
                return Err(format!(
                    "a column of {} entries' fractions: it is of one or of two",
                    entries.len()
                ));
            }
            for entry in entries.iter() {
                if entry.values.len() > LOOKUP_TUPLE {
                    return Err(format!(
                        "an entry of {} values: the relation combines {LOOKUP_TUPLE} at most",
                        entry.values.len()
                    ));
                }
            }
        }
        // Every column an entry reads, once.
        let mut read: Vec<&[u32]> = Vec::new();
        let of_entries = columns.iter().flat_map(|entries| entries.iter());
        for entry in of_entries {
            let values = entry.values.iter().filter_map(|value| match value {
                LookupValue::Column(of) => Some(*of),
                LookupValue::Constant(_) => None,
            });
            let multiplicity = match entry.multiplicity {
                Multiplicity::One => None,
                Multiplicity::Column(of) | Multiplicity::Negated(of) => Some(of),
            };
            for of in values.chain(multiplicity) {
                if of.len() != rows {
                    return Err(format!(
                        "an entry's column is not of the {rows} rows of its fractions"
                    ));
                }
                if !read.iter().any(|known| std::ptr::eq(*known, of)) {
                    read.push(of);
                }
            }
        }
        let Some(log_block) = self.fractions_block(rows) else {
            return Err(format!(
                "the device has no columns of entries' fractions that fit {rows} rows"
            ));
        };
        let block = 1usize << log_block;
        let card = card::device()?;
        let session = &mut card.session_for(For::Lookup)?;
        // What the entries read is lent for the call, where the device
        // takes it, and sent where it does not.
        let mut lending = Lending::new(session);
        let mut held = Held::default();
        let mut there = Vec::with_capacity(read.len());
        for of in &read {
            there.push(match lending.lend(of) {
                Some(lent) => lent,
                None => {
                    let which = held.sent(lending.session(), of)?;
                    held.at(which, 0)
                }
            });
        }
        let session = lending.session();
        let at = |of: &[u32]| {
            let which = read.iter().position(|known| std::ptr::eq(*known, of));
            there[which.expect("every column was sent above")]
        };
        let elements = held.sent(session, elements)?;
        // Each column's signs at a place of its own, sixteen words on from
        // the one before: see the constants of FRI's quotient.
        const APART: usize = 16;
        let mut signs = vec![0u32; APART * columns.len().max(1)];
        for (into, entries) in signs.chunks_exact_mut(APART).zip(columns) {
            for (sign, entry) in into.iter_mut().zip(entries.iter()) {
                *sign = match entry.multiplicity {
                    Multiplicity::Negated(_) => P - 1,
                    _ => 1,
                };
            }
        }
        let signs = held.sent(session, &signs)?;
        let before = held.take(session, COORDINATES * block)?;
        let wrote = held.take(session, COORDINATES * block)?;
        let values = held.take(session, WIDTH * 2 * block)?;
        let mut made: Vec<[usize; COORDINATES]> = Vec::with_capacity(columns.len());
        for (index, entries) in columns.iter().enumerate() {
            let kernel = &self.fractions[&(log_block, entries.len())];
            let mut mine = [0; COORDINATES];
            for which in &mut mine {
                *which = held.take_column(session, rows)?;
            }
            let into = mine.map(|which| held.at(which, 0));
            let previous = made.last().map(|last| last.map(|which| held.at(which, 0)));
            for first in (0..rows).step_by(block) {
                // The column before, a launch's rows of each coordinate; or
                // nothing, for the first.
                match previous {
                    Some(previous) => {
                        for (c, coordinate) in previous.into_iter().enumerate() {
                            session.copy(
                                held.at(before, c * block),
                                coordinate.further(first),
                                block,
                            )?;
                        }
                    }
                    None => session.fill(held.at(before, 0), 0, COORDINATES * block)?,
                }
                // Each entry's six values and then its multiplicity, a
                // launch's rows of each: a value it does not have is zero.
                let mut place = 0;
                for entry in entries.iter() {
                    for slot in 0..LOOKUP_TUPLE {
                        let into = held.at(values, place * block);
                        match entry.values.get(slot) {
                            Some(LookupValue::Column(of)) => {
                                session.copy(into, at(of).further(first), block)?
                            }
                            Some(LookupValue::Constant(value)) => {
                                session.fill(into, *value, block)?
                            }
                            None => session.fill(into, 0, block)?,
                        }
                        place += 1;
                    }
                    let into = held.at(values, place * block);
                    match entry.multiplicity {
                        Multiplicity::One => session.fill(into, 1, block)?,
                        Multiplicity::Column(of) | Multiplicity::Negated(of) => {
                            session.copy(into, at(of).further(first), block)?
                        }
                    }
                    place += 1;
                }
                let inputs = [
                    held.at(before, 0),
                    held.at(values, 0),
                    held.at(elements, 0),
                    held.at(signs, APART * index),
                ];
                kernel.launch(session, held.at(wrote, 0), &inputs)?;
                spread(session, into, held.at(wrote, 0), first, block)?;
            }
            made.push(mine);
        }
        let kept: Vec<[CardColumn; COORDINATES]> = made
            .into_iter()
            .map(|mine| mine.map(|which| CardColumn::keep(session, held.kept(which), Layout::Held)))
            .collect();
        drop(held);
        resident::settle(session)?;
        let entries: usize = columns.iter().map(|entries| entries.len()).sum();
        self.lookup_rows[0].fetch_add((rows * entries) as u64, Ordering::Relaxed);
        self.device_tables[1].fetch_add(1, Ordering::Relaxed);
        self.device_done(true, rows * entries)?;
        Ok(kept)
    }

    /// The sum of `column` over its rows: the four coordinates of a value
    /// of the extension field, each below P.
    pub fn sum_rows(&self, column: [&[u32]; COORDINATES]) -> Result<[u32; COORDINATES], String> {
        let sum = self.sum_of_rows(column)?;
        self.lookup_rows[1].fetch_add(column[0].len() as u64, Ordering::Relaxed);
        Ok(sum)
    }

    /// [`KernelPack::sum_rows`], not counted among the lookup argument's
    /// rows: the same sum for another driver.
    pub(super) fn sum_of_rows(
        &self,
        column: [&[u32]; COORDINATES],
    ) -> Result<[u32; COORDINATES], String> {
        let rows = rows_of(&column, "a sum over rows")?;
        let log_block = block_log(rows, &BLOCK_LOG_ROWS);
        let Some(kernel) = self.sums_of_rows.get(&log_block) else {
            return Err(format!(
                "the kernel pack has no sum of 2^{log_block} rows: write the kernels again"
            ));
        };
        let block = 1usize << log_block;
        let mut values = vec![0u32; COORDINATES * block];
        // Two places for the sum, written in turn: what a kernel writes is
        // never what it reads.
        let mut sums = [[0u32; COORDINATES]; 2];
        let mut held = 0;
        for index in 0..rows / block {
            gather(&column, block * index..block * (index + 1), &mut values);
            let (one, other) = sums.split_at_mut(1);
            let (carry, into) = if held == 0 {
                (&one[0], &mut other[0])
            } else {
                (&other[0], &mut one[0])
            };
            // SAFETY: the kernel reads four of the carry and four blocks of
            // values and writes four words, which is what its manifest said
            // and `open` checked; the two sums are two buffers.
            unsafe { kernel.call(into.as_mut_ptr(), &[carry.as_ptr(), values.as_ptr()]) };
            held = 1 - held;
        }
        Ok(sums[held])
    }

    /// Makes `column` its own running sum down the rows, each row less
    /// `shift`: at a row, the sum of every row's value up to and with its
    /// own, less `shift` for each.
    ///
    /// The rows are taken in the table's own order, and `column` is stored
    /// as the proof library stores a column, in the bit-reversed order of a
    /// circle domain: a power of two of at least 16 rows, values in
    /// `[0, P]`. What is written is below P. `shift` is below P.
    ///
    /// A sum down the rows is one row after another. With threads to spare
    /// a long column is cut into stretches: each is first summed from
    /// nothing, only to learn what it ends on; the stretches' ends are
    /// summed in turn, which is what each begins from; and then each is
    /// summed again from there, and written.
    pub fn prefix_sum(
        &self,
        column: [&mut [u32]; COORDINATES],
        shift: [u32; COORDINATES],
        threads: usize,
    ) -> Result<(), String> {
        let rows = rows_of(&column.each_ref().map(|c| &**c), "a running sum")?;
        let log_rows = rows.ilog2();
        let log_block = block_log(rows, &PREFIX_LOG_ROWS);
        let (Some(kernel), Some(of_ends)) = (
            self.prefix_sums.get(&log_block),
            self.prefix_sums.get(&MIN_SECURE_LOG_ROWS),
        ) else {
            return Err(format!(
                "the kernel pack has no running sum of 2^{log_block} rows: write the kernels again"
            ));
        };
        let block = 1usize << log_block;
        // Where a row of the table is in the stored column.
        let place = |row: usize| {
            bit_reverse_index(coset_index_to_circle_domain_index(row, log_rows), log_rows)
        };
        let out = Shared(column.map(|coordinate| coordinate.as_mut_ptr()));
        // A stretch of rows summed from `carry`, a block after another:
        // what it ends on, and each row's sum written if `write`.
        let stretch = |rows: std::ops::Range<usize>, mut carry: [u32; COORDINATES], write: bool| {
            let mut values = vec![0u32; COORDINATES * block];
            let mut wrote = vec![0u32; COORDINATES * block];
            for first in rows.step_by(block) {
                for (c, coordinate) in out.get().into_iter().enumerate() {
                    for (into, row) in values[c * block..(c + 1) * block].iter_mut().zip(first..) {
                        // SAFETY: a row's place is below the column's
                        // length. The stretches' rows are apart and so are
                        // their places, so no other thread writes this one
                        // while it is read; the column is borrowed uniquely
                        // for the whole of this call.
                        *into = unsafe { *coordinate.add(place(row)) };
                    }
                }
                // SAFETY: the kernel reads four of the carry, four blocks
                // of values and four of the shift, and writes four blocks,
                // which is what its manifest said and `open` checked.
                unsafe {
                    kernel.call(
                        wrote.as_mut_ptr(),
                        &[carry.as_ptr(), values.as_ptr(), shift.as_ptr()],
                    )
                };
                for (c, coordinate) in out.get().into_iter().enumerate() {
                    let sums = &wrote[c * block..(c + 1) * block];
                    if write {
                        for (sum, row) in sums.iter().zip(first..) {
                            // SAFETY: as for the read above: this
                            // stretch's places are this thread's alone.
                            unsafe { *coordinate.add(place(row)) = *sum };
                        }
                    }
                    // The block ends on what the next begins from.
                    carry[c] = sums[block - 1];
                }
            }
            carry
        };

        // As many stretches as there are threads for, a power of two of
        // them and sixteen at most, each of 2^13 rows or more.
        let most = threads.clamp(1, STRETCHES).min(rows >> STRETCH_LOG_ROWS);
        let stretches = if most <= 1 { 1 } else { 1usize << most.ilog2() };
        if stretches == 1 {
            stretch(0..rows, [0; COORDINATES], true);
        } else {
            let each = rows / stretches;
            let on_each = |begins: &[[u32; COORDINATES]], write: bool| -> Vec<[u32; COORDINATES]> {
                std::thread::scope(|scope| {
                    let running: Vec<_> = begins
                        .iter()
                        .enumerate()
                        .map(|(index, &carry)| {
                            let stretch = &stretch;
                            scope.spawn(move || {
                                stretch(each * index..each * (index + 1), carry, write)
                            })
                        })
                        .collect();
                    running
                        .into_iter()
                        .map(|thread| thread.join().expect("a stretch of a running sum"))
                        .collect()
                })
            };
            let ends = on_each(&vec![[0; COORDINATES]; stretches], false);
            // What each stretch begins from: the running sum of the ends of
            // those before it, by the kernel of sixteen rows, with nothing
            // taken from each.
            let mut values = [0u32; COORDINATES * STRETCHES];
            for (index, end) in ends.iter().enumerate() {
                for (c, &word) in end.iter().enumerate() {
                    values[c * STRETCHES + index] = word;
                }
            }
            let mut summed = [0u32; COORDINATES * STRETCHES];
            let nothing = [0u32; COORDINATES];
            // SAFETY: the kernel of sixteen rows reads four of the carry,
            // sixty-four values and four of the shift and writes sixty-four
            // words, which is what its manifest said and `open` checked.
            unsafe {
                of_ends.call(
                    summed.as_mut_ptr(),
                    &[nothing.as_ptr(), values.as_ptr(), nothing.as_ptr()],
                )
            };
            let begins: Vec<[u32; COORDINATES]> = (0..stretches)
                .map(|index| match index {
                    0 => nothing,
                    _ => std::array::from_fn(|c| summed[c * STRETCHES + index - 1]),
                })
                .collect();
            on_each(&begins, true);
        }
        self.lookup_rows[2].fetch_add(rows as u64, Ordering::Relaxed);
        Ok(())
    }
}
