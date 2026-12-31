//! What follows a commitment, from columns where they lie on a device.
//!
//! Once a proof's trees are committed, each of their columns is read again:
//! evaluated at a point outside its domain, and added into FRI's quotient,
//! which is then folded layer after layer. `sum.rs` and `secure.rs` do those
//! on columns in the prover's own memory. Here they are done on a device,
//! reading each column where it is and leaving what is made there:
//!
//! - [`KernelPack::weights_on_device`]: a point's weights for a domain, and
//!   [`KernelPack::inner_product_on_device`]: the sum of a column times
//!   them, which is the column at the point. The sum is made in parts on the
//!   device, and the parts are added up by the CPU's kernel for a sum of
//!   rows: what comes back is a few thousand words.
//! - [`KernelPack::accumulate_numerators_on_device`],
//!   [`KernelPack::lift_and_accumulate_on_device`] and
//!   [`KernelPack::combine_quotients_on_device`]: FRI's quotient.
//! - [`KernelPack::fold_on_device`]: a fold of FRI.
//!
//! The kernels are the ones `secure.rs` launches, and two of a device's
//! own, for the weights and the sum in parts. A kernel does a launch's rows
//! and writes the four coordinates of its result one after another into one
//! buffer. A column of the extension field is four columns, a coordinate
//! each, so what a launch wrote is copied to its place in each, on the
//! device: the copies are the driver's, and nothing leaves the device.
//!
//! **A column is asked where it is when its turn comes**, and is held there
//! only while the launches that read it are made: see [`Placed`]. One that
//! is in the prover's memory is sent, for the call alone.
//!
//! Nothing here is arithmetic: every sum and product is a kernel's.

use std::marker::PhantomData;
use std::sync::atomic::Ordering;

use super::blake2s::{fetch_lifted, lifted};
use super::card::{self, Address, Buffer, Session};
use super::resident::{self, CardColumn, Layout, Place, Placed};
use super::secure::{
    block_log, checked_rows, order_of, Fold, MAX_DEVICE_LOG_ROWS, MIN_SECURE_LOG_ROWS,
    NUMERATOR_COLUMNS, QUOTIENT_CONSTANTS,
};
use super::traffic::For;
use super::{ArgumentJson, KernelJson, KernelPack, Wanted};

/// A value of the extension field is four of the base field.
const COORDINATES: usize = 4;

/// The values a weights kernel takes of a point and its domain: the four
/// coordinates of each of the point's two, and of the domain's scale.
pub const WEIGHT_CONSTANTS: usize = 12;

/// The most rows a part of a sum is, as a power of two: see
/// `inner_product_parts` in `python/tinystark/kernels.py`.
const PART_LOG_ROWS: u32 = 8;

/// The fewest parts a launch sums its rows in: the fewest rows the CPU's
/// kernel for a sum of rows adds up.
const MIN_PARTS: usize = 1 << MIN_SECURE_LOG_ROWS;

/// How many words apart the constants of two sample points are on a
/// device, which are fewer words each.
const CONSTANTS_APART: usize = 16;

/// How many parts a launch of `rows` rows sums them in.
const fn parts_of(rows: usize) -> usize {
    let parts = rows >> PART_LOG_ROWS;
    if parts < MIN_PARTS {
        MIN_PARTS
    } else {
        parts
    }
}

/// The rows of a manifest entry for a kernel that is a device's alone, if
/// they are of a launch this prover makes and the entry has no layer.
fn device_rows_of(kernel: &KernelJson, what: &str) -> Result<usize, String> {
    let (name, log_rows) = (&kernel.function, kernel.log_size);
    if !kernel.on_device
        || !(MIN_SECURE_LOG_ROWS..=MAX_DEVICE_LOG_ROWS).contains(&log_rows)
        || kernel.layer.is_some()
    {
        return Err(format!(
            "{name}: no {what} of 2^{log_rows} rows; they are a device's, of \
             2^{MIN_SECURE_LOG_ROWS} to 2^{MAX_DEVICE_LOG_ROWS} rows, and have no layer"
        ));
    }
    Ok(1 << log_rows)
}

/// What a weights kernel's manifest entry is, if it is one this prover can
/// launch.
pub(super) fn weights_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let rows = device_rows_of(kernel, "point's weights")?;
    let takes = [
        ArgumentJson::uint32("x", rows),
        ArgumentJson::uint32("y", rows),
        ArgumentJson::uint32("constants", WEIGHT_CONSTANTS),
    ];
    let name = &kernel.function;
    let order = order_of(kernel, COORDINATES * rows, &takes).ok_or_else(|| {
        format!(
            "{name} does not take what a point's weights of 2^{} rows take",
            kernel.log_size
        )
    })?;
    Ok((
        Wanted::Weights(kernel.log_size, order),
        format!("a point's weights of 2^{} rows", kernel.log_size),
    ))
}

/// What a manifest entry for a sum in parts is, if it is one this prover
/// can launch.
pub(super) fn parts_kernel_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let rows = device_rows_of(kernel, "sum in parts")?;
    let takes = [
        ArgumentJson::uint32("output", COORDINATES * parts_of(rows)),
        ArgumentJson::uint32("values", rows),
        ArgumentJson::uint32("weights", COORDINATES * rows),
    ];
    if kernel.arguments != takes {
        return Err(format!(
            "{} does not take what a sum in parts of 2^{} rows takes",
            kernel.function, kernel.log_size
        ));
    }
    Ok((
        Wanted::Parts(kernel.log_size),
        format!("the sum in parts of 2^{} rows", kernel.log_size),
    ))
}

/// One sample point's part of the quotient, from columns where they are.
pub struct DeviceQuotientTerm<'a> {
    /// As [`super::QuotientTerm::numerators`].
    pub numerators: [&'a dyn Placed; COORDINATES],
    /// As [`super::QuotientTerm::constants`].
    pub constants: [u32; QUOTIENT_CONSTANTS],
}

/// Buffers of the card that a call holds for as long as it runs, and that
/// are no column's. Dropped, each is given back by the next thread to take
/// the card: a call that fails gives back what it held.
///
/// With them, the bytes of the card's memory that the call has taken for
/// columns it will keep: the budget counts a column when it is kept, and
/// room is made for the next with these in mind.
#[derive(Default)]
pub(super) struct Held(Vec<Option<Buffer>>, usize);

impl Held {
    /// `words` values of the card's memory, by a number to ask for them by.
    pub(super) fn take(
        &mut self,
        session: &mut Session<'_>,
        words: usize,
    ) -> Result<usize, String> {
        self.0.push(Some(session.buffer(words)?));
        Ok(self.0.len() - 1)
    }

    /// `words` values for a result that is kept as a column, by a number to
    /// ask for them by: memory of the host's where the device writes a
    /// column there, and else the device's, with room made in the budget
    /// for it and for the columns taken before it
    /// ([`resident::column_buffer`]).
    pub(super) fn take_column(
        &mut self,
        session: &mut Session<'_>,
        words: usize,
    ) -> Result<usize, String> {
        let buffer = resident::column_buffer(session, words, self.1)?;
        if !buffer.is_lent() {
            self.1 += buffer.bytes();
        }
        self.0.push(Some(buffer));
        Ok(self.0.len() - 1)
    }

    /// `values`, sent to a buffer of their size.
    pub(super) fn sent(
        &mut self,
        session: &mut Session<'_>,
        values: &[u32],
    ) -> Result<usize, String> {
        let which = self.take(session, values.len())?;
        session.send(self.buffer(which), 0, values)?;
        Ok(which)
    }

    pub(super) fn buffer(&self, which: usize) -> &Buffer {
        self.0[which]
            .as_ref()
            .expect("held until it is taken to be kept")
    }

    /// Where word `at` of the buffer `which` is.
    pub(super) fn at(&self, which: usize, at: usize) -> Address {
        self.buffer(which).at(at)
    }

    /// The buffer `which`, to be kept past the call.
    pub(super) fn kept(&mut self, which: usize) -> Buffer {
        self.0[which].take().expect("taken once")
    }

    /// Where the first `words` values of a column are on the card: where
    /// they lie, or in a buffer they are sent to now.
    pub(super) fn there(
        &mut self,
        session: &mut Session<'_>,
        place: &Place<'_>,
        words: usize,
    ) -> Result<Address, String> {
        match place {
            Place::Card(pinned) => {
                assert!(pinned.words() >= words && pinned.layout().is(Layout::Held, words));
                Ok(pinned.address())
            }
            Place::Host(values) => {
                let which = self.sent(session, &values[..words])?;
                Ok(self.at(which, 0))
            }
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Ok(card) = card::device() {
            for buffer in self.0.drain(..).flatten() {
                card.drop_later(buffer, None);
            }
        }
    }
}

/// The device, held by a call, with memory of the host's lent to it for as
/// long as the call runs: values a kernel of the call reads where they lie,
/// with nothing sent, on a device whose memory is the host's.
///
/// Dropped, what was lent is given back, which waits for the kernels that
/// read it. The values are borrowed until then, so nothing writes or frees
/// them under a kernel. It is made after the session and whatever else the
/// call holds of the device is made after it, so that it is the last of
/// them dropped but for the session; and it is never forgotten.
pub(super) struct Lending<'s, 'a, 'v> {
    session: &'s mut Session<'a>,
    lent: Vec<Buffer>,
    values: PhantomData<&'v [u32]>,
}

impl<'s, 'a, 'v> Lending<'s, 'a, 'v> {
    pub(super) fn new(session: &'s mut Session<'a>) -> Self {
        Self {
            session,
            lent: Vec::new(),
            values: PhantomData,
        }
    }

    /// The device, for the rest of what the call does.
    pub(super) fn session(&mut self) -> &mut Session<'a> {
        self.session
    }

    /// Where `values` are for a kernel to read, lent: nothing, where the
    /// device's memory is not the host's or the memory is not what it
    /// takes, and the caller sends them.
    pub(super) fn lend(&mut self, values: &'v [u32]) -> Option<Address> {
        // SAFETY: the values are borrowed for as long as this is: good for
        // reading, and not written, until it is dropped and the buffer
        // given back.
        let buffer = unsafe { self.session.lend(values.as_ptr(), values.len()) }?;
        let address = buffer.at(0);
        self.lent.push(buffer);
        Some(address)
    }
}

impl Drop for Lending<'_, '_, '_> {
    fn drop(&mut self) {
        for buffer in self.lent.drain(..) {
            self.session.release(buffer);
        }
    }
}

/// The four coordinates a kernel wrote one after another at `wrote`, a
/// block of each, copied to the block's place in each of four buffers.
pub(super) fn spread(
    session: &Session<'_>,
    into: [Address; COORDINATES],
    wrote: Address,
    at: usize,
    block: usize,
) -> Result<(), String> {
    for (c, coordinate) in into.into_iter().enumerate() {
        session.copy(coordinate.further(at), wrote.further(c * block), block)?;
    }
    Ok(())
}

/// Four buffers of the call's, each a column of `rows` values now: room is
/// made for them, and they are the device's columns from here on.
pub(super) fn keep_four(
    session: &mut Session<'_>,
    held: &mut Held,
    which: [usize; COORDINATES],
) -> [CardColumn; COORDINATES] {
    which.map(|which| CardColumn::keep(session, held.kept(which), Layout::Held))
}

impl KernelPack {
    /// The rows a launch of the device's does for a column of `rows` rows,
    /// as a power of two, if `has` says the device has what it takes at
    /// some number of rows that fits the column.
    pub(super) fn device_block(&self, rows: usize, has: impl Fn(u32) -> bool) -> Option<u32> {
        if self.device.is_none() || !rows.is_power_of_two() || rows < 1 << MIN_SECURE_LOG_ROWS {
            return None;
        }
        block_log(rows, has)
    }

    fn fold_block(&self, kind: Fold, rows: usize) -> Option<u32> {
        self.device_block(rows, |log_block| {
            self.folds
                .get(&(kind, log_block))
                .is_some_and(|kernel| kernel.on_device())
        })
    }

    fn numerators_block(&self, rows: usize) -> Option<u32> {
        self.device_block(rows, |log_block| {
            NUMERATOR_COLUMNS.into_iter().all(|count| {
                self.numerators
                    .get(&(log_block, count))
                    .is_some_and(|kernel| kernel.on_device())
            })
        })
    }

    fn quotient_block(&self, rows: usize) -> Option<u32> {
        self.device_block(rows, |log_block| {
            self.quotients
                .get(&log_block)
                .is_some_and(|kernel| kernel.on_device())
        })
    }

    fn weights_block(&self, rows: usize) -> Option<u32> {
        self.device_block(rows, |log_block| {
            self.device_weights.contains_key(&log_block)
                && self.device_parts.contains_key(&log_block)
        })
    }

    /// Whether the device folds into `rows` rows, reading the values where
    /// they are: [`KernelPack::fold_on_device`].
    pub fn device_folds(&self, kind: Fold, rows: usize) -> bool {
        self.fold_block(kind, rows).is_some()
    }

    /// Whether the device sums columns' numerators over `rows` rows, and
    /// adds a smaller sum lifted to one of `rows` rows:
    /// [`KernelPack::accumulate_numerators_on_device`] and
    /// [`KernelPack::lift_and_accumulate_on_device`].
    pub fn device_numerators(&self, rows: usize) -> bool {
        self.numerators_block(rows).is_some()
    }

    /// Whether the device makes a quotient of `rows` rows:
    /// [`KernelPack::combine_quotients_on_device`].
    pub fn device_quotients(&self, rows: usize) -> bool {
        self.quotient_block(rows).is_some()
    }

    /// Whether the device makes a point's weights for a domain of `rows`
    /// points and sums a column times them:
    /// [`KernelPack::weights_on_device`] and
    /// [`KernelPack::inner_product_on_device`].
    pub fn device_weights(&self, rows: usize) -> bool {
        self.weights_block(rows).is_some()
    }

    /// `values` sent to the device and kept there, as a column the host has
    /// too: one that many later calls read, sent once.
    pub fn keep_on_device(&self, values: &[u32]) -> Result<CardColumn, String> {
        if self.device.is_none() {
            return Err("the pack has no device to keep a column on".into());
        }
        let card = card::device()?;
        let session = &mut card.session_for(For::Kept)?;
        resident::make_room(session, 4 * values.len())?;
        let buffer = session.buffer(values.len())?;
        if let Err(why) = session.send(&buffer, 0, values) {
            session.release(buffer);
            return Err(why);
        }
        let kept = CardColumn::keep(session, buffer, Layout::Held).with_a_copy_on_the_host();
        resident::settle(session)?;
        Ok(kept)
    }

    /// A point's weight at each of a domain's `rows` points, made on the
    /// device and left there: the proof library's `barycentric_weights`.
    ///
    /// `x` and `y` are the coordinates of the domain's points, in its
    /// bit-reversed order, of which the first `rows` are read. `constants`
    /// are the point's and the domain's: see `barycentric_weights` in
    /// `python/tinystark/kernels.py`.
    ///
    /// What is returned is one column of four times `rows` values, and the
    /// rows of a launch as a power of two: for each launch's rows in turn,
    /// their first coordinates, then their second, third and fourth. That
    /// is how [`KernelPack::inner_product_on_device`] reads them.
    pub fn weights_on_device(
        &self,
        x: &dyn Placed,
        y: &dyn Placed,
        constants: [u32; WEIGHT_CONSTANTS],
        rows: usize,
    ) -> Result<(CardColumn, u32), String> {
        checked_rows(rows, "a point's weights")?;
        if x.rows() < rows || y.rows() < rows {
            return Err(format!(
                "a domain of {rows} points has that many of each coordinate"
            ));
        }
        let Some(log_block) = self.weights_block(rows) else {
            return Err(format!(
                "the device has no kernels for a point's weights at {rows} rows"
            ));
        };
        let kernel = &self.device_weights[&log_block];
        let block = 1usize << log_block;
        let (x, y) = (x.place(Layout::Held), y.place(Layout::Held));
        let card = card::device()?;
        let session = &mut card.session_for(For::Weights)?;
        let mut held = Held::default();
        let weights = held.take_column(session, COORDINATES * rows)?;
        let constants = held.sent(session, &constants)?;
        let (x, y) = (
            held.there(session, &x, rows)?,
            held.there(session, &y, rows)?,
        );
        for at in (0..rows).step_by(block) {
            kernel.launch(
                session,
                held.at(weights, COORDINATES * at),
                &[x.further(at), y.further(at), held.at(constants, 0)],
            )?;
        }
        let kept = CardColumn::keep(session, held.kept(weights), Layout::Held);
        drop(held);
        resident::settle(session)?;
        self.device_work.fetch_add(rows as u64, Ordering::Relaxed);
        card.failure()?;
        Ok((kept, log_block))
    }

    /// The sum over the first `rows` rows of `values` times `weights`, as
    /// the four coordinates of a value of the extension field, each below
    /// P: the proof library's `barycentric_eval_at_point`.
    ///
    /// `weights` and `log_block` are what
    /// [`KernelPack::weights_on_device`] returned for the domain. The
    /// device sums each launch's rows in parts, and the parts come back to
    /// be added up by the CPU's kernel for a sum of rows.
    pub fn inner_product_on_device(
        &self,
        values: &dyn Placed,
        weights: &dyn Placed,
        log_block: u32,
        rows: usize,
    ) -> Result<[u32; COORDINATES], String> {
        checked_rows(rows, "a sum of a column times weights")?;
        let block = 1usize << log_block;
        if values.rows() < rows || weights.rows() != COORDINATES * rows || rows < block {
            return Err(format!(
                "a sum over {rows} rows takes that many values and four times as many weights, \
                 in launches of {block}"
            ));
        }
        let Some(kernel) = self.device_parts.get(&log_block) else {
            return Err(format!(
                "the device has no sum in parts of 2^{log_block} rows"
            ));
        };
        let parts = parts_of(block);
        let launches = rows / block;
        let mut fetched = vec![0u32; COORDINATES * parts * launches];
        {
            let (values, weights) = (values.place(Layout::Held), weights.place(Layout::Held));
            let session = &mut card::device()?.session_for(For::Sums)?;
            let mut held = Held::default();
            let sums = held.take(session, fetched.len())?;
            let values = held.there(session, &values, rows)?;
            let weights = held.there(session, &weights, COORDINATES * rows)?;
            for launch in 0..launches {
                session.launch(
                    kernel,
                    &[
                        held.at(sums, COORDINATES * parts * launch),
                        values.further(block * launch),
                        weights.further(COORDINATES * block * launch),
                    ],
                )?;
            }
            session.fetch(held.buffer(sums), 0, &mut fetched)?;
        }
        // Each launch wrote its parts' first coordinates, then their second:
        // moved here to a coordinate each, which is how the sum takes them.
        let total = parts * launches;
        let mut coordinates = vec![0u32; COORDINATES * total];
        for (launch, wrote) in fetched.chunks_exact(COORDINATES * parts).enumerate() {
            for (c, of_one) in wrote.chunks_exact(parts).enumerate() {
                let at = c * total + launch * parts;
                coordinates[at..at + parts].copy_from_slice(of_one);
            }
        }
        let mut each = coordinates.chunks_exact(total);
        let sum = self.sum_of_rows(std::array::from_fn(|_| {
            each.next().expect("four coordinates")
        }))?;
        self.summed.fetch_add(rows as u64, Ordering::Relaxed);
        self.device_done(true, rows)?;
        Ok(sum)
    }

    /// [`KernelPack::accumulate_numerators`] on the device: `start` plus
    /// each of `columns` times its coefficient, at each of `rows` rows. A
    /// column's first `rows` values are read where they are, and the four
    /// coordinates of the sums are left on the device.
    pub fn accumulate_numerators_on_device(
        &self,
        columns: &[&dyn Placed],
        coefficients: &[[u32; COORDINATES]],
        start: [u32; COORDINATES],
        rows: usize,
    ) -> Result<[CardColumn; COORDINATES], String> {
        checked_rows(rows, "a sum of numerators")?;
        if columns.len() != coefficients.len() {
            return Err(format!(
                "{} columns and {} coefficients",
                columns.len(),
                coefficients.len()
            ));
        }
        if let Some(short) = columns.iter().find(|column| column.rows() < rows) {
            return Err(format!(
                "a column of {} values in a sum over {rows} rows",
                short.rows()
            ));
        }
        let Some(log_block) = self.numerators_block(rows) else {
            return Err(format!(
                "the device has no sums of columns' numerators that fit {rows} rows"
            ));
        };
        let block = 1usize << log_block;
        // The columns in groups a kernel takes: sixteens, then fours, then
        // ones.
        let mut groups = Vec::new();
        let mut at = 0;
        for count in NUMERATOR_COLUMNS {
            while columns.len() - at >= count {
                groups.push((&self.numerators[&(log_block, count)], at, count));
                at += count;
            }
        }
        let card = card::device()?;
        let mut held = Held::default();
        // What every row's sum starts from, a launch's rows of it; the
        // coefficients; and two places for the sums of every row, written in
        // turn: what a kernel writes is never what it reads.
        let (first, flat, turn) = {
            let session = &mut card.session_for(For::Quotients)?;
            let mut first = vec![0u32; COORDINATES * block];
            for (c, value) in start.into_iter().enumerate() {
                first[c * block..(c + 1) * block].fill(value);
            }
            let flat: Vec<u32> = coefficients.iter().flatten().copied().collect();
            (
                held.sent(session, &first)?,
                // A kernel may read none of a buffer: of no columns, one
                // word that is not read.
                held.sent(session, if flat.is_empty() { &[0] } else { &flat })?,
                [
                    held.take(session, COORDINATES * rows)?,
                    held.take(session, COORDINATES * rows)?,
                ],
            )
        };
        // Which of the two the sums so far are in, once there are any.
        let mut sums: Option<usize> = None;
        for (kernel, at, count) in groups {
            // The group's columns where they are now, and there until its
            // launches are made.
            let places: Vec<Place<'_>> = columns[at..at + count]
                .iter()
                .map(|column| column.place(Layout::Held))
                .collect();
            let session = &mut card.session_for(For::Quotients)?;
            let mut sent = Held::default();
            let mut inputs = vec![Address::NONE; 2 + count];
            inputs[1] = held.at(flat, COORDINATES * at);
            let mut there = Vec::with_capacity(count);
            for place in &places {
                there.push(sent.there(session, place, rows)?);
            }
            let into = sums.map_or(0, |sums| 1 - sums);
            for from in (0..rows).step_by(block) {
                inputs[0] = match sums {
                    Some(sums) => held.at(turn[sums], COORDINATES * from),
                    None => held.at(first, 0),
                };
                for (input, column) in inputs[2..].iter_mut().zip(&there) {
                    *input = column.further(from);
                }
                kernel.launch(session, held.at(turn[into], COORDINATES * from), &inputs)?;
            }
            sums = Some(into);
        }
        let session = &mut card.session_for(For::Quotients)?;
        let mut which = [0; COORDINATES];
        for which in &mut which {
            *which = held.take_column(session, rows)?;
        }
        let into = which.map(|which| held.at(which, 0));
        for from in (0..rows).step_by(block) {
            let wrote = match sums {
                Some(sums) => held.at(turn[sums], COORDINATES * from),
                None => held.at(first, 0),
            };
            spread(session, into, wrote, from, block)?;
        }
        let kept = keep_four(session, &mut held, which);
        drop(held);
        resident::settle(session)?;
        self.secure_rows[1].fetch_add((rows * columns.len()) as u64, Ordering::Relaxed);
        self.device_done(true, rows * columns.len())?;
        Ok(kept)
    }

    /// A launch's rows of a column `2^log_ratio` times larger than the one
    /// at `source`, from row `at`, into `into`: lifted on the device by its
    /// kernel for it, or, by a pack that has none, lifted here from the few
    /// rows they are lifted from, and sent. `log_rows` are a launch's rows
    /// and the ratio, as powers of two.
    fn lift_block(
        &self,
        session: &mut Session<'_>,
        source: Address,
        (log_block, log_ratio): (u32, u32),
        at: usize,
        into: Address,
        scratch: &mut (Vec<u32>, Vec<u32>),
    ) -> Result<(), String> {
        let from = source.further(lifted(at, log_ratio));
        if let Some(lift) = self.lift_kernel(log_block, log_ratio, 1) {
            return session.launch(lift, &[into, from]);
        }
        let (lifted_here, fetched) = scratch;
        lifted_here.resize(1 << log_block, 0);
        fetch_lifted(session, source, 1, at, log_ratio, lifted_here, fetched)?;
        // SAFETY: the vector is good for reading all of itself, and the
        // caller's buffer has a launch's rows.
        unsafe { session.send_to(into, lifted_here.as_ptr(), lifted_here.len()) }
    }

    /// The proof library's `lift_and_accumulate` for two columns of the
    /// extension field, on the device: `larger` plus `smaller` lifted to
    /// its rows, coordinate by coordinate, left on the device. Each is read
    /// where it is.
    ///
    /// The sum is the kernel's for a sample point's numerators, with each
    /// coordinate of the lifted column times the unit of that coordinate.
    pub fn lift_and_accumulate_on_device(
        &self,
        smaller: [&dyn Placed; COORDINATES],
        larger: [&dyn Placed; COORDINATES],
    ) -> Result<[CardColumn; COORDINATES], String> {
        let rows = checked_rows(larger[0].rows(), "a sum of lifted numerators")?;
        let from = smaller[0].rows();
        let fits = from.is_power_of_two() && (2..=rows).contains(&from);
        if !fits
            || smaller.iter().any(|column| column.rows() != from)
            || larger.iter().any(|column| column.rows() != rows)
        {
            return Err(format!(
                "a column of {from} rows lifted to one of {rows}: a power of two, 2 at least \
                 and no more than it is lifted to, in each coordinate"
            ));
        }
        let log_ratio = (rows / from).ilog2();
        let Some(log_block) = self.numerators_block(rows) else {
            return Err(format!(
                "the device has no sum of four columns' numerators that fits {rows} rows"
            ));
        };
        let kernel = &self.numerators[&(log_block, COORDINATES)];
        let block = 1usize << log_block;
        let smaller = smaller.map(|column| column.place(Layout::Held));
        let larger = larger.map(|column| column.place(Layout::Held));
        let card = card::device()?;
        let session = &mut card.session_for(For::Quotients)?;
        let mut held = Held::default();
        // The unit of each coordinate, a coordinate's four words together.
        let mut units = [0u32; COORDINATES * COORDINATES];
        for c in 0..COORDINATES {
            units[c * COORDINATES + c] = 1;
        }
        let units = held.sent(session, &units)?;
        let (carry, wrote) = (
            held.take(session, COORDINATES * block)?,
            held.take(session, COORDINATES * block)?,
        );
        let mut lifts = [0; COORDINATES];
        let mut made = [0; COORDINATES];
        let mut small = [Address::NONE; COORDINATES];
        let mut large = [Address::NONE; COORDINATES];
        for c in 0..COORDINATES {
            lifts[c] = held.take(session, block)?;
            made[c] = held.take_column(session, rows)?;
            small[c] = held.there(session, &smaller[c], from)?;
            large[c] = held.there(session, &larger[c], rows)?;
        }
        let into = made.map(|which| held.at(which, 0));
        let mut scratch = (Vec::new(), Vec::new());
        for at in (0..rows).step_by(block) {
            let mut inputs = [
                held.at(carry, 0),
                held.at(units, 0),
                Address::NONE,
                Address::NONE,
                Address::NONE,
                Address::NONE,
            ];
            for c in 0..COORDINATES {
                // The larger column's block as a kernel reads a sum so far,
                // and the smaller's lifted to the block's rows.
                session.copy(held.at(carry, c * block), large[c].further(at), block)?;
                if log_ratio == 0 {
                    inputs[2 + c] = small[c].further(at);
                } else {
                    let lift = held.at(lifts[c], 0);
                    self.lift_block(
                        session,
                        small[c],
                        (log_block, log_ratio),
                        at,
                        lift,
                        &mut scratch,
                    )?;
                    inputs[2 + c] = lift;
                }
            }
            kernel.launch(session, held.at(wrote, 0), &inputs)?;
            spread(session, into, held.at(wrote, 0), at, block)?;
        }
        let kept = keep_four(session, &mut held, made);
        drop(held);
        resident::settle(session)?;
        self.secure_rows[1].fetch_add((rows * COORDINATES) as u64, Ordering::Relaxed);
        self.device_done(true, rows * COORDINATES)?;
        Ok(kept)
    }

    /// [`KernelPack::combine_quotients`] on the device: FRI's quotient at
    /// each of `rows` rows, its four coordinates left on the device.
    ///
    /// A term's numerators are read where they are, and lifted there if
    /// they are of fewer rows. `x` and `y` are the coordinates of the
    /// domain's points, of which the first `rows` are read.
    pub fn combine_quotients_on_device(
        &self,
        terms: &[DeviceQuotientTerm<'_>],
        x: &dyn Placed,
        y: &dyn Placed,
        rows: usize,
    ) -> Result<[CardColumn; COORDINATES], String> {
        checked_rows(rows, "a quotient")?;
        if x.rows() < rows || y.rows() < rows {
            return Err(format!(
                "a quotient of {rows} rows has that many of each of the domain's coordinates"
            ));
        }
        let mut log_ratios = Vec::with_capacity(terms.len());
        for term in terms {
            let held = term.numerators[0].rows();
            let fits = held.is_power_of_two() && (2..=rows).contains(&held);
            if !fits || term.numerators.iter().any(|column| column.rows() != held) {
                return Err(format!(
                    "numerators of {held} rows for a quotient of {rows}: a power of two, 2 at \
                     least and no more than the quotient"
                ));
            }
            log_ratios.push((rows / held).ilog2());
        }
        let Some(log_block) = self.quotient_block(rows) else {
            return Err(format!("the device has no quotient that fits {rows} rows"));
        };
        let kernel = &self.quotients[&log_block];
        let block = 1usize << log_block;
        let card = card::device()?;
        let mut held = Held::default();
        // Nothing, for the first term to add to; every term's constants; a
        // block of each coordinate, for a term that is lifted; and two
        // places for the sums of every row, written in turn.
        let (nothing, constants, lifts, turn) = {
            let session = &mut card.session_for(For::Quotients)?;
            // Each term's at a place of its own that is a multiple of
            // sixteen words on: a kernel may read several of a buffer's
            // words at once, from an address that is a multiple of as many.
            let mut flat = vec![0u32; CONSTANTS_APART * terms.len()];
            for (into, term) in flat.chunks_exact_mut(CONSTANTS_APART).zip(terms) {
                into[..QUOTIENT_CONSTANTS].copy_from_slice(&term.constants);
            }
            (
                held.sent(session, &vec![0u32; COORDINATES * block])?,
                held.sent(session, if flat.is_empty() { &[0] } else { &flat })?,
                [
                    held.take(session, block)?,
                    held.take(session, block)?,
                    held.take(session, block)?,
                    held.take(session, block)?,
                ],
                [
                    held.take(session, COORDINATES * rows)?,
                    held.take(session, COORDINATES * rows)?,
                ],
            )
        };
        let mut sums: Option<usize> = None;
        let mut scratch = (Vec::new(), Vec::new());
        for (index, (term, &log_ratio)) in terms.iter().zip(&log_ratios).enumerate() {
            let from = rows >> log_ratio;
            let numerators = term.numerators.map(|column| column.place(Layout::Held));
            let (x, y) = (x.place(Layout::Held), y.place(Layout::Held));
            let session = &mut card.session_for(For::Quotients)?;
            let mut sent = Held::default();
            let mut there = [Address::NONE; COORDINATES];
            for (there, place) in there.iter_mut().zip(&numerators) {
                *there = sent.there(session, place, from)?;
            }
            let (x, y) = (
                sent.there(session, &x, rows)?,
                sent.there(session, &y, rows)?,
            );
            let into = sums.map_or(0, |sums| 1 - sums);
            for at in (0..rows).step_by(block) {
                let carry = match sums {
                    Some(sums) => held.at(turn[sums], COORDINATES * at),
                    None => held.at(nothing, 0),
                };
                let mut inputs = [
                    carry,
                    Address::NONE,
                    Address::NONE,
                    Address::NONE,
                    Address::NONE,
                    x.further(at),
                    y.further(at),
                    held.at(constants, CONSTANTS_APART * index),
                ];
                for c in 0..COORDINATES {
                    inputs[1 + c] = if log_ratio == 0 {
                        there[c].further(at)
                    } else {
                        let lift = held.at(lifts[c], 0);
                        self.lift_block(
                            session,
                            there[c],
                            (log_block, log_ratio),
                            at,
                            lift,
                            &mut scratch,
                        )?;
                        lift
                    };
                }
                kernel.launch(session, held.at(turn[into], COORDINATES * at), &inputs)?;
            }
            sums = Some(into);
        }
        let session = &mut card.session_for(For::Quotients)?;
        let mut made = [0; COORDINATES];
        for made in &mut made {
            *made = held.take_column(session, rows)?;
        }
        let into = made.map(|which| held.at(which, 0));
        for at in (0..rows).step_by(block) {
            let wrote = match sums {
                Some(sums) => held.at(turn[sums], COORDINATES * at),
                None => held.at(nothing, 0),
            };
            spread(session, into, wrote, at, block)?;
        }
        let kept = keep_four(session, &mut held, made);
        drop(held);
        resident::settle(session)?;
        self.secure_rows[2].fetch_add((rows * terms.len()) as u64, Ordering::Relaxed);
        self.device_done(true, rows * terms.len())?;
        Ok(kept)
    }

    /// [`KernelPack::fold`] on the device: each pair of `values` folded
    /// into one, the values read where they are and the four coordinates
    /// of what is folded left on the device. `twiddles` and `alpha` are as
    /// for that.
    pub fn fold_on_device(
        &self,
        kind: Fold,
        values: [&dyn Placed; COORDINATES],
        twiddles: &[u32],
        alpha: [u32; COORDINATES],
    ) -> Result<[CardColumn; COORDINATES], String> {
        let rows = checked_rows(values[0].rows() / 2, "a fold")?;
        if values.iter().any(|column| column.rows() != 2 * rows) {
            return Err(format!(
                "a fold into {rows} rows reads {} of each coordinate",
                2 * rows
            ));
        }
        if twiddles.len() != kind.twiddles(rows) {
            return Err(format!(
                "{} twiddles for a fold into {rows} rows, which takes {}",
                twiddles.len(),
                kind.twiddles(rows)
            ));
        }
        let Some(log_block) = self.fold_block(kind, rows) else {
            return Err(format!(
                "the device has no fold of {kind:?} that fits {rows} rows"
            ));
        };
        let kernel = &self.folds[&(kind, log_block)];
        let block = 1usize << log_block;
        let per_block = kind.twiddles(block);
        let values = values.map(|column| column.place(Layout::Held));
        let card = card::device()?;
        let session = &mut card.session_for(For::Folds)?;
        let mut held = Held::default();
        let (twiddles, alpha) = (held.sent(session, twiddles)?, held.sent(session, &alpha)?);
        let wrote = held.take(session, COORDINATES * block)?;
        let mut made = [0; COORDINATES];
        let mut there = [Address::NONE; COORDINATES];
        for c in 0..COORDINATES {
            made[c] = held.take_column(session, rows)?;
            there[c] = held.there(session, &values[c], 2 * rows)?;
        }
        let into = made.map(|which| held.at(which, 0));
        for (index, at) in (0..rows).step_by(block).enumerate() {
            let inputs = [
                there[0].further(2 * at),
                there[1].further(2 * at),
                there[2].further(2 * at),
                there[3].further(2 * at),
                held.at(twiddles, per_block * index),
                held.at(alpha, 0),
            ];
            kernel.launch(session, held.at(wrote, 0), &inputs)?;
            spread(session, into, held.at(wrote, 0), at, block)?;
        }
        let kept = keep_four(session, &mut held, made);
        drop(held);
        resident::settle(session)?;
        self.secure_rows[0].fetch_add(rows as u64, Ordering::Relaxed);
        self.device_done(true, rows)?;
        Ok(kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call counts what it has taken of the device's memory for columns
    /// it will keep, which is what room is made for with the next. What is
    /// written in the host's memory takes none and is not counted, and
    /// neither is a buffer that is no column's.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says.
    #[test]
    fn a_call_counts_what_it_takes_of_the_devices_memory_for_columns() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device().is_none() {
            eprintln!("no device is named: not run");
            return;
        }
        let card = card::device().unwrap();
        const SMALL: usize = (1 << 11) + 72;
        const LARGE: usize = 1 << 16;
        let mut session = card.session().unwrap();
        let mut held = Held::default();
        let first = held.take_column(&mut session, SMALL).unwrap();
        assert_eq!(held.1, 4 * SMALL);
        let second = held.take_column(&mut session, SMALL).unwrap();
        assert_eq!((first, second), (0, 1));
        assert_eq!(held.1, 2 * 4 * SMALL);
        assert!(!held.buffer(first).is_lent() && !held.buffer(second).is_lent());
        // One large enough to be written in the host's memory, where that
        // is the device's.
        let large = held.take_column(&mut session, LARGE).unwrap();
        let in_host = held.buffer(large).is_lent();
        assert_eq!(in_host, resident::made_in_host(LARGE));
        let columns = 2 * 4 * SMALL + if in_host { 0 } else { 4 * LARGE };
        assert_eq!(held.1, columns);
        // And what is no column's.
        held.take(&mut session, SMALL).unwrap();
        held.sent(&mut session, &[1, 2, 3]).unwrap();
        assert_eq!(held.1, columns);
        assert_eq!(held.buffer(large).words(), LARGE);
    }
}
