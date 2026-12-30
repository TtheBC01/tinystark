//! Columns that stay on a card.
//!
//! Until this, a column was in the prover's own memory, and was sent to the
//! card and fetched back for each operation. Here is what lets one stay: a
//! column's values held in the card's memory from the operation that made
//! them until something on the host reads them, or until the card has no
//! room for them.
//!
//! - [`CardColumn`] is a column's values on the card, owned by the column.
//!   A driver that is to read them takes a [`Pinned`] of it, which is where
//!   they are for as long as it is held.
//! - **A budget.** The card's columns may take so many bytes of its memory:
//!   what was free when the card was opened less a margin, or what
//!   [`DEVICE_MEMORY_VARIABLE`] says. When a column is to be kept and the
//!   budget is spent, the columns used longest ago are **moved out**:
//!   fetched, if the host has no copy, and their memory given back. A proof
//!   larger than the card runs, more slowly, and one that fits moves
//!   nothing. With a budget of nothing every column is moved out as soon as
//!   the operation that made it is done.
//! - **Nothing is computed here.** A column moved out is the bytes the card
//!   held, in the order the host holds them.
//!
//! One lock is the card's, [`card::Session`], and each column has its own
//! for where its values are. A thread takes the card's first and a column's
//! second, always, or a column's alone.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use stwo::core::fields::m31::BaseField;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::Column;

use super::card::{self, Address, Buffer, Session};
use super::fft;
use super::secure::{order_of, Ordered};
use super::{ArgumentJson, KernelJson, KernelPack, Wanted};

/// How many values the host has read of columns that are on a device, a
/// value at a time: counted here and not in the device's list, which a
/// thread holds the device to change.
static READ: AtomicU64 = AtomicU64::new(0);

/// How many values a device's kernel for it reads in a launch, each from
/// a place of its own: see `pick` in `python/tinystark/kernels.py`.
pub(super) const PICK_WORDS: usize = 16;

/// What the manifest entry of a pick of words is, if it is one this prover
/// can launch.
pub(super) fn pick_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    if !kernel.on_device || kernel.log_size != 0 || kernel.layer.is_some() {
        return Err(format!(
            "{name}: no pick of words of 2^{} rows; it is a device's, of no number of rows, \
             and has no layer",
            kernel.log_size
        ));
    }
    let takes: Vec<ArgumentJson> = (0..PICK_WORDS)
        .map(|word| ArgumentJson::uint32(&format!("word_{word}"), 1))
        .collect();
    let order = order_of(kernel, PICK_WORDS, &takes)
        .ok_or_else(|| format!("{name} does not take what a pick of {PICK_WORDS} words takes"))?;
    Ok((
        Wanted::Pick(order),
        format!("the pick of {PICK_WORDS} words"),
    ))
}

impl KernelPack {
    /// Reads the values of `column` at `rows` from the device together:
    /// its kernel reads sixteen in a launch, each from its own place, and
    /// they come back in one copy. They are kept with the column, and are
    /// what [`CardColumn::read_before`] gives. Says whether they were
    /// read: not, if the pack has no such kernel, or the column is not on
    /// the device in the order the host holds it.
    ///
    /// For a column opened at a proof's queries: a value at a time is a
    /// call to the device for each.
    pub fn read_rows(&self, column: &CardColumn, rows: &Arc<[usize]>) -> Result<bool, String> {
        let Some(pick) = &self.device_pick else {
            return Ok(false);
        };
        let Some(values) = column.rows(pick, rows)? else {
            return Ok(false);
        };
        let mut opened = column.0.opened();
        *opened = Some((Arc::clone(rows), values));
        Ok(true)
    }

    /// Whether the device reads a column's values at several rows
    /// together: [`KernelPack::read_rows`].
    pub fn device_reads_rows(&self) -> bool {
        self.device_pick.is_some()
    }
}

/// The environment variable that says how many bytes of a device's memory
/// its columns may take: a whole number. Unset, it is what the device had
/// free when it was opened, less [`MARGIN_BYTES`]. `0` keeps no column on
/// the device past the operation that made it.
pub const DEVICE_MEMORY_VARIABLE: &str = "TINYSTARK_DEVICE_MEMORY";

/// What is left of a card's free memory for everything that is not a
/// column: the buffers of a launch, those kept for the next launch, and a
/// tree's hashes on their way to the host.
const MARGIN_BYTES: usize = 2 << 30;

/// The order a column's values are in on the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// As the host holds them.
    Held,
    /// A polynomial's coefficients in their natural order, which is how a
    /// kernel reads them. The host holds those of more than 2^16 terms with
    /// its vectors of 16 transposed, as the proof library's SIMD backend
    /// does.
    Natural,
}

impl Layout {
    /// Whether `words` values in this order are in `other` too: the two
    /// differ only for more than 2^16 of them.
    pub fn is(self, other: Self, words: usize) -> bool {
        self == other || words <= 1 << fft::NATURAL_LOG_SIZE
    }
}

/// Where a column's values are, of the places this file knows.
enum Where {
    /// On the card.
    Card(Buffer),
    /// Moved out of the card, and not yet taken by the column's owner.
    MovedOut(BaseColumn),
    /// Nowhere here: the owner has them, or took them.
    Gone,
}

struct Resident {
    id: u64,
    words: usize,
    layout: Layout,
    /// How many [`Pinned`] of it there are: it is not moved out while one
    /// is held. Raised with the card's lock held, lowered at any time.
    pins: AtomicUsize,
    /// When it was last used, by the list's own count of uses.
    used: AtomicU64,
    /// Whether the host has a copy of the values: then moving it out
    /// fetches nothing.
    host_has: AtomicBool,
    /// The rows that were read from the card together, and their values:
    /// see [`KernelPack::read_rows`].
    opened: Mutex<Option<Opened>>,
    state: Mutex<Where>,
}

/// Rows of a column, and the value at each.
type Opened = (Arc<[usize]>, Vec<u32>);

impl Resident {
    fn state(&self) -> MutexGuard<'_, Where> {
        self.state.lock().unwrap_or_else(|held| held.into_inner())
    }

    fn opened(&self) -> MutexGuard<'_, Option<Opened>> {
        self.opened.lock().unwrap_or_else(|held| held.into_inner())
    }
}

impl Drop for Resident {
    fn drop(&mut self) {
        let state = self
            .state
            .get_mut()
            .unwrap_or_else(|held| held.into_inner());
        if let Where::Card(buffer) = std::mem::replace(state, Where::Gone) {
            // Not given back here: the thread that drops a column may hold
            // the card.
            if let Ok(card) = card::device() {
                card.drop_later(buffer, Some(self.id));
            }
        }
    }
}

/// The columns that stay on a card, and how much of it they may take.
pub(super) struct Registry {
    budget: usize,
    held: usize,
    clock: u64,
    next: u64,
    columns: BTreeMap<u64, Weak<Resident>>,
    most: usize,
    kept: u64,
    moved_out: u64,
    fetched: u64,
}

impl Registry {
    /// The list for a card that has `free` bytes of memory free.
    pub(super) fn new(free: usize) -> Result<Self, String> {
        let budget = match std::env::var(DEVICE_MEMORY_VARIABLE) {
            Ok(bytes) if !bytes.trim().is_empty() => {
                bytes.trim().parse::<usize>().map_err(|_| {
                    format!(
                        "{DEVICE_MEMORY_VARIABLE} is {bytes:?}: it is a number of bytes, the most \
                     of a device's memory that columns may take"
                    )
                })?
            }
            _ => free.saturating_sub(MARGIN_BYTES),
        };
        Ok(Self {
            budget,
            held: 0,
            clock: 0,
            next: 0,
            columns: BTreeMap::new(),
            most: 0,
            kept: 0,
            moved_out: 0,
            fetched: 0,
        })
    }

    /// The bytes of the card's memory its columns take now.
    #[cfg(test)]
    pub(super) const fn held(&self) -> usize {
        self.held
    }

    /// Takes the column `id` off the list, whose owner was dropped with
    /// `bytes` of the card's memory. One that was moved out is not on it.
    pub(super) fn forget(&mut self, id: u64, bytes: usize) {
        if self.columns.remove(&id).is_some() {
            self.held -= bytes;
        }
    }
}

/// What a card's columns are taking, and what has been done with them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceColumns {
    /// How many columns are on the device now, and the bytes they take.
    pub columns: usize,
    pub bytes: usize,
    /// The most bytes they may take, and the most they have taken at one
    /// time since that was last said.
    pub budget: usize,
    pub most: usize,
    /// How many columns have been left on the device by the operation that
    /// made them, since the device was opened.
    pub kept: u64,
    /// How many of those were moved out for want of room.
    pub moved_out: u64,
    /// How many were fetched whole for something on the host to read, and
    /// how many values the host read of columns that stayed on the device:
    /// a value at a time, or among a column's rows read together.
    pub fetched: u64,
    pub read: u64,
}

/// What the card's columns are taking now.
pub(super) fn columns() -> Result<DeviceColumns, String> {
    let mut session = card::device()?.session()?;
    let list = session.columns();
    Ok(DeviceColumns {
        columns: list.columns.len(),
        bytes: list.held,
        budget: list.budget,
        most: list.most,
        kept: list.kept,
        moved_out: list.moved_out,
        fetched: list.fetched,
        read: READ.load(Ordering::Relaxed),
    })
}

/// Changes how many bytes of the card's memory its columns may take, and
/// moves out those that are over it.
pub(super) fn set_budget(bytes: usize) -> Result<(), String> {
    let mut session = card::device()?.session()?;
    session.columns().budget = bytes;
    settle(&mut session)?;
    let list = session.columns();
    list.most = list.held;
    Ok(())
}

/// A column's values on a card. Dropped, it gives the card's memory back.
pub struct CardColumn(Arc<Resident>);

impl std::fmt::Debug for CardColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CardColumn")
            .field("words", &self.0.words)
            .field("layout", &self.0.layout)
            .finish_non_exhaustive()
    }
}

/// A column's values on a card, where they are for as long as this is
/// held: the column is not moved out meanwhile.
pub struct Pinned<'a> {
    column: &'a Resident,
    address: Address,
}

impl Pinned<'_> {
    /// Where the values are in the card's memory.
    pub(super) const fn address(&self) -> Address {
        self.address
    }

    /// How many values there are.
    pub const fn words(&self) -> usize {
        self.column.words
    }

    /// The order they are in.
    pub const fn layout(&self) -> Layout {
        self.column.layout
    }
}

impl Drop for Pinned<'_> {
    fn drop(&mut self) {
        self.column.pins.fetch_sub(1, Ordering::Release);
    }
}

/// A column where it is: in the prover's memory, or on a card.
pub enum Place<'a> {
    /// The values as the words they are held in.
    Host(&'a [u32]),
    Card(Pinned<'a>),
}

impl Place<'_> {
    /// How many values the column has.
    pub const fn len(&self) -> usize {
        match self {
            Self::Host(values) => values.len(),
            Self::Card(pinned) => pinned.words(),
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A column that is somewhere: in the prover's memory, on a device, or
/// both. A driver asks where when it comes to the column, and not before:
/// a column that is on a device stays there for as long as the answer is
/// held, so the answer is held for as short a time as the work takes.
pub trait Placed {
    /// How many values the column has.
    fn rows(&self) -> usize;

    /// The column where it is: on the device, if it is there in the order
    /// `layout`, and else in the prover's memory, as the words the host
    /// holds it in.
    ///
    /// It may take the device, and so is not asked by a thread that holds
    /// it.
    fn place(&self, layout: Layout) -> Place<'_>;
}

/// Values in the prover's memory, as the host holds a column.
impl Placed for &[u32] {
    fn rows(&self) -> usize {
        self.len()
    }

    fn place(&self, _layout: Layout) -> Place<'_> {
        Place::Host(self)
    }
}

impl CardColumn {
    /// The buffer, which a driver has filled or launched the kernels that
    /// fill it, as a column that stays on the card.
    pub(super) fn keep(session: &mut Session<'_>, buffer: Buffer, layout: Layout) -> Self {
        let list = session.columns();
        let id = list.next;
        list.next += 1;
        list.clock += 1;
        list.kept += 1;
        list.held += buffer.bytes();
        list.most = list.most.max(list.held);
        let column = Arc::new(Resident {
            id,
            words: buffer.words(),
            layout,
            pins: AtomicUsize::new(0),
            used: AtomicU64::new(list.clock),
            host_has: AtomicBool::new(false),
            opened: Mutex::new(None),
            state: Mutex::new(Where::Card(buffer)),
        });
        list.columns.insert(id, Arc::downgrade(&column));
        Self(column)
    }

    /// Says that the host has the column's values too, in the order it
    /// holds them: moving the column out then fetches nothing, and its
    /// values are not asked of it again.
    pub(super) fn with_a_copy_on_the_host(self) -> Self {
        self.0.host_has.store(true, Ordering::Release);
        self
    }

    /// How many values the column has.
    pub fn words(&self) -> usize {
        self.0.words
    }

    /// The order they are in on the card.
    pub fn layout(&self) -> Layout {
        self.0.layout
    }

    /// The values where they are on the card, if they are there still: the
    /// column stays until what is returned is dropped.
    pub fn pin(&self) -> Result<Option<Pinned<'_>>, String> {
        let mut session = card::device()?.session()?;
        let state = self.0.state();
        let Where::Card(buffer) = &*state else {
            return Ok(None);
        };
        let address = buffer.at(0);
        self.0.pins.fetch_add(1, Ordering::AcqRel);
        let list = session.columns();
        list.clock += 1;
        self.0.used.store(list.clock, Ordering::Relaxed);
        Ok(Some(Pinned {
            column: &self.0,
            address,
        }))
    }

    /// The values in the prover's memory, as the host holds a column:
    /// fetched, or taken if the column was moved out. A column fetched is
    /// on the card still.
    ///
    /// Asked once: the owner keeps what it is given.
    pub fn to_host(&self, threads: usize) -> Result<BaseColumn, String> {
        let on_card = matches!(&*self.0.state(), Where::Card(_));
        // A place for the values, its memory written to before the card is
        // taken: see `fft::touch`.
        let mut made = on_card.then(|| {
            // SAFETY: every value is written by the fetch below before the
            // column is given to anyone, or the column is dropped unread.
            let mut made = unsafe { BaseColumn::uninitialized(self.0.words) };
            fft::touch(words_of_mut(&mut made), threads);
            made
        });
        let mut session = card::device()?.session()?;
        let mut state = self.0.state();
        match std::mem::replace(&mut *state, Where::Gone) {
            Where::Card(buffer) => {
                let mut into = made.take().unwrap_or_else(|| {
                    // SAFETY: as above.
                    unsafe { BaseColumn::uninitialized(self.0.words) }
                });
                let done = fetch(&session, &buffer, self.0.layout, &mut into, threads);
                *state = Where::Card(buffer);
                done?;
                self.0.host_has.store(true, Ordering::Release);
                session.columns().fetched += 1;
                Ok(into)
            }
            Where::MovedOut(column) => Ok(column),
            Where::Gone => Err("a column's values are neither on the device nor moved out \
                                of it: they were taken before"
                .into()),
        }
    }

    /// A number that is this column's alone among those the device has
    /// held: by it a reader tells one column's reads from another's.
    pub fn id(&self) -> u64 {
        self.0.id
    }

    /// The values at `rows`, read from the card by `pick`, a launch for
    /// each sixteen, and fetched together: nothing, if the column is not
    /// there in the order the host holds it.
    fn rows(&self, pick: &Ordered, rows: &[usize]) -> Result<Option<Vec<u32>>, String> {
        assert!(rows.iter().all(|row| *row < self.0.words));
        if rows.is_empty() || !self.0.layout.is(Layout::Held, self.0.words) {
            return Ok(rows.is_empty().then(Vec::new));
        }
        let mut session = card::device()?.session()?;
        let state = self.0.state();
        let Where::Card(buffer) = &*state else {
            return Ok(None);
        };
        let launches = rows.len().div_ceil(PICK_WORDS);
        let into = session.buffer(PICK_WORDS * launches)?;
        let mut read = vec![0u32; PICK_WORDS * launches];
        let done = (|| {
            for (launch, of_one) in rows.chunks(PICK_WORDS).enumerate() {
                // A launch that has fewer rows left than it reads has the
                // last of them again.
                let last = of_one[of_one.len() - 1];
                let places: Vec<Address> = (0..PICK_WORDS)
                    .map(|word| buffer.at(*of_one.get(word).unwrap_or(&last)))
                    .collect();
                pick.launch(&mut session, into.at(PICK_WORDS * launch), &places)?;
            }
            session.fetch(&into, 0, &mut read)
        })();
        session.release(into);
        done?;
        let list = session.columns();
        list.clock += 1;
        self.0.used.store(list.clock, Ordering::Relaxed);
        read.truncate(rows.len());
        Ok(Some(read))
    }

    /// The value at `index`, if it is among the rows that were read from
    /// the card together: see [`KernelPack::read_rows`].
    pub fn read_before(&self, index: usize) -> Option<u32> {
        let opened = self.0.opened();
        let (rows, values) = opened.as_ref()?;
        let value = values[rows.iter().position(|row| *row == index)?];
        READ.fetch_add(1, Ordering::Relaxed);
        Some(value)
    }

    /// The value at `index`, read from the card, if the column is there in
    /// the order the host holds it.
    pub fn at(&self, index: usize) -> Result<Option<u32>, String> {
        assert!(index < self.0.words);
        if !self.0.layout.is(Layout::Held, self.0.words) {
            return Ok(None);
        }
        let session = card::device()?.session()?;
        let state = self.0.state();
        let Where::Card(buffer) = &*state else {
            return Ok(None);
        };
        let mut value = [0u32];
        session.fetch(buffer, index, &mut value)?;
        READ.fetch_add(1, Ordering::Relaxed);
        Ok(Some(value[0]))
    }
}

/// The buffer's values into `into`, in the order the host holds them.
fn fetch(
    session: &Session<'_>,
    buffer: &Buffer,
    layout: Layout,
    into: &mut BaseColumn,
    threads: usize,
) -> Result<(), String> {
    let words = buffer.words();
    let into = words_of_mut(into);
    assert_eq!(into.len(), words);
    if layout.is(Layout::Held, words) {
        return session.fetch(buffer, 0, into);
    }
    let mut natural = vec![0u32; words];
    session.fetch(buffer, 0, &mut natural)?;
    fft::transpose(&natural, into, words.ilog2(), threads);
    Ok(())
}

/// Moves out the column used longest ago of those no driver holds: fetched
/// if the host has no copy, and its memory given back. Says whether there
/// was one to move.
pub(super) fn move_one_out(session: &mut Session<'_>) -> Result<bool, String> {
    let oldest = session
        .columns()
        .columns
        .values()
        .filter_map(Weak::upgrade)
        .filter(|column| column.pins.load(Ordering::Acquire) == 0)
        .min_by_key(|column| column.used.load(Ordering::Relaxed));
    let Some(column) = oldest else {
        return Ok(false);
    };
    let mut state = column.state();
    if !matches!(&*state, Where::Card(_)) {
        // Not on the card, and so not on the list for long: off it now.
        drop(state);
        let bytes = 4 * column.words.max(1);
        session.columns().forget(column.id, bytes);
        return Ok(true);
    }
    let Where::Card(buffer) = std::mem::replace(&mut *state, Where::Gone) else {
        unreachable!("checked above, with the column's lock held since");
    };
    if !column.host_has.load(Ordering::Acquire) {
        // SAFETY: every value is written by the fetch before the column is
        // given to anyone.
        let mut into = unsafe { BaseColumn::uninitialized(column.words) };
        let threads = crate::util::threads::worker_threads();
        // Its memory written to first, as for any fetch: see `fft::touch`.
        fft::touch(words_of_mut(&mut into), threads);
        if let Err(why) = fetch(session, &buffer, column.layout, &mut into, threads) {
            *state = Where::Card(buffer);
            return Err(why);
        }
        *state = Where::MovedOut(into);
    }
    drop(state);
    let list = session.columns();
    list.forget(column.id, buffer.bytes());
    list.moved_out += 1;
    session.release(buffer);
    Ok(true)
}

/// Makes room in the budget for `bytes` more of columns, by moving out
/// those used longest ago. If the columns in use are themselves over it,
/// the budget is: an operation has what it needs for as long as it runs.
pub(super) fn make_room(session: &mut Session<'_>, bytes: usize) -> Result<(), String> {
    while session.columns().held + bytes > session.columns().budget && move_one_out(session)? {}
    Ok(())
}

/// Moves out what is over the budget, once an operation is done with the
/// columns it held.
pub(super) fn settle(session: &mut Session<'_>) -> Result<(), String> {
    make_room(session, 0)
}

/// Some of a card's memory that is no column: a layer of a tree's hashes,
/// kept for the layer above to be made from. Dropped, it is given back.
pub struct CardWords(Option<Buffer>);

impl std::fmt::Debug for CardWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CardWords")
            .field("words", &self.words())
            .finish()
    }
}

impl CardWords {
    pub(super) const fn new(buffer: Buffer) -> Self {
        Self(Some(buffer))
    }

    pub(super) fn buffer(&self) -> &Buffer {
        self.0.as_ref().expect("held until it is dropped")
    }

    /// How many words of 32 bits it is.
    pub fn words(&self) -> usize {
        self.buffer().words()
    }
}

impl Drop for CardWords {
    fn drop(&mut self) {
        if let (Some(buffer), Ok(card)) = (self.0.take(), card::device()) {
            card.drop_later(buffer, None);
        }
    }
}

/// A column of the SIMD backend's as the words it is held in, with nothing
/// reduced.
pub(crate) fn words_of(column: &BaseColumn) -> &[u32] {
    let values: &[BaseField] = column.as_slice();
    const {
        assert!(std::mem::size_of::<BaseField>() == std::mem::size_of::<u32>());
        assert!(std::mem::align_of::<BaseField>() == std::mem::align_of::<u32>());
    }
    // SAFETY: a field element is one `u32` and nothing else
    // (`repr(transparent)`), so the same memory is as many words, for the
    // same borrow.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len()) }
}

/// The same for a column that is written.
pub(crate) fn words_of_mut(column: &mut BaseColumn) -> &mut [u32] {
    let values: &mut [BaseField] = column.as_mut_slice();
    // SAFETY: as in `words_of`, for a unique borrow. Every `u32` is a value
    // the column's type can hold: the SIMD backend's own arithmetic leaves
    // any value up to P in one, and the kernels write none above P.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u32>(), values.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card with no memory left gives a column's up: asked for a buffer
    /// it cannot give, it moves out the columns used longest ago until it
    /// can, whatever the budget says, and what it moved out is the column.
    ///
    /// The card is not filled to see it: the test has it say that it is
    /// full, to the test's own thread, once its columns hold so much.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says. Without
    /// one there is no card.
    #[test]
    fn a_card_with_no_memory_left_moves_columns_out_and_they_are_the_columns() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device().is_none() {
            eprintln!("no device is named: not run");
            return;
        }
        let card = card::device().unwrap();
        // Of a size no other test's buffers are: a buffer some launch gave
        // back is handed out again before the card is asked for memory, and
        // then the card is not found to be full.
        const WORDS: usize = (1 << 14) + 24;
        const COLUMNS: usize = 12;
        let value = |column: usize, at: usize| ((column as u32) << 24) | at as u32;
        /// The budget as it was, when the test is done with the card.
        struct Budget(usize);
        impl Drop for Budget {
            fn drop(&mut self) {
                if let Ok(mut session) = card::device().and_then(card::Device::session) {
                    session.columns().budget = self.0;
                }
            }
        }
        let (_was, before) = {
            let mut session = card.session().unwrap();
            let list = session.columns();
            let was = Budget(list.budget);
            // Out of the way until the test is done: what moves a column
            // out here is the card, and no other test's wish for room.
            list.budget = usize::MAX / 2;
            (was, list.moved_out)
        };
        // A column of the test's, kept on the card. With `full`, the card
        // has no memory left when it is asked for the column's: what its
        // columns hold is all it has. That is said with the card held, so
        // that no other test's column is let go between the saying and the
        // asking.
        let kept = |column: usize, words: usize, full: bool| {
            let mut session = card.session().unwrap();
            if full {
                card::FULL_AT.set(Some(session.columns().held()));
            }
            let buffer = session.buffer(words);
            card::FULL_AT.set(None);
            let buffer = buffer.unwrap();
            let values: Vec<u32> = (0..words).map(|at| value(column, at)).collect();
            session.send(&buffer, 0, &values).unwrap();
            CardColumn::keep(&mut session, buffer, Layout::Held)
        };
        // Three with memory to spare, and then a full card for each.
        let columns: Vec<CardColumn> = (0..COLUMNS)
            .map(|column| kept(column, WORDS, column >= 3))
            .collect();
        // And one of twice the size, for which two of these must go, or as
        // much of other tests' columns.
        let double = kept(COLUMNS, 2 * WORDS, true);
        let moved = card.session().unwrap().columns().moved_out - before;
        // Other tests' columns are on the card too, and theirs may have
        // been the ones to go: one at the least went for each column that
        // found the card full.
        assert!(
            moved >= (COLUMNS - 3 + 1) as u64,
            "{moved} columns were moved out"
        );
        for (column, there) in columns.iter().enumerate() {
            let here = there.to_host(1).unwrap();
            let right: Vec<u32> = (0..WORDS).map(|at| value(column, at)).collect();
            assert!(words_of(&here) == right, "column {column}");
        }
        let here = double.to_host(1).unwrap();
        let right: Vec<u32> = (0..2 * WORDS).map(|at| value(COLUMNS, at)).collect();
        assert!(words_of(&here) == right, "the column of twice the size");
        // That one is on the card still, and gives its values as often as
        // it is asked. Moved out now, it gives none: the host has them.
        assert!(double.pin().unwrap().is_some());
        assert!(words_of(&double.to_host(1).unwrap()) == right);
        let moved_out = |column: &CardColumn| {
            while column.pin().unwrap().is_some() {
                assert!(move_one_out(&mut card.session().unwrap()).unwrap());
            }
        };
        moved_out(&double);
        assert!(double.to_host(1).unwrap_err().contains("taken before"));
        // One moved out that the host had not read gives its values once:
        // they are its owner's from then on, and are not kept here too.
        let fresh = {
            let mut session = card.session().unwrap();
            let buffer = session.buffer(WORDS).unwrap();
            session.send(&buffer, 0, &right[..WORDS]).unwrap();
            CardColumn::keep(&mut session, buffer, Layout::Held)
        };
        moved_out(&fresh);
        assert!(*words_of(&fresh.to_host(1).unwrap()) == right[..WORDS]);
        let again = fresh.to_host(1).unwrap_err();
        assert!(again.contains("taken before"), "{again}");
    }
}
