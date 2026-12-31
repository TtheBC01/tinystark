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
//!   what the device's loader says, which for a card is what was free when
//!   it was opened less a margin, or what [`DEVICE_MEMORY_VARIABLE`] says. When a column is to be kept and the
//!   budget is spent, the columns used longest ago are **moved out**:
//!   fetched, if the host has no copy, and their memory given back. A proof
//!   larger than the card runs, more slowly, and one that fits moves
//!   nothing. With a budget of nothing every column is moved out as soon as
//!   the operation that made it is done.
//! - **Nothing is computed here.** A column moved out is the bytes the card
//!   held, in the order the host holds them.
//!
//! - **A column lent.** Where a device's memory is the host's, a column in
//!   the host's memory is lent to it and not sent: [`LentColumn`]. A driver
//!   reads it as it reads a column that is on the device. It takes none of
//!   the device's memory, is on no list and is never moved out, and it is
//!   given back, after the kernels that read it have run, before the host
//!   writes or frees the memory (`docs/METAL_ONE_MEMORY.md`).
//! - **A column made in the host's memory.** Where a device's memory is the
//!   host's, what its kernels make to be kept as a column is written in
//!   memory of the host's, lent to be written: [`column_buffer`]. The
//!   column owns that memory. The host reads it where it lies, once the
//!   kernels that write it have run, and nothing is fetched:
//!   [`CardColumn::host_memory`]. Like a column lent it takes none of the
//!   device's memory, is on no list and is never moved out, and once it is
//!   kept nothing is written to it through the device.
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
use super::traffic::For;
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
/// its columns may take: a whole number. Unset, it is the device's loader's
/// to say: for a card, what it had free when it was opened less a margin;
/// for the GPU of a Mac, whose memory is the host's too, an eighth of what
/// Metal recommends a process use. `0` keeps no column on the device past the
/// operation that made it. A column written in the host's memory, on a
/// device whose memory is the host's, takes none of it and is not counted.
pub const DEVICE_MEMORY_VARIABLE: &str = "TINYSTARK_DEVICE_MEMORY";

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
    /// The column in the host's memory, if the device's kernels wrote it
    /// there: then the buffer the column has is this memory, lent. It is
    /// read where it lies, by the host and by kernels, and written by no
    /// one, from when the column is kept until it is taken or dropped.
    home: Option<BaseColumn>,
    /// Whether the kernels that write `home` may not have run: the host
    /// waits for them before it first reads.
    unsettled: AtomicBool,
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
        if let Where::Card(mut buffer) = std::mem::replace(state, Where::Gone) {
            // The memory a buffer is goes with it, to be freed after it has
            // been given back and never before.
            if let Some(home) = self.home.take() {
                buffer.give_home(Box::new(home));
            }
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
    /// The list for a device whose columns may take `room` bytes of its
    /// memory, where [`DEVICE_MEMORY_VARIABLE`] does not say otherwise.
    pub(super) fn new(room: usize) -> Result<Self, String> {
        let budget = match std::env::var(DEVICE_MEMORY_VARIABLE) {
            Ok(bytes) if !bytes.trim().is_empty() => {
                bytes.trim().parse::<usize>().map_err(|_| {
                    format!(
                        "{DEVICE_MEMORY_VARIABLE} is {bytes:?}: it is a number of bytes, the most \
                     of a device's memory that columns may take"
                    )
                })?
            }
            _ => room,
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
    ///
    /// One that is memory of the host's, from [`column_buffer`], is a
    /// column in the host's memory: sealed, so that nothing is written to
    /// it through the device from here on, and on no list, taking none of
    /// the device's memory.
    pub(super) fn keep(session: &mut Session<'_>, mut buffer: Buffer, layout: Layout) -> Self {
        // The host's bytes and the device's are the same bytes: a column
        // in the host's memory is in the order the host holds one.
        assert!(
            !buffer.has_home() || layout.is(Layout::Held, buffer.words()),
            "a column written in the host's memory in an order that is not the host's"
        );
        let home = buffer.take_home().map(|home| {
            *home
                .downcast::<BaseColumn>()
                .expect("what owns a buffer's memory is the column it was made of")
        });
        if home.is_some() {
            session.seal(&buffer);
        }
        let list = session.columns();
        let id = list.next;
        list.next += 1;
        list.clock += 1;
        list.kept += 1;
        if home.is_none() {
            list.held += buffer.bytes();
            list.most = list.most.max(list.held);
        }
        let column = Arc::new(Resident {
            id,
            words: buffer.words(),
            layout,
            pins: AtomicUsize::new(0),
            used: AtomicU64::new(list.clock),
            host_has: AtomicBool::new(false),
            opened: Mutex::new(None),
            unsettled: AtomicBool::new(home.is_some()),
            home,
            state: Mutex::new(Where::Card(buffer)),
        });
        if column.home.is_none() {
            list.columns.insert(id, Arc::downgrade(&column));
        }
        Self(column)
    }

    /// A buffer that is memory of the host's, lent, as a column a driver
    /// reads on the device: on no list, and so of no budget and never
    /// moved out. The host has its values: they are its own.
    fn lent(session: &mut Session<'_>, buffer: Buffer) -> Self {
        assert!(buffer.is_lent());
        let list = session.columns();
        let id = list.next;
        list.next += 1;
        list.clock += 1;
        Self(Arc::new(Resident {
            id,
            words: buffer.words(),
            layout: Layout::Held,
            pins: AtomicUsize::new(0),
            used: AtomicU64::new(list.clock),
            host_has: AtomicBool::new(true),
            opened: Mutex::new(None),
            home: None,
            unsettled: AtomicBool::new(false),
            state: Mutex::new(Where::Card(buffer)),
        }))
    }

    /// Whether the column is in the host's memory, where the device's
    /// kernels wrote it: [`CardColumn::host_memory`].
    pub fn is_in_host_memory(&self) -> bool {
        self.0.home.is_some()
    }

    /// The column in the host's memory, if the device's kernels wrote it
    /// there: read where it lies, once the kernels that write it have run,
    /// which the first asking waits for. Nothing is fetched, and the
    /// device's kernels go on reading the same memory.
    ///
    /// It may take the device, and so is not asked by a thread that holds
    /// it.
    pub fn host_memory(&self) -> Result<Option<&BaseColumn>, String> {
        let Some(home) = &self.0.home else {
            return Ok(None);
        };
        if self.0.unsettled.load(Ordering::Acquire) {
            let session = card::device()?.session()?;
            if let Where::Card(buffer) = &*self.0.state() {
                session.settle(buffer)?;
            }
            self.0.unsettled.store(false, Ordering::Release);
        }
        Ok(Some(home))
    }

    /// The column in the host's memory, and no longer the device's: for a
    /// column that [`CardColumn::is_in_host_memory`]. The buffer that is
    /// that memory is given back first, once the kernels that read or
    /// write it have run, so the memory is the host's alone, to write or
    /// to free.
    ///
    /// It takes the device, and so is not asked by a thread that holds it.
    pub fn into_host_memory(mut self) -> Result<BaseColumn, String> {
        assert!(self.is_in_host_memory());
        {
            // The device first and the column second, as everywhere.
            let mut session = card::device()?.session()?;
            let lent = std::mem::replace(&mut *self.0.state(), Where::Gone);
            if let Where::Card(buffer) = lent {
                let settled = session.settle(&buffer);
                session.release(buffer);
                settled?;
            }
        }
        let column = Arc::get_mut(&mut self.0)
            .expect("a column in the host's memory is on no list, and has one owner");
        Ok(column
            .home
            .take()
            .expect("in the host's memory, as asserted"))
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
        let mut session = card::device()?.session_for(For::ToHost)?;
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
        let mut session = card::device()?.session_for(For::Rows)?;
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
        let session = card::device()?.session_for(For::Rows)?;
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

/// A column in the host's memory, lent to a device whose memory is the
/// host's: the device's kernels read it where it lies, and nothing is sent.
///
/// Dropped, it is given back: the thread waits for the kernels that read
/// the column, and from then on the memory is the host's alone. So it is
/// dropped before the memory is written or freed, and never by a thread
/// that holds the device.
pub struct LentColumn(CardColumn);

impl std::fmt::Debug for LentColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LentColumn")
            .field("words", &self.0.words())
            .finish()
    }
}

impl LentColumn {
    /// The values where the device reads them, for as long as what is
    /// returned is held.
    pub fn pin(&self) -> Result<Option<Pinned<'_>>, String> {
        self.0.pin()
    }

    /// How many values were lent.
    pub fn words(&self) -> usize {
        self.0.words()
    }
}

impl Drop for LentColumn {
    fn drop(&mut self) {
        // The device first and the column second, as everywhere.
        let session = card::device().and_then(|card| card.session());
        let lent = std::mem::replace(&mut *self.0 .0.state(), Where::Gone);
        if let (Ok(mut session), Where::Card(buffer)) = (session, lent) {
            // Waits for the kernels that read the buffer.
            session.release(buffer);
        }
    }
}

impl KernelPack {
    /// `values`, which are in the host's memory, lent to the device: a
    /// column its kernels read where it lies. Nothing, if the pack has no
    /// device, if the device's memory is not the host's, or if the memory
    /// is not what the device takes: whole pages that begin at a page,
    /// which the host's allocations of 256 kB and more are on a Mac. What
    /// is not lent is sent, as it was.
    ///
    /// It may take the device, and so is not asked by a thread that holds
    /// it.
    ///
    /// # Safety
    ///
    /// `values` stay as they are, not written and not freed, until what is
    /// returned has been dropped.
    pub unsafe fn lend_to_device(&self, values: &[u32]) -> Result<Option<LentColumn>, String> {
        if self.device.is_none() || !card::LENDS {
            return Ok(None);
        }
        let session = &mut card::device()?.session()?;
        // SAFETY: the caller's.
        let Some(buffer) = (unsafe { session.lend(values.as_ptr(), values.len()) }) else {
            return Ok(None);
        };
        Ok(Some(LentColumn(CardColumn::lent(session, buffer))))
    }

    /// How many times this process has lent the device memory of the
    /// host's, how many bytes that was, and how many of those the device
    /// has still: nothing, for a pack with no device and for a device
    /// whose memory is its own.
    pub fn device_lent(&self) -> (u64, u64, u64) {
        match (&self.device, card::device()) {
            (Some(_), Ok(card)) => card.lent(),
            _ => (0, 0, 0),
        }
    }

    /// How many times this process has lent the device memory of the
    /// host's to be written, and how many bytes that was: columns its
    /// kernels made where the host reads them. Those not given back are
    /// among the third of [`KernelPack::device_lent`].
    pub fn device_written(&self) -> (u64, u64) {
        match (&self.device, card::device()) {
            (Some(_), Ok(card)) => card.written(),
            _ => (0, 0),
        }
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
        // Counted as what it is, whatever the thread took the card for.
        let was = session.doing(For::MovedOut);
        let fetched = fetch(session, &buffer, column.layout, &mut into, threads);
        session.doing(was);
        if let Err(why) = fetched {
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

/// Whether a result of `words` values that is kept as a column is written
/// in the host's memory: where the device's memory is the host's, and the
/// values are enough to be lent.
pub(super) const fn made_in_host(words: usize) -> bool {
    card::LENDS && card::lends(words)
}

/// A buffer of `words` values for a result that is to be kept as a column
/// in the order the host holds one, [`Layout::Held`]. Where the device's
/// memory is the host's it is memory of the host's, lent to be written: a
/// column's own, which the buffer keeps until [`CardColumn::keep`] takes
/// it. It takes none of the device's memory, and no room is made for it.
///
/// Elsewhere, and where the device does not take the memory, it is the
/// device's own, and room is made in the budget for it first, as
/// [`make_room`] does: for it and for `others`, the bytes of the buffers
/// the caller has taken for columns and not yet kept, which the budget does
/// not count until they are.
pub(super) fn column_buffer(
    session: &mut Session<'_>,
    words: usize,
    others: usize,
) -> Result<Buffer, String> {
    if made_in_host(words) {
        // SAFETY: every value is written by the kernels the caller
        // launches, or the column is dropped unread: the host reads it
        // through `CardColumn::host_memory` alone, which waits for them.
        let mut home = unsafe { BaseColumn::uninitialized(words) };
        let into = words_of_mut(&mut home).as_mut_ptr();
        // SAFETY: the words are the column's own, and stay where they are
        // when the column is moved. The column is the buffer's, and then
        // the `CardColumn`'s that keeps the buffer, which lets the host
        // read it once its kernels have run and hands it out to be written
        // or freed only when the buffer has been given back.
        match unsafe { session.lend_to_write(into, words, Box::new(home)) } {
            Ok(buffer) => return Ok(buffer),
            // Not memory the device takes: the device's own, then.
            Err(home) => drop(home),
        }
    }
    make_room(session, others + 4 * words)?;
    session.buffer(words)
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
    /// What a test asks of a device it holds: some values of a buffer.
    fn read(session: &Session<'_>, buffer: &Buffer, words: usize) -> Vec<u32> {
        let mut values = vec![0u32; words];
        session.fetch(buffer, 0, &mut values).unwrap();
        values
    }

    /// A result that is kept as a column is written in the host's memory
    /// where that is the device's: it takes none of the device's, is on no
    /// list, is written no more once it is kept, and the host reads it
    /// where it lies with nothing fetched. On a card it is the card's, as
    /// it was.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says.
    #[test]
    fn a_column_is_made_in_the_hosts_memory_where_that_is_the_devices() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device().is_none() {
            eprintln!("no device is named: not run");
            return;
        }
        let card = card::device().unwrap();
        // The least that is lent, and half of it, which is not.
        let least = 1usize << 16;
        assert_eq!(made_in_host(least), card::LENDS);
        assert!(!made_in_host(least / 2) && !made_in_host(least - 1));
        let values: Vec<u32> = (0..2 * least as u32)
            .map(|at| at.wrapping_mul(0x9e37_79b9) >> 1)
            .collect();
        for words in [2 * least, least, least / 2] {
            let in_host = made_in_host(words);
            let mut session = card.session().unwrap();
            let from = session.buffer(words).unwrap();
            session.send(&from, 0, &values[..words]).unwrap();
            let (lent, written) = (card.lent(), card.written());
            let buffer = column_buffer(&mut session, words, 0).unwrap();
            // The list as it is now: room was made for the buffer when it
            // was taken, if it takes the device's memory.
            let list = session.columns();
            let before = (list.columns.len(), list.held, list.kept);
            assert_eq!(buffer.is_lent(), in_host, "{words} words");
            assert_eq!(buffer.words(), words);
            let wrote = if in_host {
                (1, 4 * words as u64)
            } else {
                (0, 0)
            };
            assert_eq!(
                card.written(),
                (written.0 + wrote.0, written.1 + wrote.1),
                "{words} words"
            );
            // What makes the column is launched, and then it is kept: a
            // copy, behind enough others that it has not run when the host
            // first asks for the column.
            let at = buffer.at(0);
            let scratch = session.buffer(words).unwrap();
            for _ in 0..48 {
                session.copy(scratch.at(0), from.at(0), words).unwrap();
            }
            session.release(scratch);
            session.copy(at, from.at(0), words).unwrap();
            let column = CardColumn::keep(&mut session, buffer, Layout::Held);
            assert_eq!(column.is_in_host_memory(), in_host);
            assert_eq!(column.words(), words);
            let list = session.columns();
            let after = (list.columns.len(), list.held, list.kept);
            if in_host {
                // On no list, and none of the device's memory.
                assert_eq!(after, (before.0, before.1, before.2 + 1));
                assert_eq!(card.lent().2, lent.2 + 1);
                // Kept, it is written no more through the device.
                let write = std::panic::AssertUnwindSafe(|| {
                    let _ = session.copy(at, from.at(0), 8);
                });
                assert!(
                    std::panic::catch_unwind(write).is_err(),
                    "written when kept"
                );
            } else {
                assert_eq!(after, (before.0 + 1, before.1 + 4 * words, before.2 + 1));
            }
            session.release(from);
            drop(session);

            // The host reads it where it lies, once the kernels that write
            // it have run. (That nothing is fetched for it is counted where
            // the device is one test's alone: `tests/backend_device.rs`.)
            let home = column.host_memory().unwrap();
            assert_eq!(home.is_some(), in_host);
            if let Some(home) = home {
                assert!(*words_of(home) == values[..words], "{words} words");
                // Asked again, by a thread that holds the device: it is
                // not taken a second time, the kernels having run.
                let session = card.session().unwrap();
                let again = column.host_memory().unwrap().expect("in the host's memory");
                assert!(std::ptr::eq(again, home));
                drop(session);
            }
            // The device reads the same memory, where it wrote it. (A
            // card's column may have been moved out for another test's.)
            // Held no longer than this: a column is not taken while a
            // driver holds it, which the compiler sees to.
            {
                let pinned = column.pin().unwrap();
                assert!(
                    pinned.is_some() || !in_host,
                    "moved out of the host's memory"
                );
                if let Some(pinned) = &pinned {
                    assert!(pinned.address() == at);
                    let mut session = card.session().unwrap();
                    let into = session.buffer(64).unwrap();
                    let last = pinned.address().further(words - 64);
                    session.copy(into.at(0), last, 64).unwrap();
                    let got = read(&session, &into, 64);
                    session.release(into);
                    assert_eq!(got, values[words - 64..words]);
                }
            }
            // Fetched whole, it is a copy, and the column is where it was.
            assert!(*words_of(&column.to_host(2).unwrap()) == values[..words]);
            assert!(column.pin().unwrap().is_some() || !in_host);
            if in_host && words > least {
                // Its bytes are the host's own, so it is kept in no order
                // but the host's: in the order a kernel reads coefficients
                // it would be refused. (What is refused is not given back:
                // the test leaves one buffer with Metal.)
                let mut session = card.session().unwrap();
                let buffer = column_buffer(&mut session, words, 0).unwrap();
                assert!(buffer.is_lent());
                let keep = std::panic::AssertUnwindSafe(|| {
                    CardColumn::keep(&mut session, buffer, Layout::Natural)
                });
                assert!(std::panic::catch_unwind(keep).is_err(), "kept transposed");
            }
            if in_host {
                // Taken: the same memory, with nothing copied, and no
                // longer the device's.
                let was = words_of(column.host_memory().unwrap().unwrap()).as_ptr();
                let taken = column.into_host_memory().unwrap();
                assert_eq!(words_of(&taken).as_ptr(), was);
                assert!(*words_of(&taken) == values[..words]);
            }
        }
    }

    /// Room is made in the budget for a column that takes the device's
    /// memory, when its buffer is taken, and for the columns its maker has
    /// taken and not kept. None is made for one written in the host's
    /// memory: nothing is moved out for it.
    #[test]
    fn room_is_made_for_a_column_that_takes_the_devices_memory_and_for_no_other() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device().is_none() {
            eprintln!("no device is named: not run");
            return;
        }
        let card = card::device().unwrap();
        const SMALL: usize = (1 << 12) + 40;
        const LARGE: usize = 1 << 17;
        assert_eq!(made_in_host(LARGE), card::LENDS);
        // All of it with the device held: no other test's column comes or
        // goes meanwhile. Four columns of the test's, so that there are
        // some to move out each time.
        let mut session = card.session().unwrap();
        let ours: Vec<CardColumn> = (0..4)
            .map(|_| {
                let buffer = session.buffer(SMALL).unwrap();
                session.send(&buffer, 0, &[9; SMALL]).unwrap();
                CardColumn::keep(&mut session, buffer, Layout::Held)
            })
            .collect();
        // Other tests' columns stay where they are: held as a driver that
        // reads one holds it, they are not moved out, and what goes is the
        // test's own.
        let mine: Vec<u64> = ours.iter().map(CardColumn::id).collect();
        let theirs: Vec<Arc<Resident>> = session
            .columns()
            .columns
            .values()
            .filter_map(Weak::upgrade)
            .filter(|column| !mine.contains(&column.id))
            .collect();
        for column in &theirs {
            column.pins.fetch_add(1, Ordering::AcqRel);
        }
        let was = session.columns().budget;
        // With no room for anything more, what is moved out for a buffer
        // of `words` values when `others` bytes are taken and not kept.
        let mut moved_for = |words: usize, others: usize| {
            let list = session.columns();
            list.budget = list.held;
            let (moved, held) = (list.moved_out, list.held);
            let buffer = column_buffer(&mut session, words, others);
            let list = session.columns();
            let gone = (list.moved_out - moved, held - list.held);
            (buffer, gone)
        };
        let (small, for_small) = moved_for(SMALL, 0);
        let (after, for_others) = moved_for(SMALL, 4 * SMALL);
        let (large, for_large) = moved_for(LARGE, 0);
        // And one that would be written in the host's memory, of memory
        // the device does not take: the device's own, with room made.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            card::LENT_NONE.set(true);
            let (refused, for_refused) = moved_for(LARGE, 0);
            card::LENT_NONE.set(false);
            let refused = refused.unwrap();
            assert!(!refused.is_lent(), "lent, where Metal made no buffer");
            assert_eq!(for_refused, (1, 4 * SMALL));
            session.release(refused);
        }
        session.columns().budget = was;
        for column in &theirs {
            column.pins.fetch_sub(1, Ordering::Release);
        }
        let buffers = [small, after, large].map(Result::unwrap);
        assert!(!buffers[0].is_lent() && !buffers[1].is_lent());
        assert_eq!(buffers[2].is_lent(), card::LENDS);
        for buffer in buffers {
            session.release(buffer);
        }
        drop(session);
        drop(theirs);
        // A small column has room made for it, as many bytes as it is: one
        // of the test's four goes. And for what its maker has taken
        // besides: two go.
        assert_eq!(for_small, (1, 4 * SMALL));
        assert_eq!(for_others, (2, 2 * 4 * SMALL));
        // One written in the host's memory has none made: nothing goes
        // for it. A card makes room for it as for any, with what there is.
        if card::LENDS {
            assert_eq!(
                for_large,
                (0, 0),
                "moved out for a column that takes no room"
            );
        } else {
            assert_eq!(for_large, (1, 4 * SMALL));
        }
        // Whatever went, the columns are their values.
        for column in &ours {
            assert!(*words_of(&column.to_host(1).unwrap()) == [9; SMALL]);
        }
    }
}
