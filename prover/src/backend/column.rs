//! A column as the tinygrad backend holds it.
//!
//! [`DeviceColumn`] is a column of the base field **in host memory, on a
//! device, or both**: `docs/DEVICE_COLUMNS.md`. An operation with a kernel
//! for the device leaves its result on the device alone, and reads its
//! columns there. Everything on the host that reads or writes a column goes
//! through three doors:
//!
//! - [`DeviceColumn::host`] reads: a column that is on the device alone is
//!   fetched, once, and is then in both places.
//! - [`DeviceColumn::host_mut`] writes: the device's copy would be stale,
//!   and is let go before the host's is handed out.
//! - [`DeviceColumn::into_host`] takes the column for good.
//!
//! Where a device's memory is the host's, a column in host memory is **lent**
//! to it: the device's kernels read the column where it lies, and nothing is
//! sent (`docs/METAL_ONE_MEMORY.md`). What was lent is given back, which
//! waits for the kernels that read it, before the second and third doors
//! hand the memory out and before the column's memory is freed.
//!
//! There, too, a column an operation left on the device **is in host
//! memory**: the device's kernels wrote it where the host reads it. The
//! first door fetches nothing: it waits, the first time, for the kernels
//! that write the column. The second and third take the memory from the
//! device, which is given back what it had of it first. Nothing is held
//! twice.
//!
//! With no device a column is always in host memory, and these are the
//! borrows they read as.
//!
//! [`HashColumn`] is a layer of a Merkle tree: its hashes in host memory,
//! always, and for the moment between two layers being made, on the device
//! as well.
//!
//! [`WeightColumn`] is a column of the extension field, which the proof
//! library asks for in one place: a point's weights for a domain. Those are
//! in host memory, as the SIMD backend holds them, or on a device, where the
//! device made them and sums columns with them.

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock};

use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::{SecureField, SECURE_EXTENSION_DEGREE};
use stwo::core::vcs::blake2_hash::Blake2sHash;
use stwo::prover::backend::simd::column::{BaseColumn, SecureColumn};
use stwo::prover::backend::Column;

use crate::kernels::{
    words_of, words_of_mut, CardColumn, CardWords, Layout, LentColumn, Place, Placed,
};
use crate::util::threads::worker_threads;

/// A column of the base field on the tinygrad backend.
pub struct DeviceColumn {
    len: usize,
    /// The column in host memory, lent to a device whose memory is the
    /// host's: asked for when a driver first reads the column on the
    /// device, and nothing where it cannot be lent. Before `host`, which
    /// it is of: a column dropped gives back what it lent, and then frees
    /// its memory.
    lent: OnceLock<Option<LentColumn>>,
    /// The column in host memory, once it is there. A column that is
    /// nowhere yet was made to be written, and is given its memory when it
    /// is first asked for.
    host: OnceLock<BaseColumn>,
    /// The column on a device, if an operation left it there. It may have
    /// been moved out since, for want of room: then it is here still, and
    /// gives the values up when the host asks. On a device whose memory is
    /// the host's it may be in host memory there, written by the device's
    /// kernels: then it is this that the host reads, and `host` has
    /// nothing until the column is written or taken.
    card: Option<CardColumn>,
}

impl DeviceColumn {
    /// A column an operation left on a device, and nowhere else.
    pub(crate) fn on_device(card: CardColumn) -> Self {
        Self {
            len: card.words(),
            lent: OnceLock::new(),
            host: OnceLock::new(),
            card: Some(card),
        }
    }

    /// A column the host has, for many operations to read on a device:
    /// lent, where the device's memory is the host's and takes it, and else
    /// sent by `keep`, once, and kept there too.
    pub(crate) fn for_device(host: BaseColumn, keep: impl FnOnce(&[u32]) -> CardColumn) -> Self {
        let column = Self::from(host);
        if column.lent().is_some() {
            return column;
        }
        let card = keep(column.words());
        assert_eq!(column.len, card.words());
        Self {
            card: Some(card),
            ..column
        }
    }

    /// The column in host memory where a device's kernels wrote it, if
    /// they did: read where it lies, once they have run.
    fn made_in_host(&self) -> Option<&BaseColumn> {
        self.card
            .as_ref()?
            .host_memory()
            .unwrap_or_else(|why| panic!("reading a column the device made: {why}"))
    }

    /// The column in host memory, as the SIMD backend holds one: fetched
    /// from the device if it was there alone, and read where it lies if the
    /// device's kernels wrote it in host memory.
    pub fn host(&self) -> &BaseColumn {
        if let Some(made) = self.made_in_host() {
            return made;
        }
        self.host.get_or_init(|| match &self.card {
            Some(card) => card
                .to_host(worker_threads())
                .unwrap_or_else(|why| panic!("fetching a column from the device: {why}")),
            // SAFETY: a column made by `uninitialized`, whose maker
            // promised that every value is written before any is read.
            None => unsafe { BaseColumn::uninitialized(self.len) },
        })
    }

    /// The column in host memory, to be written. The device's copy is let
    /// go first: what is written here is not there.
    pub fn host_mut(&mut self) -> &mut BaseColumn {
        self.leave_device();
        self.host
            .get_mut()
            .expect("in host memory, by the line above")
    }

    /// Makes the column the host's alone: in host memory, with no copy on
    /// a device and nothing of it lent.
    fn leave_device(&mut self) {
        match self.card.take() {
            // Written by the device in host memory: the memory is taken
            // from the device, which waits for the kernels that read or
            // write it.
            Some(card) if card.is_in_host_memory() => {
                let made = card
                    .into_host_memory()
                    .unwrap_or_else(|why| panic!("taking a column the device made: {why}"));
                assert!(
                    self.host.set(made).is_ok(),
                    "a column is in host memory once"
                );
            }
            card => {
                self.card = card;
                self.host();
                self.card = None;
            }
        }
        // What was lent is given back first, which waits for the kernels
        // that read it: none reads what is written from here on.
        self.lent.take();
    }

    /// The column in host memory, and no longer the backend's.
    ///
    /// What was lent of it is given back here, as for a column that is
    /// written: the rest of the column is dropped before the memory is
    /// returned, and whoever has it next may write it or free it.
    pub fn into_host(mut self) -> BaseColumn {
        self.leave_device();
        self.host
            .into_inner()
            .expect("in host memory, by the line above")
    }

    /// Whether the column is on a device now.
    pub fn is_on_device(&self) -> bool {
        self.card
            .as_ref()
            .is_some_and(|card| matches!(card.pin(), Ok(Some(_))))
    }

    /// Whether the column's host memory is lent to a device now.
    pub fn is_lent(&self) -> bool {
        matches!(self.lent.get(), Some(Some(_)))
    }

    /// The column in host memory as a device reads it there, if the
    /// device's memory is the host's and the memory is what it takes: lent
    /// the first time, and from then until the column is written, taken or
    /// dropped.
    fn lent(&self) -> Option<&LentColumn> {
        self.lent
            .get_or_init(|| {
                let kernels = super::TinygradBackend::kernels()?;
                // SAFETY: the words are the column's own. They are written
                // through `host_mut` alone and freed by `into_host`'s
                // caller or with the column, and each of those gives back
                // what was lent first.
                unsafe { kernels.lend_to_device(self.words()) }
                    .unwrap_or_else(|why| panic!("lending a column to the device: {why}"))
            })
            .as_ref()
    }

    /// Whether the column is in host memory now: the host's own, or
    /// written there by a device whose memory is the host's.
    pub fn is_in_host_memory(&self) -> bool {
        self.host.get().is_some() || self.is_made_in_host()
    }

    /// Whether the column is in host memory where a device's kernels wrote
    /// it, and is the device's to read there still.
    pub fn is_made_in_host(&self) -> bool {
        self.card
            .as_ref()
            .is_some_and(CardColumn::is_in_host_memory)
    }

    /// The column's values as the words they are held in, with nothing
    /// reduced: what the SIMD backend hashes.
    pub(crate) fn words(&self) -> &[u32] {
        words_of(self.host())
    }

    /// The same for a column that is written.
    pub(crate) fn words_mut(&mut self) -> &mut [u32] {
        words_of_mut(self.host_mut())
    }
}

/// For a driver that can read a column on a device: there, if it is there
/// in the order asked for, and else in host memory, fetched if need be.
impl Placed for DeviceColumn {
    fn rows(&self) -> usize {
        self.len
    }

    fn place(&self, layout: Layout) -> Place<'_> {
        if let Some(card) = &self.card {
            if card.layout().is(layout, self.len) {
                let pinned = card
                    .pin()
                    .unwrap_or_else(|why| panic!("reading a column on the device: {why}"));
                if let Some(pinned) = pinned {
                    return Place::Card(pinned);
                }
            }
        }
        // In host memory, then: lent, if the device takes it as the host
        // holds it, and else sent by whoever reads it.
        if layout.is(Layout::Held, self.len) {
            if let Some(lent) = self.lent() {
                let pinned = lent
                    .pin()
                    .unwrap_or_else(|why| panic!("reading a column lent to the device: {why}"));
                if let Some(pinned) = pinned {
                    return Place::Card(pinned);
                }
            }
        }
        Place::Host(self.words())
    }
}

impl std::fmt::Debug for DeviceColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceColumn")
            .field("len", &self.len)
            .field("host", &self.host.get())
            .field("device", &self.card)
            .field("made in host memory", &self.is_made_in_host())
            .field("lent", &self.is_lent())
            .finish()
    }
}

/// A copy is a column of its own, in host memory.
impl Clone for DeviceColumn {
    fn clone(&self) -> Self {
        self.host().clone().into()
    }
}

/// A column the prover built in host memory becomes the backend's by being
/// moved: nothing is copied.
impl From<BaseColumn> for DeviceColumn {
    fn from(host: BaseColumn) -> Self {
        Self {
            len: host.len(),
            lent: OnceLock::new(),
            host: OnceLock::from(host),
            card: None,
        }
    }
}

impl From<DeviceColumn> for BaseColumn {
    fn from(column: DeviceColumn) -> Self {
        column.into_host()
    }
}

/// What the proof library asks of a column. Each is the SIMD backend's own
/// for the column in host memory, so a value read or written here is the
/// value that backend reads or writes.
impl Column<BaseField> for DeviceColumn {
    fn zeros(len: usize) -> Self {
        BaseColumn::zeros(len).into()
    }

    /// A column to be written: it has no memory until it is asked for, and
    /// none of the host's ever if a device makes it.
    unsafe fn uninitialized(len: usize) -> Self {
        Self {
            len,
            lent: OnceLock::new(),
            host: OnceLock::new(),
            card: None,
        }
    }

    fn to_cpu(&self) -> Vec<BaseField> {
        self.host().to_cpu()
    }

    fn len(&self) -> usize {
        self.len
    }

    /// One value: of a column that is on the device alone, the value is
    /// read from the device, and the column stays where it is.
    ///
    /// A proof's queries ask every column of one size for the same rows.
    /// The first column asked is read a value at a time, and what it was
    /// asked for is remembered: each column after it has those rows read
    /// together, by the device's kernel for it, when it is asked for the
    /// first of them.
    fn at(&self, index: usize) -> BaseField {
        // One in host memory is read there, whoever wrote it.
        let on_device_alone = match (self.host.get(), &self.card) {
            (None, Some(card)) if !card.is_in_host_memory() => Some(card),
            _ => None,
        };
        if let Some(card) = on_device_alone {
            if let Some(value) = read_on_device(card, self.len, index) {
                // As the host holds it: whatever word the column has there.
                return BaseField::from_u32_unchecked(value);
            }
        }
        self.host().at(index)
    }

    fn set(&mut self, index: usize, value: BaseField) {
        self.host_mut().set(index, value);
    }

    fn split_at_mid(self) -> (Self, Self) {
        let (left, right) = self.into_host().split_at_mid();
        (left.into(), right.into())
    }
}

impl FromIterator<BaseField> for DeviceColumn {
    fn from_iter<I: IntoIterator<Item = BaseField>>(values: I) -> Self {
        values.into_iter().collect::<BaseColumn>().into()
    }
}

/// What columns of one length are being asked for, a value at a time.
enum Asked {
    /// The rows one column has been asked for so far: the column, by its
    /// number on the device, and the rows in the order they were asked.
    Of(u64, Vec<usize>),
    /// The rows a column was asked for, once a second column was asked for
    /// the first of them: what every column of the length is asked for.
    Together(Arc<[usize]>),
}

/// The rows to read of `column` together, now that it is asked for the row
/// `index`, if it is being asked for what another column of its length was.
fn asked_together(len: usize, column: u64, index: usize) -> Option<Arc<[usize]>> {
    static ASKED: Mutex<BTreeMap<usize, Asked>> = Mutex::new(BTreeMap::new());
    let mut asked = ASKED.lock().unwrap_or_else(|held| held.into_inner());
    let together = match asked.get_mut(&len) {
        Some(Asked::Together(rows)) if rows.contains(&index) => return Some(Arc::clone(rows)),
        Some(Asked::Of(first, rows)) if *first == column => {
            rows.push(index);
            return None;
        }
        Some(Asked::Of(_, rows)) if rows.first() == Some(&index) => Some(Arc::from(&rows[..])),
        _ => None,
    };
    match &together {
        Some(rows) => asked.insert(len, Asked::Together(Arc::clone(rows))),
        // Another column, asked for something else: its rows from here on.
        None => asked.insert(len, Asked::Of(column, vec![index])),
    };
    together
}

/// The value at `index` of a column of `len` values that is on a device,
/// read there: among rows read together, or alone. Nothing, if the column
/// is no longer there in the order the host holds it.
fn read_on_device(card: &CardColumn, len: usize, index: usize) -> Option<u32> {
    if let Some(value) = card.read_before(index) {
        return Some(value);
    }
    let failed = |why: String| -> ! { panic!("reading a value from the device: {why}") };
    let kernels = super::TinygradBackend::kernels().filter(|kernels| kernels.device_reads_rows());
    if let Some(kernels) = kernels {
        if let Some(rows) = asked_together(len, card.id(), index) {
            let read = kernels.read_rows(card, &rows);
            if read.unwrap_or_else(|why| failed(why)) {
                if let Some(value) = card.read_before(index) {
                    return Some(value);
                }
            }
        }
    }
    card.at(index).unwrap_or_else(|why| failed(why))
}

/// A layer of a Merkle tree on the tinygrad backend: its hashes, in host
/// memory.
///
/// A layer a device made is on the device too until the layer above has
/// been made from it there, by the one call that takes it. Hashes written
/// on the host let that copy go, as a column's does.
#[derive(Debug, Default)]
pub struct HashColumn {
    hashes: Vec<Blake2sHash>,
    on_device: Mutex<Option<CardWords>>,
}

impl HashColumn {
    /// A layer's hashes, with the same on a device if they are there.
    pub(crate) fn new(hashes: Vec<Blake2sHash>, on_device: Option<CardWords>) -> Self {
        Self {
            hashes,
            on_device: Mutex::new(on_device),
        }
    }

    /// The hashes.
    pub fn hashes(&self) -> &[Blake2sHash] {
        &self.hashes
    }

    /// The hashes, and no longer the backend's.
    pub fn into_hashes(self) -> Vec<Blake2sHash> {
        self.hashes
    }

    /// Whether the layer is on a device now, as well as here.
    pub fn is_on_device(&self) -> bool {
        self.on_device
            .lock()
            .unwrap_or_else(|held| held.into_inner())
            .is_some()
    }

    /// The hashes to be written: the device's copy is let go first.
    pub(crate) fn hashes_mut(&mut self) -> &mut Vec<Blake2sHash> {
        *self
            .on_device
            .get_mut()
            .unwrap_or_else(|held| held.into_inner()) = None;
        &mut self.hashes
    }

    /// The layer on a device, if it is there: taken, for the call that
    /// makes the layer above from it.
    pub(crate) fn take_device(&self) -> Option<CardWords> {
        self.on_device
            .lock()
            .unwrap_or_else(|held| held.into_inner())
            .take()
    }
}

impl Clone for HashColumn {
    fn clone(&self) -> Self {
        self.hashes.clone().into()
    }
}

impl From<Vec<Blake2sHash>> for HashColumn {
    fn from(hashes: Vec<Blake2sHash>) -> Self {
        Self::new(hashes, None)
    }
}

impl PartialEq for HashColumn {
    fn eq(&self, other: &Self) -> bool {
        self.hashes == other.hashes
    }
}

impl Deref for HashColumn {
    type Target = [Blake2sHash];

    fn deref(&self) -> &[Blake2sHash] {
        &self.hashes
    }
}

/// Each is the proof library's own for a vector of hashes.
impl Column<Blake2sHash> for HashColumn {
    fn zeros(len: usize) -> Self {
        <Vec<Blake2sHash> as Column<Blake2sHash>>::zeros(len).into()
    }

    unsafe fn uninitialized(len: usize) -> Self {
        // SAFETY: the caller's.
        unsafe { <Vec<Blake2sHash> as Column<Blake2sHash>>::uninitialized(len) }.into()
    }

    fn to_cpu(&self) -> Vec<Blake2sHash> {
        self.hashes.clone()
    }

    fn len(&self) -> usize {
        self.hashes.len()
    }

    fn at(&self, index: usize) -> Blake2sHash {
        self.hashes[index]
    }

    fn set(&mut self, index: usize, value: Blake2sHash) {
        self.hashes_mut()[index] = value;
    }

    fn split_at_mid(self) -> (Self, Self) {
        let (left, right) = Column::split_at_mid(self.hashes);
        (left.into(), right.into())
    }
}

impl FromIterator<Blake2sHash> for HashColumn {
    fn from_iter<I: IntoIterator<Item = Blake2sHash>>(hashes: I) -> Self {
        hashes.into_iter().collect::<Vec<_>>().into()
    }
}

/// The coordinates of a domain's points, in its bit-reversed order: what a
/// device makes a point's weights from, and FRI's quotient. They are the
/// same for every point and every proof, and are kept for as long as
/// anything made from them is.
#[derive(Debug)]
pub(super) struct DomainPoints {
    pub(super) x: DeviceColumn,
    pub(super) y: DeviceColumn,
}

/// A column of the extension field on the tinygrad backend: a point's
/// weights for a domain.
///
/// In host memory it is the SIMD backend's column. On a device it is one
/// column of four times as many values: for each launch's rows in turn,
/// their first coordinates, then their second, third and fourth, which is
/// how the kernel that made them wrote them and how the one that sums with
/// them reads them. The host has them only if it asks.
pub struct WeightColumn {
    len: usize,
    host: OnceLock<SecureColumn>,
    card: Option<WeightsOnDevice>,
}

/// A point's weights where a device made them.
pub(super) struct WeightsOnDevice {
    /// The weights, as [`WeightColumn`] says.
    pub(super) weights: DeviceColumn,
    /// The rows of a launch, as a power of two.
    pub(super) log_block: u32,
    /// The domain's points, which other points' weights are made from too.
    _points: Arc<DomainPoints>,
}

impl WeightColumn {
    /// Weights a device made, and left there.
    pub(super) fn on_device(card: CardColumn, log_block: u32, points: Arc<DomainPoints>) -> Self {
        let weights = DeviceColumn::on_device(card);
        assert!(weights
            .len
            .is_multiple_of(SECURE_EXTENSION_DEGREE << log_block));
        Self {
            len: weights.len / SECURE_EXTENSION_DEGREE,
            host: OnceLock::new(),
            card: Some(WeightsOnDevice {
                weights,
                log_block,
                _points: points,
            }),
        }
    }

    /// The weights on a device, if a device made them.
    pub(super) fn device(&self) -> Option<&WeightsOnDevice> {
        self.card.as_ref()
    }

    /// Whether a device made the weights, and has not been written over on
    /// the host since.
    pub fn was_made_on_device(&self) -> bool {
        self.card.is_some()
    }

    /// The column in host memory, as the SIMD backend holds one: fetched
    /// from the device, and put in that order, if a device made it.
    pub fn host(&self) -> &SecureColumn {
        self.host.get_or_init(|| match &self.card {
            Some(on_device) => {
                let words = on_device.weights.words();
                let block = 1usize << on_device.log_block;
                (0..self.len)
                    .map(|row| {
                        // The row's launch, and the row's place in it.
                        let first = SECURE_EXTENSION_DEGREE * block * (row / block) + row % block;
                        SecureField::from_m31_array(std::array::from_fn(|c| {
                            // As the device wrote it: below P.
                            BaseField::from_u32_unchecked(words[first + c * block])
                        }))
                    })
                    .collect()
            }
            // SAFETY: a column made by `uninitialized`, whose maker promised
            // that every value is written before any is read.
            None => unsafe { SecureColumn::uninitialized(self.len) },
        })
    }

    /// The column in host memory, to be written. The device's is let go
    /// first: what is written here is not there.
    pub fn host_mut(&mut self) -> &mut SecureColumn {
        self.host();
        self.card = None;
        self.host
            .get_mut()
            .expect("in host memory, by the line above")
    }

    /// The column in host memory, and no longer the backend's.
    pub fn into_host(self) -> SecureColumn {
        self.host();
        self.host
            .into_inner()
            .expect("in host memory, by the line above")
    }
}

impl std::fmt::Debug for WeightColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeightColumn")
            .field("len", &self.len)
            .field("host", &self.host.get().map(|host| host.len()))
            .field("device", &self.card.as_ref().map(|on| &on.weights))
            .finish()
    }
}

/// A copy is a column of its own, in host memory.
impl Clone for WeightColumn {
    fn clone(&self) -> Self {
        self.host().clone().into()
    }
}

impl From<SecureColumn> for WeightColumn {
    fn from(host: SecureColumn) -> Self {
        Self {
            len: host.len(),
            host: OnceLock::from(host),
            card: None,
        }
    }
}

/// Each is the SIMD backend's own for the column in host memory.
impl Column<SecureField> for WeightColumn {
    fn zeros(len: usize) -> Self {
        SecureColumn::zeros(len).into()
    }

    unsafe fn uninitialized(len: usize) -> Self {
        Self {
            len,
            host: OnceLock::new(),
            card: None,
        }
    }

    fn to_cpu(&self) -> Vec<SecureField> {
        self.host().to_cpu()
    }

    fn len(&self) -> usize {
        self.len
    }

    fn at(&self, index: usize) -> SecureField {
        self.host().at(index)
    }

    fn set(&mut self, index: usize, value: SecureField) {
        self.host_mut().set(index, value);
    }

    fn split_at_mid(self) -> (Self, Self) {
        let (left, right) = self.into_host().split_at_mid();
        (left.into(), right.into())
    }
}

impl FromIterator<SecureField> for WeightColumn {
    fn from_iter<I: IntoIterator<Item = SecureField>>(values: I) -> Self {
        values.into_iter().collect::<SecureColumn>().into()
    }
}

/// A value of the SIMD backend's whose columns are another's, lent for as
/// long as those are borrowed.
///
/// An operation left to the SIMD backend takes that backend's types by
/// reference: an evaluation, a polynomial, a column of the extension field.
/// Each owns its columns. One is made here that holds the memory of columns
/// the tinygrad backend owns, and is never dropped, so the memory is freed
/// once, by its owner. It can only be read: nothing gives it out to be
/// written or taken apart.
pub(super) struct Lent<'a, T> {
    value: ManuallyDrop<T>,
    from: PhantomData<&'a BaseColumn>,
}

impl<'a, T> Lent<'a, T> {
    /// What `make` makes of the columns it is lent. It is given the way to
    /// take a column borrowed for `'a` as one that is owned.
    ///
    /// # Safety
    ///
    /// `make` must move every column it takes into the value it returns,
    /// and that value must free its columns only by being dropped: it is
    /// not. A `make` that drops a column it took frees its owner's memory.
    pub(super) unsafe fn of(make: impl FnOnce(&dyn Fn(&'a BaseColumn) -> BaseColumn) -> T) -> Self {
        /// Stops the process if `make` unwinds. Unwinding would drop the
        /// columns it had taken, and free memory that is not theirs.
        struct NoUnwinding;
        impl Drop for NoUnwinding {
            fn drop(&mut self) {
                eprintln!("a value lent to the SIMD backend could not be made");
                std::process::abort();
            }
        }
        let guard = NoUnwinding;
        // SAFETY: a second owner of the column's memory, for a value that
        // is read and never dropped, while the column is borrowed. The
        // column's fields are a vector and a length, and a vector that is
        // only read does not touch what it points at.
        let taken = |column: &'a BaseColumn| unsafe { std::ptr::read(column) };
        let value = ManuallyDrop::new(make(&taken));
        std::mem::forget(guard);
        Self {
            value,
            from: PhantomData,
        }
    }
}

impl<T> Deref for Lent<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values that fill no whole number of the SIMD backend's vectors, with
    /// both ends of a word's range among them.
    fn values(len: usize) -> Vec<BaseField> {
        (0..len as u32)
            .map(|i| BaseField::from_u32_unchecked(i.wrapping_mul(0x9e37_79b9) % 0x7fff_ffff))
            .collect()
    }

    #[test]
    fn with_no_device_a_column_is_lent_to_nothing() {
        crate::backend::TinygradBackend::use_test_kernels();
        let kernels = crate::backend::TinygradBackend::kernels().unwrap();
        if kernels.device().is_some() {
            eprintln!("a device is named: not run");
            return;
        }
        // Of the size that is lent where there is a device to lend to.
        let column: DeviceColumn = values(1 << 16).into_iter().collect();
        assert!(matches!(column.place(Layout::Held), Place::Host(_)));
        assert!(!column.is_lent());
        assert_eq!(kernels.device_lent(), (0, 0, 0));
    }

    #[test]
    fn a_column_is_the_simd_backends_method_by_method() {
        for len in [0, 1, 15, 16, 17, 64, 100] {
            let given = values(len);
            let simd: BaseColumn = given.iter().copied().collect();
            let ours: DeviceColumn = given.iter().copied().collect();
            assert_eq!(ours.len(), simd.len(), "{len}");
            assert_eq!(ours.is_empty(), simd.is_empty(), "{len}");
            assert_eq!(ours.to_cpu(), simd.to_cpu(), "{len}");
            assert_eq!(ours.to_cpu(), given, "{len}");
            for index in 0..len {
                assert_eq!(ours.at(index), simd.at(index), "{len} at {index}");
            }
            assert_eq!(ours.words(), words_of(&simd), "{len}");

            // A write is a write of that value at that place and no other.
            let (mut ours, mut simd) = (ours, simd);
            for index in (0..len).step_by(3) {
                let value = BaseField::from_u32_unchecked(index as u32 + 7);
                ours.set(index, value);
                simd.set(index, value);
                assert_eq!(ours.at(index), value, "{len} at {index}");
            }
            assert_eq!(ours.to_cpu(), simd.to_cpu(), "{len}");

            // Words written are the values read.
            for (index, word) in ours.words_mut().iter_mut().enumerate() {
                *word = index as u32 * 5 + 1;
            }
            let written: Vec<BaseField> = (0..len as u32)
                .map(|index| BaseField::from_u32_unchecked(index * 5 + 1))
                .collect();
            assert_eq!(ours.to_cpu(), written, "{len}");

            // A copy is its own column.
            let mut copy = ours.clone();
            if len > 0 {
                copy.set(0, BaseField::from_u32_unchecked(3));
                assert_eq!(ours.at(0), written[0], "{len}");
                assert_eq!(copy.at(0), BaseField::from_u32_unchecked(3), "{len}");
            }

            // The halves are the SIMD backend's halves.
            let simd: BaseColumn = written.iter().copied().collect();
            let (left, right) = ours.split_at_mid();
            let (simd_left, simd_right) = simd.split_at_mid();
            assert_eq!(left.len(), simd_left.len(), "{len}");
            assert_eq!(right.len(), simd_right.len(), "{len}");
            assert_eq!(left.host().data.len(), simd_left.data.len(), "{len}");
            assert_eq!(right.host().data.len(), simd_right.data.len(), "{len}");
            if len % 32 == 0 {
                // Where the SIMD backend's halves are the two halves of
                // the values: a column of whole vectors. Of another it
                // halves the vectors and the length each on its own, and
                // a half cannot always be read.
                assert_eq!(left.to_cpu(), simd_left.to_cpu(), "{len}");
                assert_eq!(right.to_cpu(), simd_right.to_cpu(), "{len}");
                assert_eq!(left.to_cpu(), written[..len / 2], "{len}");
                assert_eq!(right.to_cpu(), written[len / 2..], "{len}");
            }
        }
    }

    #[test]
    fn a_new_column_is_zeros_or_of_the_length_asked() {
        for len in [0, 1, 16, 33] {
            let zeros = DeviceColumn::zeros(len);
            assert_eq!(zeros.len(), len);
            assert!(zeros.to_cpu().iter().all(|value| value.0 == 0));
            assert!(zeros
                .host()
                .data
                .iter()
                .all(|vector| vector.to_array().iter().all(|value| value.0 == 0)));
            // SAFETY: every value is written before any is read.
            let mut made = unsafe { DeviceColumn::uninitialized(len) };
            assert_eq!(made.len(), len);
            assert_eq!(made.host().data.len(), len.div_ceil(16));
            made.words_mut().fill(9);
            assert!(made.to_cpu().iter().all(|value| value.0 == 9));
        }
    }

    /// A column of the extension field in host memory is the SIMD
    /// backend's, method by method. One a device made is held to this by
    /// `tests/backend_device.rs`, which needs a card.
    #[test]
    fn a_column_of_the_extension_field_is_the_simd_backends_method_by_method() {
        let secure = |len: usize| -> Vec<SecureField> {
            let of = values(4 * len);
            of.chunks_exact(4)
                .map(|four| SecureField::from_m31_array([four[0], four[1], four[2], four[3]]))
                .collect()
        };
        for len in [0, 1, 15, 16, 17, 64, 100] {
            let given = secure(len);
            let simd: SecureColumn = given.iter().copied().collect();
            let ours: WeightColumn = given.iter().copied().collect();
            assert!(!ours.was_made_on_device() && ours.device().is_none());
            assert_eq!(ours.len(), simd.len(), "{len}");
            assert_eq!(ours.is_empty(), simd.is_empty(), "{len}");
            assert_eq!(ours.to_cpu(), simd.to_cpu(), "{len}");
            assert_eq!(ours.to_cpu(), given, "{len}");
            for index in 0..len {
                assert_eq!(ours.at(index), simd.at(index), "{len} at {index}");
            }
            assert_eq!(ours.host().data.len(), simd.data.len(), "{len}");

            // A write is a write of that value at that place and no other.
            let (mut ours, mut simd) = (ours, simd);
            for index in (0..len).step_by(3) {
                let value = given[len - 1 - index] + given[0];
                ours.set(index, value);
                simd.set(index, value);
                assert_eq!(ours.at(index), value, "{len} at {index}");
            }
            assert_eq!(ours.to_cpu(), simd.to_cpu(), "{len}");

            // A copy is its own column.
            let mut copy = ours.clone();
            if len > 0 {
                let was = ours.at(0);
                copy.set(0, was + was + given[0]);
                assert_eq!(ours.at(0), was, "{len}");
                assert_eq!(copy.at(0), was + was + given[0], "{len}");
            }

            // The halves are the SIMD backend's halves.
            let (left, right) = ours.split_at_mid();
            let (simd_left, simd_right) = simd.split_at_mid();
            assert_eq!(
                (left.len(), right.len()),
                (simd_left.len(), simd_right.len())
            );
            assert_eq!(left.host().data.len(), simd_left.data.len(), "{len}");
            assert_eq!(right.host().data.len(), simd_right.data.len(), "{len}");
            if len % 32 == 0 {
                assert_eq!(left.to_cpu(), simd_left.to_cpu(), "{len}");
                assert_eq!(right.to_cpu(), simd_right.to_cpu(), "{len}");
            }
        }
        for len in [0, 1, 16, 33] {
            let zeros = WeightColumn::zeros(len);
            assert_eq!(zeros.len(), len);
            assert_eq!(zeros.to_cpu(), SecureColumn::zeros(len).to_cpu());
            // SAFETY: nothing of it is read.
            let made = unsafe { WeightColumn::uninitialized(len) };
            assert_eq!(made.len(), len);
            assert_eq!(made.into_host().data.len(), len.div_ceil(16));
        }
        // Moved to the backend and back, it is the same memory.
        let host: SecureColumn = secure(64).into_iter().collect();
        let place = host.data.as_ptr();
        let ours = WeightColumn::from(host);
        assert_eq!(ours.host().data.as_ptr(), place);
        assert_eq!(ours.into_host().data.as_ptr(), place);
    }

    #[test]
    fn a_column_moves_to_the_backend_and_back_without_a_copy() {
        let host: BaseColumn = values(64).into_iter().collect();
        let place = host.data.as_ptr();
        let ours = DeviceColumn::from(host);
        assert_eq!(ours.host().data.as_ptr(), place);
        let back: BaseColumn = ours.into();
        assert_eq!(back.data.as_ptr(), place);
        assert_eq!(back.to_cpu(), values(64));
    }

    #[test]
    fn a_lent_value_reads_its_owners_memory_and_frees_none_of_it() {
        let owner: BaseColumn = values(48).into_iter().collect();
        {
            // SAFETY: both columns taken are moved into the pair returned.
            let lent = unsafe { Lent::of(|take| (take(&owner), take(&owner))) };
            assert_eq!(lent.0.data.as_ptr(), owner.data.as_ptr());
            assert_eq!(lent.1.to_cpu(), owner.to_cpu());
        }
        // The owner's memory is its own still: read, written and freed.
        let mut owner = owner;
        assert_eq!(owner.to_cpu(), values(48));
        owner.set(0, BaseField::from_u32_unchecked(1));
        assert_eq!(owner.at(0).0, 1);
    }
}
