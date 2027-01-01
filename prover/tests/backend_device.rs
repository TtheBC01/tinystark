//! Columns that stay on a device: `docs/DEVICE_COLUMNS.md`.
//!
//! A commitment on the tinygrad backend with a device named: its columns
//! are interpolated, extended and hashed there, and what comes back is the
//! hashes. These hold it to the SIMD backend's commitment, hash for hash
//! and value for value, with room on the device for every column, for some,
//! and for none; and they hold the column to what it says of itself: where
//! it is, what a read on the host fetches, and that a write on the host is
//! never read on the device again.
//!
//! And what follows a commitment: a column at a point, FRI's quotient and
//! FRI's folds, each from columns that are on the device, with what it
//! makes left there. These hold them to the SIMD backend's values and to
//! its proof of the opening, and count what was fetched.
//!
//! **They need a card and a pack for it**, as `tests/kernels_device.rs` says.
//! With no device named each test says so and passes. They are run one at a
//! time: the device and what is counted of it are the process's.

#![cfg(feature = "tinygrad-backend")]

mod common;

use std::sync::{Arc, Mutex, MutexGuard, Once};

use common::{cpu_pack, pack, Lcg};

use stwo::core::channel::Blake2sChannel;
use stwo::core::circle::{CirclePoint, Coset, SECURE_FIELD_CIRCLE_GEN};
use stwo::core::fields::m31::{BaseField, P};
use stwo::core::fields::qm31::SecureField;
use stwo::core::fri::FriConfig;
use stwo::core::pcs::quotients::{ColumnSampleBatch, NumeratorData};
use stwo::core::pcs::{PcsConfig, TreeVec};
use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
use stwo::core::poly::line::LineDomain;
use stwo::core::vcs::blake2_hash::Blake2sHash;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{Col, Column, ColumnOps};
use stwo::prover::fri::FriOps;
use stwo::prover::line::LineEvaluation;
use stwo::prover::mempool::BaseColumnPool;
use stwo::prover::pcs::quotient_ops::AccumulatedNumerators;
use stwo::prover::poly::circle::{CircleEvaluation, PolyOps};
use stwo::prover::poly::twiddles::TwiddleTree;
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::secure_column::SecureColumnByCoords;
use stwo::prover::vcs_lifted::ops::MerkleOpsLifted;
use stwo::prover::{AccumulationOps, CommitmentSchemeProver, CommitmentTreeProver, QuotientOps};
use tinystark_prover::air::Bus;
use tinystark_prover::backend::{ProverBackend, TinygradBackend};
use tinystark_prover::kernels::{
    device_of, DeviceColumns, Direction, Fold, KernelPack, DEVICE, DEVICE_VARIABLE, LARGE_BYTES,
};
use tinystark_prover::prove::{Entry, Num, Val};

/// How many times its trace a column is committed on, as a power of two.
const LOG_BLOWUP: u32 = 1;

static CARD: Mutex<()> = Mutex::new(());

/// The backend's kernels, with the device the environment names, and the
/// device to this test alone until what is returned is dropped; or nothing,
/// where the environment names no device.
fn device(test: &str) -> Option<(Arc<KernelPack>, MutexGuard<'static, ()>)> {
    match std::env::var(DEVICE_VARIABLE) {
        Ok(device)
            if !device.trim().is_empty()
                && device_of(&device).is_ok_and(|(kind, _)| kind != "CPU") => {}
        _ => {
            eprintln!("{test}: not run, {DEVICE_VARIABLE} names no device");
            return None;
        }
    }
    static GIVEN: Once = Once::new();
    GIVEN.call_once(|| TinygradBackend::use_kernels(pack()).unwrap());
    let alone = CARD.lock().unwrap_or_else(|held| held.into_inner());
    let kernels = TinygradBackend::kernels().unwrap();
    assert!(kernels.device().is_some());
    Some((kernels, alone))
}

/// The device's memory for columns set to so many bytes, until this is
/// dropped: then it is what it was.
struct Memory<'a> {
    kernels: &'a KernelPack,
    was: usize,
}

impl<'a> Memory<'a> {
    fn of(kernels: &'a KernelPack, bytes: usize) -> Self {
        let was = counted(kernels).budget;
        kernels.set_device_memory(bytes).unwrap();
        Self { kernels, was }
    }
}

impl Drop for Memory<'_> {
    fn drop(&mut self) {
        self.kernels.set_device_memory(self.was).unwrap();
    }
}

fn counted(kernels: &KernelPack) -> DeviceColumns {
    kernels.device_columns().unwrap()
}

fn domain(log_size: u32) -> CircleDomain {
    CanonicCoset::new(log_size).circle_domain()
}

fn held(words: &[u32]) -> BaseColumn {
    let values: Vec<BaseField> = words
        .iter()
        .map(|&word| BaseField::from_u32_unchecked(word))
        .collect();
    BaseColumn::from_cpu(&values)
}

/// A column's values as the words they are held in, with nothing reduced.
fn words(column: &impl Column<BaseField>) -> Vec<u32> {
    column.to_cpu().iter().map(|value| value.0).collect()
}

/// Values in `[0, P]`, with zero held both ways among them.
fn column(rng: &mut Lcg, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| match (rng.element(), i % 11) {
            (_, 3) => P,
            (_, 7) => 0,
            (value, _) => value,
        })
        .collect()
}

/// Columns of each size and count given, as a trace: the sizes mixed, as a
/// model's tables come.
fn trace(rng: &mut Lcg, sizes: &[(u32, usize)]) -> Vec<(u32, Vec<u32>)> {
    let most = sizes.iter().map(|&(_, count)| count).max().unwrap();
    let mut columns = Vec::new();
    for index in 0..most {
        for &(log_size, count) in sizes {
            if index < count {
                columns.push((log_size, column(rng, 1 << log_size)));
            }
        }
    }
    columns
}

fn twiddles<B: ProverBackend>(log_size: u32) -> TwiddleTree<B> {
    B::precompute_twiddles(CanonicCoset::new(log_size + 1).circle_domain().half_coset)
}

type Tree<B> = CommitmentTreeProver<B, Blake2sMerkleChannel>;

/// The trace committed as the prover commits one: interpolated, extended,
/// and hashed into a tree of `2^lifting` leaves, or of as many as the
/// largest column has.
fn commit<B: ProverBackend>(trace: &[(u32, Vec<u32>)], lifting: Option<u32>) -> Tree<B> {
    commit_on(trace, lifting, LOG_BLOWUP)
}

/// [`commit`], with each column committed on `2^log_blowup` times its
/// trace.
fn commit_on<B: ProverBackend>(
    trace: &[(u32, Vec<u32>)],
    lifting: Option<u32>,
    log_blowup: u32,
) -> Tree<B> {
    let largest = trace.iter().map(|(log_size, _)| *log_size).max().unwrap();
    let twiddles = twiddles::<B>(lifting.unwrap_or(0).max(largest + log_blowup));
    let columns = trace
        .iter()
        .map(|(log_size, values)| CircleEvaluation::new(domain(*log_size), B::column(held(values))))
        .collect();
    let polynomials = B::interpolate_columns(columns, &twiddles);
    CommitmentTreeProver::new(
        polynomials,
        log_blowup,
        &twiddles,
        false,
        lifting,
        &BaseColumnPool::new(),
    )
}

fn layers<B: ProverBackend>(tree: &Tree<B>) -> Vec<Vec<Blake2sHash>> {
    let layers = tree.commitment.layers.iter();
    layers.map(|layer| layer.to_cpu()).collect()
}

fn evaluations<B: ProverBackend>(tree: &Tree<B>) -> Vec<Vec<u32>> {
    let columns = tree.polynomials.iter();
    columns.map(|poly| words(&poly.evals.values)).collect()
}

/// Whether the device evaluates a polynomial of `2^log_size` coefficients,
/// and so leaves its evaluations there.
fn evaluated_there(kernels: &KernelPack, log_size: u32) -> bool {
    kernels.device_transforms(Direction::Evaluate, log_size)
}

/// The sizes the tests' columns are of: one that every pack for a device
/// has the FFT's kernels for, and smaller ones.
const SIZES: [(u32, usize); 3] = [(6, 5), (9, 20), (12, 19)];

#[test]
fn a_commitment_leaves_its_columns_on_the_device_and_fetches_its_hashes() {
    let test = "a_commitment_leaves_its_columns_on_the_device_and_fetches_its_hashes";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let _room = Memory::of(&kernels, 1 << 30);
    let mut rng = Lcg(931);
    let trace = trace(&mut rng, &SIZES);
    let theirs = commit::<SimdBackend>(&trace, None);

    let before = (
        kernels.device_traffic(),
        kernels.device_hashes_fetched().0,
        counted(&kernels),
    );
    let ours = commit::<TinygradBackend>(&trace, None);
    let after = (
        kernels.device_traffic(),
        kernels.device_hashes_fetched().0,
        counted(&kernels),
    );

    // The tree is the SIMD backend's, hash for hash.
    assert!(layers(&ours) == layers(&theirs));

    // Each column the device extended is there, and nowhere else: nothing
    // of it was fetched.
    let there: Vec<bool> = trace
        .iter()
        .map(|(log_size, _)| evaluated_there(&kernels, *log_size))
        .collect();
    let on_device = there.iter().filter(|there| **there).count() as u64;
    assert!(on_device >= 19, "the device extended {on_device} columns");
    for (poly, there) in ours.polynomials.iter().zip(&there) {
        assert_eq!(poly.evals.values.is_on_device(), *there);
        assert_eq!(poly.evals.values.is_in_host_memory(), !*there);
    }
    // Their coefficients were left there too, and let go.
    assert_eq!(after.2.kept - before.2.kept, 2 * on_device);
    assert_eq!(after.2.moved_out, before.2.moved_out);
    assert_eq!(after.2.fetched, before.2.fetched);
    assert_eq!(after.2.read, before.2.read);
    // What was fetched is hashes, and nothing else.
    let fetched = after.0 .2 - before.0 .2;
    assert!(fetched > 0);
    assert_eq!(fetched, after.1 - before.1);
    // And nothing the device made was sent to it. Where it extended every
    // column, what was sent is the trace, which is half of what it
    // extended, and the twiddles: less than the columns as they are
    // committed. A pack that leaves the small columns to the CPU has those
    // sent to be hashed, and is not held to this.
    if there.iter().all(|there| *there) {
        let extended: u64 = trace
            .iter()
            .map(|(log_size, _)| 4u64 << (log_size + LOG_BLOWUP))
            .sum();
        assert!(after.0 .1 - before.0 .1 < extended);
    }

    // Opened at the queries: a value at a time, read where the column is.
    let queries: Vec<usize> = vec![0, 1, 77, 4096, 4097, (1 << 13) - 1];
    let columns = |tree: &Tree<TinygradBackend>| -> Vec<Vec<u32>> {
        let all = tree.polynomials.iter().map(|poly| &poly.evals.values);
        let (values, _) = tree.commitment.decommit(&queries, all.collect());
        let of_field = |column: Vec<BaseField>| column.iter().map(|value| value.0).collect();
        values.into_iter().map(of_field).collect()
    };
    let opened = columns(&ours);
    let all = theirs.polynomials.iter().map(|poly| &poly.evals.values);
    let (values, _) = theirs.commitment.decommit(&queries, all.collect());
    for (ours, theirs) in opened.iter().zip(&values) {
        let theirs: Vec<u32> = theirs.iter().map(|value| value.0).collect();
        assert_eq!(*ours, theirs);
    }
    let read = counted(&kernels);
    assert_eq!(read.read - after.2.read, queries.len() as u64 * on_device);
    assert_eq!(read.fetched, after.2.fetched);
    for (poly, there) in ours.polynomials.iter().zip(&there) {
        assert_eq!(poly.evals.values.is_in_host_memory(), !*there);
    }

    // Read whole on the host: fetched once, the SIMD backend's values, and
    // then in both places.
    assert!(evaluations(&ours) == evaluations(&theirs));
    assert!(evaluations(&ours) == evaluations(&theirs));
    let whole = counted(&kernels);
    assert_eq!(whole.fetched - read.fetched, on_device);
    for (poly, there) in ours.polynomials.iter().zip(&there) {
        assert_eq!(poly.evals.values.is_on_device(), *there);
        assert!(poly.evals.values.is_in_host_memory());
    }

    // The tree dropped, the device holds nothing of it.
    drop(ours);
    let left = counted(&kernels);
    assert_eq!((left.columns, left.bytes), (0, 0));
}

#[test]
fn a_tree_of_any_shape_is_the_simd_backends_with_room_for_every_column_some_or_none() {
    let test = "a_tree_of_any_shape_is_the_simd_backends_with_room_for_every_column_some_or_none";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let mut rng = Lcg(932);
    // Many sizes with few columns of each, so that a compression's sixteen
    // are of several; one size alone; a tree taller than its columns; and
    // sizes on both sides of where coefficients are kept transposed.
    type Shape = (Vec<(u32, usize)>, Option<u32>);
    let shapes: Vec<Shape> = vec![
        (SIZES.to_vec(), None),
        (vec![(5, 3), (8, 7), (11, 5), (12, 9), (13, 2)], None),
        (vec![(12, 33)], None),
        (vec![(7, 2), (12, 18)], Some(15)),
        (vec![(4, 1), (12, 3), (16, 2), (17, 3)], Some(19)),
    ];
    for (sizes, lifting) in shapes {
        let trace = trace(&mut rng, &sizes);
        let theirs = commit::<SimdBackend>(&trace, lifting);
        let (their_layers, their_columns) = (layers(&theirs), evaluations(&theirs));
        // What takes room: the columns the device extends, but for those it
        // writes in host memory.
        let takes_room = |log_size: u32| {
            evaluated_there(&kernels, log_size) && !made_in_host(1 << (log_size + LOG_BLOWUP))
        };
        let extended: usize = trace
            .iter()
            .filter(|(log_size, _)| takes_room(*log_size))
            .map(|(log_size, _)| 4usize << (log_size + LOG_BLOWUP))
            .sum();
        let in_host = trace
            .iter()
            .filter(|(log_size, _)| evaluated_there(&kernels, *log_size) && !takes_room(*log_size))
            .count();
        // Room for every column, for none, and for about a third of them:
        // the last where every column the device extends takes room. Of a
        // tree with columns written in host memory, a third of the rest is
        // less than one of the coefficients' columns, which take room too.
        let rooms = [1 << 30, 0, extended / 3];
        for room in &rooms[..if in_host == 0 { 3 } else { 2 }] {
            let room = *room;
            let _room = Memory::of(&kernels, room);
            let before = counted(&kernels);
            let ours = commit::<TinygradBackend>(&trace, lifting);
            let after = counted(&kernels);
            assert!(
                layers(&ours) == their_layers,
                "{sizes:?} with room for {room}"
            );
            // A column the device wrote in host memory is there whatever
            // room there is: it takes none.
            let made_in_host = ours.polynomials.iter();
            let made_in_host = made_in_host.filter(|poly| poly.evals.values.is_made_in_host());
            assert_eq!(made_in_host.count(), in_host, "{sizes:?}");
            let on_device = ours.polynomials.iter().filter(|poly| {
                poly.evals.values.is_on_device() && !poly.evals.values.is_made_in_host()
            });
            match room {
                0 => {
                    // Every column was moved out as soon as it was made.
                    assert_eq!(on_device.count(), 0);
                    assert_eq!(
                        after.moved_out - before.moved_out,
                        after.kept - before.kept - in_host as u64
                    );
                    assert_eq!(after.bytes, 0);
                }
                room if room < extended => {
                    assert!(after.moved_out > before.moved_out, "{sizes:?}");
                    assert!(after.bytes <= room, "{sizes:?}");
                    // And never more: room is made for a column before it
                    // is made, and not found for it afterwards.
                    assert!(after.most <= room, "{sizes:?}: {}", after.most);
                    // The columns made first are the ones that went, and
                    // the last made is there.
                    let extended_there = |(log_size, _): &&(u32, Vec<u32>)| takes_room(*log_size);
                    let first = trace.iter().position(|column| extended_there(&column));
                    let last = trace.iter().rposition(|column| extended_there(&column));
                    let (first, last) = (first.unwrap(), last.unwrap());
                    assert!(!ours.polynomials[first].evals.values.is_on_device());
                    assert!(ours.polynomials[last].evals.values.is_on_device());
                    assert!(on_device.count() > 0, "{sizes:?}");
                }
                _ => assert_eq!(after.moved_out, before.moved_out),
            }
            assert!(
                evaluations(&ours) == their_columns,
                "{sizes:?} with room for {room}"
            );
        }
    }
}

type Evaluation<B> = CircleEvaluation<B, BaseField, BitReversedOrder>;

#[test]
fn a_column_being_read_on_the_device_is_not_moved_out_to_make_room() {
    let test = "a_column_being_read_on_the_device_is_not_moved_out_to_make_room";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let mut rng = Lcg(938);
    let log_size = 12;
    let values = column(&mut rng, 1 << log_size);
    let theirs = extended::<SimdBackend>(&values, log_size);
    // Room for a column's coefficients and nothing more. They are left on
    // the device, and are read there while their evaluations are made:
    // there is no room for those, and the coefficients are not what gives
    // way while they are being read.
    let _room = Memory::of(&kernels, 4 << log_size);
    let before = counted(&kernels);
    let ours = extended::<TinygradBackend>(&values, log_size);
    let after = counted(&kernels);
    assert_eq!(after.kept - before.kept, 2);
    assert_eq!(after.fetched, before.fetched);
    // Both were over the room once the evaluations were made, and went.
    assert!(!ours.values.is_on_device());
    assert_eq!(after.most, 12 << log_size);
    assert!(words(&ours.values) == words(&theirs.values));
}

#[test]
fn the_column_moved_out_is_the_one_used_longest_ago() {
    let test = "the_column_moved_out_is_the_one_used_longest_ago";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let mut rng = Lcg(937);
    let log_size = 12;
    // Room for two columns as they are committed, and for the
    // coefficients of the one being made: not for a third.
    let one = 4usize << (log_size + LOG_BLOWUP);
    let _room = Memory::of(&kernels, 2 * one + one / 2);
    let mut made = || extended::<TinygradBackend>(&column(&mut rng, 1 << log_size), log_size);
    let (first, second) = (made(), made());
    assert!(first.values.is_on_device() && second.values.is_on_device());
    // The first is read on the device, by a tree being made of it: it is
    // now the one used last.
    let before = counted(&kernels);
    leaves::<TinygradBackend>(&first.values);
    assert_eq!(counted(&kernels).fetched, before.fetched);
    let third = made();
    assert!(first.values.is_on_device() && third.values.is_on_device());
    assert!(!second.values.is_on_device());
    assert_eq!(counted(&kernels).moved_out - before.moved_out, 1);
}

/// A column of `2^log_size` values interpolated and extended, as a
/// commitment does it.
fn extended<B: ProverBackend>(values: &[u32], log_size: u32) -> Evaluation<B> {
    let twiddles = twiddles::<B>(log_size + LOG_BLOWUP);
    let column = CircleEvaluation::new(domain(log_size), B::column(held(values)));
    let poly = B::interpolate(column, &twiddles);
    B::evaluate(&poly, domain(log_size + LOG_BLOWUP), &twiddles)
}

fn leaves<B: ProverBackend>(column: &Col<B, BaseField>) -> Col<B, Blake2sHash> {
    let log_size = column.len().ilog2();
    <B as MerkleOpsLifted<Blake2sMerkleHasher>>::build_leaves(&[column], log_size)
}

fn next<B: ProverBackend>(layer: &Col<B, Blake2sHash>) -> Col<B, Blake2sHash> {
    <B as MerkleOpsLifted<Blake2sMerkleHasher>>::build_next_layer(layer)
}

#[test]
fn a_column_written_on_the_host_is_never_read_on_the_device_again() {
    let test = "a_column_written_on_the_host_is_never_read_on_the_device_again";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let _room = Memory::of(&kernels, 1 << 30);
    let mut rng = Lcg(933);
    let log_size = 12;
    let values = column(&mut rng, 1 << log_size);
    let twiddles_ours = twiddles::<TinygradBackend>(log_size + LOG_BLOWUP);
    let twiddles_theirs = twiddles::<SimdBackend>(log_size + LOG_BLOWUP);

    // One value written.
    let mut ours = extended::<TinygradBackend>(&values, log_size);
    let mut theirs = extended::<SimdBackend>(&values, log_size);
    assert!(ours.values.is_on_device() && !ours.values.is_in_host_memory());
    let written = BaseField::from_u32_unchecked(123_456_789);
    ours.values.set(77, written);
    theirs.values.set(77, written);
    assert!(!ours.values.is_on_device());
    assert!(
        leaves::<TinygradBackend>(&ours.values).to_cpu() == leaves::<SimdBackend>(&theirs.values)
    );
    let ours = TinygradBackend::interpolate(ours, &twiddles_ours);
    let theirs = SimdBackend::interpolate(theirs, &twiddles_theirs);
    assert!(words(&ours.coeffs) == words(&theirs.coeffs));

    // A whole column written, by an operation that is the host's.
    let mut ours = extended::<TinygradBackend>(&values, log_size);
    let mut theirs = extended::<SimdBackend>(&values, log_size);
    assert!(ours.values.is_on_device());
    <TinygradBackend as ColumnOps<BaseField>>::bit_reverse_column(&mut ours.values);
    <SimdBackend as ColumnOps<BaseField>>::bit_reverse_column(&mut theirs.values);
    assert!(!ours.values.is_on_device());
    assert!(
        leaves::<TinygradBackend>(&ours.values).to_cpu() == leaves::<SimdBackend>(&theirs.values)
    );
    assert!(words(&ours.values) == words(&theirs.values));

    // A column read on the host and then written: the device's copy was
    // not the only one, and is as stale.
    let mut ours = extended::<TinygradBackend>(&values, log_size);
    let mut theirs = extended::<SimdBackend>(&values, log_size);
    assert!(words(&ours.values) == words(&theirs.values));
    assert!(ours.values.is_on_device() && ours.values.is_in_host_memory());
    ours.values.set(0, written);
    theirs.values.set(0, written);
    assert!(!ours.values.is_on_device());
    assert!(
        leaves::<TinygradBackend>(&ours.values).to_cpu() == leaves::<SimdBackend>(&theirs.values)
    );

    // A layer of hashes written: the layer above is of what was written.
    let ours = extended::<TinygradBackend>(&values, log_size);
    let theirs = extended::<SimdBackend>(&values, log_size);
    let mut ours = leaves::<TinygradBackend>(&ours.values);
    let mut theirs = leaves::<SimdBackend>(&theirs.values);
    assert!(ours.is_on_device());
    let other = Blake2sHash([7; 32]);
    ours.set(5, other);
    theirs.set(5, other);
    assert!(!ours.is_on_device());
    assert!(next::<TinygradBackend>(&ours).to_cpu() == next::<SimdBackend>(&theirs));
    // And a layer is on the device for the one layer made from it.
    let ours = extended::<TinygradBackend>(&values, log_size);
    let layer = leaves::<TinygradBackend>(&ours.values);
    assert!(layer.is_on_device());
    let above = next::<TinygradBackend>(&layer);
    assert!(!layer.is_on_device());
    assert!(next::<TinygradBackend>(&layer) == above);
}

/// Whether the device's memory is the host's, so that a column in host
/// memory is lent to it and not sent: the GPU of a Mac.
fn lends() -> bool {
    DEVICE == "METAL"
}

/// Whether a column of `words` values that the device makes is written in
/// host memory, and so takes none of the device's and is never moved out:
/// where the device's memory is the host's, a column large enough to be
/// lent.
fn made_in_host(words: usize) -> bool {
    lends() && 4 * words >= LARGE_BYTES
}

#[test]
fn a_column_in_host_memory_is_lent_where_the_devices_memory_is_the_hosts() {
    let test = "a_column_in_host_memory_is_lent_where_the_devices_memory_is_the_hosts";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let _room = Memory::of(&kernels, 1 << 30);
    let mut rng = Lcg(5401);
    // The least a column is lent at: 2^16 values are 256 kB.
    let log_size = 16;
    let len = 1usize << log_size;
    let bytes = 4 * len as u64;
    let hashed = |column: &Col<TinygradBackend, BaseField>| leaves::<TinygradBackend>(column);

    // A first column hashed: what a hash of this size sends once for all
    // is sent now.
    let values = column(&mut rng, len);
    let first = TinygradBackend::column(held(&values));
    assert!(!first.is_lent() && !first.is_on_device() && first.is_in_host_memory());
    let began = kernels.device_lent();
    assert!(hashed(&first).to_cpu() == leaves::<SimdBackend>(&held(&values)));
    assert_eq!(first.is_lent(), lends());
    drop(first);
    assert_eq!(
        kernels.device_lent().2,
        began.2,
        "a column dropped is given back"
    );

    // A column a driver reads on the device is lent, once, and none of it
    // is sent; on a card it is sent, each time.
    let values = column(&mut rng, len);
    let mut ours = TinygradBackend::column(held(&values));
    let mut theirs = held(&values);
    let (lent, sent) = (kernels.device_lent(), kernels.device_traffic().1);
    for time in 1..=2u64 {
        assert!(hashed(&ours).to_cpu() == leaves::<SimdBackend>(&theirs));
        let sent = kernels.device_traffic().1 - sent;
        if lends() {
            assert!(ours.is_lent() && !ours.is_on_device());
            assert_eq!(
                kernels.device_lent(),
                (lent.0 + 1, lent.1 + bytes, lent.2 + 1)
            );
            assert!(sent < bytes / 8, "{sent} bytes sent of a column lent");
        } else {
            assert!(!ours.is_lent());
            assert_eq!(kernels.device_lent(), (0, 0, 0));
            assert!(
                sent >= time * bytes,
                "{sent} bytes sent of a column of {bytes}"
            );
        }
    }
    // The host reads it where it is, lent or not.
    assert!(words(&ours) == words(&theirs));
    assert_eq!(ours.is_lent(), lends());

    // The host writes it: given back first. And the device then reads what
    // was written, the column lent again.
    let written = BaseField::from_u32_unchecked(123_456_789);
    ours.set(77, written);
    theirs.set(77, written);
    assert!(!ours.is_lent());
    assert_eq!(kernels.device_lent().2, lent.2);
    assert!(hashed(&ours).to_cpu() == leaves::<SimdBackend>(&theirs));
    assert_eq!(ours.is_lent(), lends());
    // A whole column written, by an operation that is the host's.
    <TinygradBackend as ColumnOps<BaseField>>::bit_reverse_column(&mut ours);
    <SimdBackend as ColumnOps<BaseField>>::bit_reverse_column(&mut theirs);
    assert!(!ours.is_lent());
    assert!(hashed(&ours).to_cpu() == leaves::<SimdBackend>(&theirs));
    assert_eq!(ours.is_lent(), lends());
    let made = kernels.device_lent().0;
    assert_eq!(made, if lends() { lent.0 + 3 } else { 0 });

    // Taken for good: given back, and the values are the host's.
    let taken: BaseColumn = ours.into();
    assert_eq!(kernels.device_lent().2, lent.2);
    assert!(words(&taken) == words(&theirs));
    drop(taken);

    // A column under the least is not lent on either.
    let small = column(&mut rng, len / 2);
    let ours = TinygradBackend::column(held(&small));
    assert!(hashed(&ours).to_cpu() == leaves::<SimdBackend>(&held(&small)));
    assert!(!ours.is_lent());
    assert_eq!(kernels.device_lent().0, made);

    // Many columns made, lent and dropped: the device has what it had.
    for round in 0..3 {
        let many: Vec<_> = (0..12)
            .map(|_| TinygradBackend::column(held(&column(&mut rng, len))))
            .collect();
        for one in &many {
            assert_eq!(hashed(one).len(), len);
        }
        let (now_made, _, now) = kernels.device_lent();
        if lends() {
            assert!(many.iter().all(|one| one.is_lent()));
            assert_eq!((now_made, now), (made + 12 * (round + 1), lent.2 + 12));
        }
        drop(many);
        assert_eq!(kernels.device_lent().2, lent.2, "round {round}");
    }

    // A column that an operation takes, and drops with the kernels it
    // launched still to read it: given back when they have run, and what
    // they made is the SIMD backend's.
    if evaluated_there(&kernels, log_size) {
        let values = column(&mut rng, len);
        let twiddles_ours = twiddles::<TinygradBackend>(log_size);
        let twiddles_theirs = twiddles::<SimdBackend>(log_size);
        let before = kernels.device_lent();
        let ours = CircleEvaluation::new(domain(log_size), TinygradBackend::column(held(&values)));
        let theirs = CircleEvaluation::new(domain(log_size), held(&values));
        let ours = TinygradBackend::interpolate(ours, &twiddles_ours);
        let after = kernels.device_lent();
        assert_eq!(
            after.2, before.2,
            "dropped by the operation, and given back"
        );
        assert_eq!(after.0 - before.0, u64::from(lends()));
        assert!(ours.coeffs.is_on_device());
        let theirs = SimdBackend::interpolate(theirs, &twiddles_theirs);
        assert!(words(&ours.coeffs) == words(&theirs.coeffs));
    } else {
        eprintln!("{test}: the device has no FFT of 2^{log_size}: the last part is not run");
    }
}

#[test]
fn a_column_on_the_device_is_read_copied_and_taken_as_the_simd_backends() {
    let test = "a_column_on_the_device_is_read_copied_and_taken_as_the_simd_backends";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let _room = Memory::of(&kernels, 1 << 30);
    let mut rng = Lcg(934);
    let log_size = 12;
    let values = column(&mut rng, 1 << log_size);
    let theirs = extended::<SimdBackend>(&values, log_size);

    // One value at a time, from the device, and the column stays there.
    let ours = extended::<TinygradBackend>(&values, log_size);
    let before = counted(&kernels);
    for index in (0..ours.values.len()).step_by(61) {
        assert_eq!(ours.values.at(index), theirs.values.at(index), "{index}");
    }
    let after = counted(&kernels);
    assert_eq!(
        after.read - before.read,
        ours.values.len().div_ceil(61) as u64
    );
    assert_eq!(after.fetched, before.fetched);
    assert!(ours.values.is_on_device() && !ours.values.is_in_host_memory());

    // A copy is a column of its own, in host memory; the first is where it
    // was, and now in host memory too.
    let mut copy = ours.values.clone();
    assert!(!copy.is_on_device() && copy.is_in_host_memory());
    assert!(words(&copy) == words(&theirs.values));
    copy.set(3, BaseField::from_u32_unchecked(5));
    assert!(ours.values.is_on_device());
    assert!(words(&ours.values) == words(&theirs.values));
    assert_eq!(counted(&kernels).fetched - after.fetched, 1);

    // Interpolated again, from where it is.
    let ours = extended::<TinygradBackend>(&values, log_size);
    assert!(ours.values.is_on_device() && !ours.values.is_in_host_memory());
    let larger = log_size + LOG_BLOWUP;
    let again = TinygradBackend::interpolate(ours, &twiddles::<TinygradBackend>(larger));
    let their_own = SimdBackend::interpolate(theirs.clone(), &twiddles::<SimdBackend>(larger));
    assert!(words(&again.coeffs) == words(&their_own.coeffs));

    // Told that it has no room left, the device gives up what it holds at
    // once, and what it gave up is the column.
    let ours = extended::<TinygradBackend>(&values, log_size);
    assert!(ours.values.is_on_device());
    let before = counted(&kernels);
    kernels.set_device_memory(0).unwrap();
    assert!(!ours.values.is_on_device());
    assert!(counted(&kernels).moved_out > before.moved_out);
    assert_eq!(counted(&kernels).bytes, 0);
    assert!(words(&ours.values) == words(&theirs.values));
    kernels.set_device_memory(1 << 30).unwrap();

    // Taken apart on the host.
    let ours = extended::<TinygradBackend>(&values, log_size);
    let (left, right) = ours.values.split_at_mid();
    let (their_left, their_right) = theirs.values.clone().split_at_mid();
    assert!(words(&left) == words(&their_left) && words(&right) == words(&their_right));
}

#[test]
fn coefficients_left_on_the_device_are_the_simd_backends_in_the_order_it_keeps_them() {
    let test = "coefficients_left_on_the_device_are_the_simd_backends_in_the_order_it_keeps_them";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let mut rng = Lcg(935);
    /// The places a column of coefficients is read at, a value at a time.
    const SINGLE: [usize; 6] = [0, 1, 17, 4099, 70_001, 131_071];
    // Up to where the SIMD backend keeps coefficients in their natural
    // order, and past it.
    for log_size in [9u32, 12, 16, 17, 18] {
        if !kernels.device_transforms(Direction::Interpolate, log_size) {
            eprintln!("the device does not interpolate 2^{log_size} values: not run");
            continue;
        }
        let values = column(&mut rng, 1 << log_size);
        let interpolated = |room: usize| {
            let _room = Memory::of(&kernels, room);
            let twiddles = twiddles::<TinygradBackend>(log_size + LOG_BLOWUP);
            let column = CircleEvaluation::new(
                domain(log_size),
                <TinygradBackend as ProverBackend>::column(held(&values)),
            );
            let poly = TinygradBackend::interpolate(column, &twiddles);
            assert_eq!(poly.coeffs.is_on_device(), room > 0);
            // Extended from where they are, before they are read.
            let on = domain(log_size + LOG_BLOWUP);
            let evaluated = words(&TinygradBackend::evaluate(&poly, on, &twiddles).values);
            // Read a value at a time, and hashed as a column is: both are
            // of the order the host keeps them in, which above 2^16 is not
            // the order they are in on the device.
            let single: Vec<u32> = SINGLE
                .iter()
                .map(|at| poly.coeffs.at(at % poly.coeffs.len()).0)
                .collect();
            let hashed = leaves::<TinygradBackend>(&poly.coeffs).to_cpu();
            (words(&poly.coeffs), evaluated, single, hashed)
        };
        let twiddles = twiddles::<SimdBackend>(log_size + LOG_BLOWUP);
        let column = CircleEvaluation::new(domain(log_size), held(&values));
        let poly = SimdBackend::interpolate(column, &twiddles);
        let on = domain(log_size + LOG_BLOWUP);
        let theirs = (
            words(&poly.coeffs),
            words(&SimdBackend::evaluate(&poly, on, &twiddles).values),
            SINGLE
                .iter()
                .map(|at| poly.coeffs.at(at % poly.coeffs.len()).0)
                .collect::<Vec<u32>>(),
            leaves::<SimdBackend>(&poly.coeffs),
        );
        assert!(interpolated(1 << 30) == theirs, "2^{log_size} values");
        assert!(interpolated(0) == theirs, "2^{log_size} values, moved out");
    }
}

/// A point of the circle over the extension field, off every domain.
fn point(index: u128) -> CirclePoint<SecureField> {
    SECURE_FIELD_CIRCLE_GEN.mul(index)
}

fn element(rng: &mut Lcg) -> SecureField {
    SecureField::from_u32_unchecked(rng.element(), rng.element(), rng.element(), rng.element())
}

/// A value of the extension field as its four coordinates, each below P:
/// the SIMD backend may hold a zero as P.
fn reduced(value: SecureField) -> [u32; 4] {
    value.to_m31_array().map(|coordinate| coordinate.0 % P)
}

/// The bytes fetched from the device so far that were not a tree's hashes.
fn fetched_but_hashes(kernels: &KernelPack) -> u64 {
    kernels.device_traffic().2 - kernels.device_hashes_fetched().0
}

type Four = [Vec<u32>; 4];

/// The four coordinates of a column of the extension field, fetched if
/// they were on the device.
fn four_of<B: ProverBackend>(column: &SecureColumnByCoords<B>) -> Four {
    std::array::from_fn(|c| words(&column.columns[c]))
}

fn secure<B: ProverBackend>(coordinates: &Four) -> SecureColumnByCoords<B> {
    SecureColumnByCoords {
        columns: std::array::from_fn(|c| B::column(held(&coordinates[c]))),
    }
}

/// Whether each coordinate is on the device, and none in host memory.
fn there_alone(column: &SecureColumnByCoords<TinygradBackend>) -> bool {
    let mut columns = column.columns.iter();
    columns.all(|one| one.is_on_device() && !one.is_in_host_memory())
}

/// What the device was sent and what it gave back for each purpose, by the
/// purpose's name, since `before` was read: the purposes of anything.
fn copied_since(
    kernels: &KernelPack,
    before: &[(&'static str, u64, u64)],
) -> Vec<(&'static str, u64, u64)> {
    kernels
        .device_traffic_by_purpose()
        .iter()
        .zip(before)
        .map(|(now, then)| (now.0, now.1 - then.1, now.2 - then.2))
        .filter(|row| row.1 + row.2 > 0)
        .collect()
}

#[test]
fn a_points_weights_made_on_the_device_are_the_simd_backends_and_columns_are_summed_there() {
    let test =
        "a_points_weights_made_on_the_device_are_the_simd_backends_and_columns_are_summed_there";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let _room = Memory::of(&kernels, 1 << 30);
    let mut rng = Lcg(941);
    let mut made_there = 0;
    // A domain of one launch's rows, of several launches, and of the
    // smallest the device makes weights for; one of a single vector is the
    // SIMD backend's own.
    for log_size in [4u32, 5, 8, 12, 13, 16, 17] {
        let coset = CanonicCoset::new(log_size);
        let rows = 1usize << log_size;
        let on_device = log_size > 4 && kernels.device_weights(rows);
        for index in [3u128, 1_000_003] {
            let at = point(index + u128::from(log_size));
            let mut theirs = SimdBackend::barycentric_weights(coset, at);
            let before = (counted(&kernels), kernels.device_traffic().2);
            let by_purpose = kernels.device_traffic_by_purpose();
            let written = kernels.device_written().0;
            let mut ours = TinygradBackend::barycentric_weights(coset, at);
            let after = (counted(&kernels), kernels.device_traffic().2);
            // The weights are one column of four values a row: written in
            // host memory where the device's memory is the host's.
            assert_eq!(
                kernels.device_written().0 - written,
                u64::from(on_device && made_in_host(4 * rows)),
                "2^{log_size}"
            );
            // What was sent for them is counted as theirs: their
            // constants, and the domain's points, which stay on the device
            // for the next point.
            let copied = copied_since(&kernels, &by_purpose);
            let theirs_alone = ["a point's weights", "a host's column sent to stay"];
            assert!(
                copied.iter().all(|row| theirs_alone.contains(&row.0)),
                "2^{log_size}: {copied:?}"
            );
            // The domain's points are sent to stay for its first point,
            // and never where they are lent: the device reads them in host
            // memory, and writes the weights there too.
            let stays = copied.iter().any(|row| row.0 == theirs_alone[1]);
            if made_in_host(rows) {
                assert!(!stays, "2^{log_size}: {copied:?}");
            } else if on_device && index == 3 {
                assert!(stays, "2^{log_size}: {copied:?}");
            }
            assert_eq!(ours.was_made_on_device(), on_device, "2^{log_size}");
            assert_eq!(ours.len(), rows);
            // Made there from the domain's points, which were sent: nothing
            // came back.
            assert_eq!(after.1, before.1, "2^{log_size}");
            assert_eq!(after.0.fetched, before.0.fetched);
            if !on_device {
                assert_eq!(after.0.kept, before.0.kept);
            }

            // A column summed with them where it is. Half as many values
            // extended: an evaluation the device made and left there.
            let values = column(&mut rng, rows / 2);
            let column_theirs = extended::<SimdBackend>(&values, log_size - 1);
            let want = SimdBackend::barycentric_eval_at_point(&column_theirs, &theirs);
            let column_ours = extended::<TinygradBackend>(&values, log_size - 1);
            let there = column_ours.values.is_on_device();
            let before = (counted(&kernels), kernels.device_traffic());
            let by_purpose = kernels.device_traffic_by_purpose();
            let got = TinygradBackend::barycentric_eval_at_point(&column_ours, &ours);
            let after = (counted(&kernels), kernels.device_traffic());
            if on_device {
                // The sum's copies are counted as the sum's, and they are
                // all the copies there were.
                let sent = after.1 .1 - before.1 .1;
                let fetched = after.1 .2 - before.1 .2;
                assert_eq!(
                    copied_since(&kernels, &by_purpose),
                    vec![("a column times weights", sent, fetched)],
                    "2^{log_size}"
                );
            }
            assert_eq!(got, want, "2^{log_size}");
            if on_device {
                made_there += 1;
                // What came back is the sum's parts, four words for each
                // run of a launch's rows: no column, and no weights. A
                // launch of 2^12 rows and more has a part for 256 rows.
                assert_eq!(after.0.fetched, before.0.fetched);
                let back = after.1 .2 - before.1 .2;
                assert!(back >= 4 * 4 * 16, "2^{log_size}: {back} bytes");
                if log_size >= 12 {
                    assert!(back <= rows as u64 / 4, "2^{log_size}: {back} bytes");
                }
                assert_eq!(column_ours.values.is_on_device(), there);
                // In one place or the other, or in host memory where the
                // device wrote it, which is both.
                let both = column_ours.values.is_made_in_host();
                assert_eq!(both, there && made_in_host(rows));
                assert_eq!(column_ours.values.is_in_host_memory(), !there || both);
                if there {
                    // Nor was the column sent: it was read where it is.
                    assert!(after.1 .1 - before.1 .1 < 4 * rows as u64);
                }
            }
            // One in host memory is sent, and its sum is the same.
            let in_host_memory = CircleEvaluation::new(
                domain(log_size),
                <TinygradBackend as ProverBackend>::column(held(&words(&column_theirs.values))),
            );
            let got = TinygradBackend::barycentric_eval_at_point(&in_host_memory, &ours);
            assert_eq!(got, want, "2^{log_size}, from host memory");

            // The weights themselves, read on the host: the SIMD backend's,
            // value for value, in its order.
            let (read, theirs_read) = (ours.to_cpu(), theirs.to_cpu());
            assert_eq!(read.len(), rows);
            let same = read.iter().zip(&theirs_read);
            assert!(
                same.clone()
                    .all(|(ours, theirs)| reduced(*ours) == reduced(*theirs)),
                "2^{log_size}: {:?}",
                same.clone()
                    .position(|(ours, theirs)| reduced(*ours) != reduced(*theirs))
            );
            for index in [0, 1, rows / 2 + 1, rows - 1] {
                assert_eq!(reduced(ours.at(index)), reduced(theirs.at(index)));
            }
            assert_eq!(ours.was_made_on_device(), on_device);

            // One weight written on the host: the device's are stale, and
            // are let go. The sum is of what was written.
            let written = element(&mut rng);
            ours.set(rows - 3, written);
            theirs.set(rows - 3, written);
            assert!(!ours.was_made_on_device());
            let want = SimdBackend::barycentric_eval_at_point(&column_theirs, &theirs);
            let got = TinygradBackend::barycentric_eval_at_point(&column_ours, &ours);
            assert_eq!(got, want, "2^{log_size}, a weight written");
        }
    }
    assert!(made_there >= 2, "the device made no weights");
    // The weights dropped, and the domains' points with them, the device
    // holds nothing.
    let left = counted(&kernels);
    assert_eq!((left.columns, left.bytes), (0, 0));
}

/// The proof library's own opening of a commitment, on either backend:
/// trees committed, every column sampled at a point or two, the quotient
/// made and FRI run on it, and the trees opened at the queries. Returns the
/// proof as its text.
fn opened<B: ProverBackend>(traces: &[Vec<(u32, Vec<u32>)>]) -> String {
    let config = PcsConfig {
        pow_bits: 3,
        fri_config: FriConfig::new(0, LOG_BLOWUP, 7, 1),
        lifting_log_size: None,
    };
    let largest = traces.iter().flatten().map(|(log_size, _)| *log_size);
    let twiddles = twiddles::<B>(largest.max().unwrap() + LOG_BLOWUP);
    let channel = &mut Blake2sChannel::default();
    let mut scheme = CommitmentSchemeProver::<B, Blake2sMerkleChannel>::new(config, &twiddles);
    for trace in traces {
        let mut builder = scheme.tree_builder();
        let columns = trace.iter().map(|(log_size, values)| {
            CircleEvaluation::new(domain(*log_size), B::column(held(values)))
        });
        builder.extend_evals(columns.collect());
        builder.commit(channel);
    }
    // Every column at one point, and some at a second.
    let (first, second) = (point(77_777), point(1_234_567));
    let sampled = traces.iter().map(|trace| {
        let columns = (0..trace.len()).map(|index| match index % 3 {
            0 => vec![first, second],
            _ => vec![first],
        });
        columns.collect()
    });
    let proof = scheme.prove_values(TreeVec::new(sampled.collect()), channel);
    format!("{:?}", proof.proof)
}

#[test]
fn a_commitment_opened_on_the_device_is_the_simd_backends_proof_and_fetches_no_column() {
    let test = "a_commitment_opened_on_the_device_is_the_simd_backends_proof_and_fetches_no_column";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let mut rng = Lcg(942);
    // Two trees, as a proof has several: the first with a column smaller
    // than any of the second's.
    let traces = vec![trace(&mut rng, &[(5, 2), (12, 3)]), trace(&mut rng, &SIZES)];
    let theirs = opened::<SimdBackend>(&traces);
    let every_column_there = traces
        .iter()
        .flatten()
        .all(|(log_size, _)| evaluated_there(&kernels, *log_size));
    let extended: u64 = traces
        .iter()
        .flatten()
        .map(|(log_size, _)| 4u64 << (log_size + LOG_BLOWUP))
        .sum();
    // Room for every column, for none, and for about a third of them.
    for room in [1usize << 30, 0, extended as usize / 3] {
        let _room = Memory::of(&kernels, room);
        let before = (counted(&kernels), fetched_but_hashes(&kernels));
        let ours = opened::<TinygradBackend>(&traces);
        let after = (counted(&kernels), fetched_but_hashes(&kernels));
        assert!(ours == theirs, "with room for {room}");
        if room == 1 << 30 {
            assert_eq!(after.0.moved_out, before.0.moved_out);
            // The trees were opened at the queries a value at a time, read
            // from the device.
            assert!(after.0.read > before.0.read);
            if every_column_there {
                // And no column of a tree came back whole: what did, beyond
                // the hashes, is the sums' parts, the values at the queries,
                // sixteen at a time, and the last few values of FRI's lines.
                // These columns are small, and it is still under a quarter
                // of them as they are committed.
                let back = after.1 - before.1;
                assert!(back < extended / 4, "{back} bytes of {extended}");
            }
        } else {
            assert!(after.0.moved_out > before.0.moved_out);
        }
        // The proof made, the device holds nothing of it.
        let left = counted(&kernels);
        assert_eq!((left.columns, left.bytes), (0, 0), "with room for {room}");
    }
}

#[test]
fn the_quotient_and_the_folds_are_made_on_the_device_from_columns_that_are_there() {
    let test = "the_quotient_and_the_folds_are_made_on_the_device_from_columns_that_are_there";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let _room = Memory::of(&kernels, 1 << 30);
    let mut rng = Lcg(943);
    let log_size = 12;
    let lifting = log_size + LOG_BLOWUP;
    let rows = 1usize << log_size;
    assert!(kernels.device_numerators(rows) && kernels.device_quotients(rows));
    let count = 23;
    let values: Vec<Vec<u32>> = (0..count).map(|_| column(&mut rng, rows)).collect();
    let ours: Vec<_> = values
        .iter()
        .map(|values| extended::<TinygradBackend>(values, log_size))
        .collect();
    let theirs: Vec<_> = values
        .iter()
        .map(|values| extended::<SimdBackend>(values, log_size))
        .collect();
    assert!(ours.iter().all(|column| column.values.is_on_device()));
    // Two points: one samples every column, the other a few.
    let batches: Vec<ColumnSampleBatch> = [(0..count).collect::<Vec<_>>(), vec![1, 5, 6]]
        .iter()
        .enumerate()
        .map(|(index, columns)| ColumnSampleBatch {
            point: point(5000 + index as u128),
            cols_vals_randpows: columns
                .iter()
                .map(|&column_index| NumeratorData {
                    column_index,
                    sample_value: element(&mut rng),
                    random_coeff: element(&mut rng),
                })
                .collect(),
        })
        .collect();
    // A third point's numerators, of a smaller domain: in host memory, as
    // those of a table too small for the device are.
    let smaller = (
        std::array::from_fn(|_| column(&mut rng, rows >> 3)),
        element(&mut rng),
    );
    let simd_tree = twiddles::<SimdBackend>(lifting);
    let tree = twiddles::<TinygradBackend>(lifting);

    let mut want = Vec::new();
    SimdBackend::accumulate_numerators(
        &theirs.iter().collect::<Vec<_>>(),
        &batches,
        &mut want,
        LOG_BLOWUP,
    );
    let want_sums: Vec<Four> = want
        .iter()
        .map(|acc| four_of(&acc.partial_numerators_acc))
        .collect();
    // The second point's and the third's are of one point in the quotient:
    // the smaller lifted and added to the larger.
    let lifted = |acc: AccumulatedNumerators<SimdBackend>| {
        SimdBackend::lift_and_accumulate(vec![secure(&smaller.0), acc.partial_numerators_acc])
            .unwrap()
    };
    let second = want.pop().unwrap();
    let (at, first_term) = (second.sample_point, second.first_linear_term_acc);
    let want_lifted = lifted(second);
    let want_lifted_words = four_of(&want_lifted);
    want.push(AccumulatedNumerators {
        sample_point: at,
        partial_numerators_acc: want_lifted,
        first_linear_term_acc: first_term + smaller.1,
    });
    let want_quotient =
        SimdBackend::compute_quotients_and_combine(want, lifting, LOG_BLOWUP, &simd_tree);
    let alpha = element(&mut rng);
    let want_line = SimdBackend::fold_circle_into_line(&want_quotient, alpha, &simd_tree);
    let want_folded = SimdBackend::fold_line(&want_line, alpha * alpha, &simd_tree, 1);

    // Ours, from the columns where they are. Nothing is fetched until the
    // values are asked for below.
    let before = (counted(&kernels), kernels.device_traffic().2);
    let mut made = Vec::new();
    TinygradBackend::accumulate_numerators(
        &ours.iter().collect::<Vec<_>>(),
        &batches,
        &mut made,
        LOG_BLOWUP,
    );
    assert_eq!(made.len(), 2);
    assert!(made
        .iter()
        .all(|acc| there_alone(&acc.partial_numerators_acc)));
    let second = made.pop().unwrap();
    let second_sums = second.partial_numerators_acc;
    let kept_first = made.pop().unwrap();
    let ours_lifted =
        TinygradBackend::lift_and_accumulate(vec![secure(&smaller.0), second_sums]).unwrap();
    assert!(there_alone(&ours_lifted));
    // The sums are read again below, and the quotient takes them: made
    // twice, the first time to be looked at.
    let again = |made: &mut Vec<AccumulatedNumerators<TinygradBackend>>| {
        TinygradBackend::accumulate_numerators(
            &ours.iter().collect::<Vec<_>>(),
            &batches,
            made,
            LOG_BLOWUP,
        );
    };
    let mut for_quotient = Vec::new();
    again(&mut for_quotient);
    let second = for_quotient.pop().unwrap();
    let relifted = TinygradBackend::lift_and_accumulate(vec![
        secure(&smaller.0),
        second.partial_numerators_acc,
    ])
    .unwrap();
    for_quotient.push(AccumulatedNumerators {
        sample_point: at,
        partial_numerators_acc: relifted,
        first_linear_term_acc: first_term + smaller.1,
    });
    let quotient =
        TinygradBackend::compute_quotients_and_combine(for_quotient, lifting, LOG_BLOWUP, &tree);
    assert!(there_alone(&quotient.values));
    let line = TinygradBackend::fold_circle_into_line(&quotient, alpha, &tree);
    assert_eq!(
        there_alone(&line.values),
        kernels.device_folds(Fold::CircleIntoLine, rows)
    );
    let folded_there = kernels.device_folds(Fold::Line, rows / 2);
    let folded = TinygradBackend::fold_line(&line, alpha * alpha, &tree, 1);
    assert_eq!(there_alone(&folded.values), folded_there);
    let after = (counted(&kernels), kernels.device_traffic().2);
    assert_eq!(after.0.moved_out, before.0.moved_out);
    if folded_there {
        // Not one word came back from the device for any of it.
        assert_eq!(after.1, before.1);
        assert_eq!(after.0.fetched, before.0.fetched);
        assert_eq!(after.0.read, before.0.read);
    }
    // The columns were read where they are.
    assert!(ours
        .iter()
        .all(|column| column.values.is_on_device() && !column.values.is_in_host_memory()));

    // And each is the SIMD backend's, word for word.
    assert!(four_of(&kept_first.partial_numerators_acc) == want_sums[0]);
    assert_eq!(kept_first.sample_point, batches[0].point);
    assert!(four_of(&ours_lifted) == want_lifted_words);
    assert!(four_of(&quotient.values) == four_of(&want_quotient.values));
    assert_eq!(quotient.domain, want_quotient.domain);
    assert!(four_of(&line.values) == four_of(&want_line.values));
    assert_eq!(line.domain().coset(), want_line.domain().coset());
    assert!(four_of(&folded.values) == four_of(&want_folded.values));

    // A line in host memory is folded on the device too, and is the same:
    // sent, for the fold alone.
    let on = LineDomain::new(Coset::half_odds(log_size));
    let held_line: Four = std::array::from_fn(|_| column(&mut rng, rows));
    let want = SimdBackend::fold_line(
        &LineEvaluation::new(on, secure(&held_line)),
        alpha,
        &simd_tree,
        2,
    );
    let got = TinygradBackend::fold_line(
        &LineEvaluation::new(on, secure(&held_line)),
        alpha,
        &tree,
        2,
    );
    assert!(four_of(&got.values) == four_of(&want.values));
    // And a circle's evaluations that were written on the host after the
    // device made them: what is folded is what was written.
    let mut ours_written = TinygradBackend::compute_quotients_and_combine(
        vec![AccumulatedNumerators {
            sample_point: at,
            partial_numerators_acc: secure(&held_line),
            first_linear_term_acc: first_term,
        }],
        lifting,
        LOG_BLOWUP,
        &tree,
    );
    let mut theirs_written = SimdBackend::compute_quotients_and_combine(
        vec![AccumulatedNumerators {
            sample_point: at,
            partial_numerators_acc: secure(&held_line),
            first_linear_term_acc: first_term,
        }],
        lifting,
        LOG_BLOWUP,
        &simd_tree,
    );
    assert!(there_alone(&ours_written.values));
    let written = BaseField::from_u32_unchecked(987_654_321);
    ours_written.values.columns[2].set(40, written);
    theirs_written.values.columns[2].set(40, written);
    assert!(!ours_written.values.columns[2].is_on_device());
    let got = TinygradBackend::fold_circle_into_line(&ours_written, alpha, &tree);
    let want = SimdBackend::fold_circle_into_line(&theirs_written, alpha, &simd_tree);
    assert!(four_of(&got.values) == four_of(&want.values));
}

#[test]
fn room_is_made_for_what_follows_a_commitment_before_it_is_kept() {
    let test = "room_is_made_for_what_follows_a_commitment_before_it_is_kept";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let mut rng = Lcg(944);
    let log_size = 12;
    let rows = 1usize << log_size;
    let tree = twiddles::<TinygradBackend>(log_size + 1);
    // Each of these leaves a column of the extension field of 2^12 rows on
    // the device, from columns in host memory, which are sent for the call
    // alone: a line folded, a point's numerators, and a sum lifted.
    let one = 4 * 4 * rows;
    let alpha = element(&mut rng);
    let line: Four = std::array::from_fn(|_| column(&mut rng, 2 * rows));
    let on = LineDomain::new(Coset::half_odds(log_size + 1));
    let folded = || {
        TinygradBackend::fold_line(&LineEvaluation::new(on, secure(&line)), alpha, &tree, 1).values
    };
    let columns: Vec<Evaluation<TinygradBackend>> = (0..5)
        .map(|_| {
            let values = held(&column(&mut rng, 2 * rows));
            CircleEvaluation::new(domain(log_size + 1), TinygradBackend::column(values))
        })
        .collect();
    let batches = vec![ColumnSampleBatch {
        point: point(6001),
        cols_vals_randpows: (0..columns.len())
            .map(|column_index| NumeratorData {
                column_index,
                sample_value: element(&mut rng),
                random_coeff: element(&mut rng),
            })
            .collect(),
    }];
    let numerators = || {
        let mut made = Vec::new();
        let columns: Vec<_> = columns.iter().collect();
        TinygradBackend::accumulate_numerators(&columns, &batches, &mut made, LOG_BLOWUP);
        made.pop().unwrap().partial_numerators_acc
    };
    let smaller: Four = std::array::from_fn(|_| column(&mut rng, rows / 4));
    let larger: Four = std::array::from_fn(|_| column(&mut rng, rows));
    let lifted =
        || TinygradBackend::lift_and_accumulate(vec![secure(&smaller), secure(&larger)]).unwrap();
    type Made<'a> = &'a dyn Fn() -> SecureColumnByCoords<TinygradBackend>;
    let each: [(&str, Made<'_>); 3] = [
        ("a line folded", &folded),
        ("a point's numerators", &numerators),
        ("a sum lifted", &lifted),
    ];
    let nowhere_on_device = |column: &SecureColumnByCoords<TinygradBackend>| {
        let mut columns = column.columns.iter();
        columns.all(|one| !one.is_on_device())
    };
    for (name, make) in each {
        // Room for one of them, and no more.
        let room = Memory::of(&kernels, one);
        let first = make();
        assert!(there_alone(&first), "{name}");
        let second = make();
        let after = counted(&kernels);
        // Room was made for the second before it was kept: the first went
        // for it, and the two were never on the device together.
        assert!(there_alone(&second) && nowhere_on_device(&first), "{name}");
        assert!(after.most <= one, "{name}: {} bytes", after.most);
        drop((first, second, room));
        // With no room, nothing stays past the call that made it.
        let _none = Memory::of(&kernels, 0);
        let made = make();
        assert!(nowhere_on_device(&made), "{name}");
        assert_eq!(counted(&kernels).bytes, 0, "{name}");
    }

    // A point's weights are four words a row, and are made from the
    // domain's points, which are two more and are kept with them: room for
    // one point's weights and the points, and no more.
    let coset = CanonicCoset::new(log_size);
    if kernels.device_weights(rows) {
        let room = Memory::of(&kernels, 4 * (4 + 2) * rows);
        let first = TinygradBackend::barycentric_weights(coset, point(6002));
        let second = TinygradBackend::barycentric_weights(coset, point(6003));
        let after = counted(&kernels);
        assert!(first.was_made_on_device() && second.was_made_on_device());
        assert!(after.most <= 4 * (4 + 2) * rows, "{} bytes", after.most);
        assert_eq!(after.bytes, 4 * (4 + 2) * rows);
        // The first point's were the ones to go, and a column is summed
        // with them as with any in host memory: the same sum.
        let values = column(&mut rng, rows);
        let theirs = SimdBackend::barycentric_weights(coset, point(6002));
        let want = SimdBackend::barycentric_eval_at_point(
            &CircleEvaluation::new(domain(log_size), held(&values)),
            &theirs,
        );
        let ours = CircleEvaluation::new(domain(log_size), TinygradBackend::column(held(&values)));
        let before = (counted(&kernels).fetched, kernels.device_traffic().1);
        assert_eq!(
            TinygradBackend::barycentric_eval_at_point(&ours, &first),
            want
        );
        assert_eq!(counted(&kernels).fetched, before.0);
        // And as the SIMD backend sums it, in host memory: weights the
        // device let go are not sent back to it for every column.
        assert_eq!(kernels.device_traffic().1, before.1);
        drop((first, second, room));
        let _none = Memory::of(&kernels, 0);
        let made = TinygradBackend::barycentric_weights(coset, point(6004));
        assert!(made.was_made_on_device());
        assert_eq!(counted(&kernels).bytes, 0);
    }
}

#[test]
fn a_tables_lookup_columns_are_made_on_the_device_and_the_last_alone_is_fetched() {
    let test = "a_tables_lookup_columns_are_made_on_the_device_and_the_last_alone_is_fetched";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let mut rng = Lcg(945);
    let log_size = 12;
    let rows = 1usize << log_size;
    assert!(kernels.device_fractions(rows));
    // Seven entries, of each kind of multiplicity, some of whose values are
    // the same at every row: three columns of two and one of one.
    let entries: Vec<Entry> = (0..7)
        .map(|kind| Entry {
            num: match kind % 3 {
                0 => Num::One,
                1 => Num::Col(held(&column(&mut rng, rows))),
                _ => Num::NegCol(held(&column(&mut rng, rows))),
            },
            values: (0..1 + kind % 6)
                .map(|slot| match (slot + kind) % 4 {
                    0 => Val::Const(BaseField::from_u32_unchecked(rng.element())),
                    _ => Val::Col(held(&column(&mut rng, rows))),
                })
                .collect(),
        })
        .collect();
    let relation = Bus::draw(&mut Blake2sChannel::default());
    let (want, want_sum) = SimdBackend::lookup_columns(log_size, &entries, &relation, 1);
    // With room for every column, and with none.
    for room in [1usize << 30, 0] {
        let _room = Memory::of(&kernels, room);
        let before = (
            counted(&kernels),
            kernels.device_traffic().2,
            kernels.device_tables().1,
        );
        let (made, sum) = TinygradBackend::lookup_columns(log_size, &entries, &relation, 4);
        let after = (
            counted(&kernels),
            kernels.device_traffic().2,
            kernels.device_tables().1,
        );
        assert_eq!(sum, want_sum);
        assert_eq!(made.len(), want.len());
        assert_eq!(after.2 - before.2, 1, "the table's columns, on the device");
        // The last column's four coordinates are summed down the rows by
        // the CPU's kernels: they were fetched for it, and are the host's
        // from then on. Every other column is on the device alone.
        let (others, last) = made.split_at(made.len() - 4);
        assert!(last
            .iter()
            .all(|one| one.values.is_in_host_memory() && !one.values.is_on_device()));
        if room > 0 {
            assert!(others
                .iter()
                .all(|one| one.values.is_on_device() && !one.values.is_in_host_memory()));
            assert_eq!(after.0.fetched - before.0.fetched, 4);
            assert_eq!(after.1 - before.1, 4 * 4 * rows as u64);
        } else {
            // With no room nothing stays past the call that made it.
            assert!(others.iter().all(|one| !one.values.is_on_device()));
            assert_eq!(after.0.bytes, 0);
        }
        for (index, (ours, theirs)) in made.iter().zip(&want).enumerate() {
            assert!(
                words(&ours.values) == words(&theirs.values),
                "column {index}, with room for {room}"
            );
        }
    }
    // Room is made for a table's columns before they are kept. With room
    // for one table's and no more, a second table's are made while the
    // first's are held: the first's go for them, and the two are never on
    // the device together.
    let of_a_table = 4 * 4 * rows * entries.len().div_ceil(2);
    let _room = Memory::of(&kernels, of_a_table);
    let (first, _) = TinygradBackend::lookup_columns(log_size, &entries, &relation, 4);
    let (second, _) = TinygradBackend::lookup_columns(log_size, &entries, &relation, 4);
    let after = counted(&kernels);
    assert!(after.most <= of_a_table, "{} bytes", after.most);
    let on_device = |columns: &[Evaluation<TinygradBackend>]| {
        let each = columns.iter();
        each.filter(|one| one.values.is_on_device()).count()
    };
    assert_eq!(
        (on_device(&first), on_device(&second)),
        (0, second.len() - 4)
    );
}

/// Where the device's memory is the host's, the columns an operation
/// leaves on the device are written in host memory: the host reads them
/// where they lie, with nothing fetched, and they are the device's to read
/// there until the host writes or takes them. Nothing is held twice.
#[test]
fn what_the_device_makes_is_written_in_host_memory_where_that_is_the_devices() {
    let test = "what_the_device_makes_is_written_in_host_memory_where_that_is_the_devices";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let mut rng = Lcg(955);
    // The fewest rows of a column that is written in host memory.
    let log_size = 16;
    let rows = 1usize << log_size;
    if !kernels.device_fractions(rows) {
        eprintln!("{test}: the device makes no lookup columns of 2^{log_size} rows: not run");
        return;
    }
    let in_host = made_in_host(rows);
    assert_eq!(in_host, lends());
    // Five entries: two columns of two and one of one, twelve coordinates.
    let entries: Vec<Entry> = (0..5)
        .map(|kind| Entry {
            num: match kind % 3 {
                0 => Num::One,
                1 => Num::Col(held(&column(&mut rng, rows))),
                _ => Num::NegCol(held(&column(&mut rng, rows))),
            },
            values: (0..1 + kind % 3)
                .map(|slot| match (slot + kind) % 4 {
                    0 => Val::Const(BaseField::from_u32_unchecked(rng.element())),
                    _ => Val::Col(held(&column(&mut rng, rows))),
                })
                .collect(),
        })
        .collect();
    let relation = Bus::draw(&mut Blake2sChannel::default());
    let (want, want_sum) = SimdBackend::lookup_columns(log_size, &entries, &relation, 1);
    let of_one = 4 * rows as u64;
    // What the device has been lent and not given back, when nothing of
    // the test's is alive.
    let idle = kernels.device_lent().2;
    let hashed = |column: &Col<TinygradBackend, BaseField>| leaves::<TinygradBackend>(column);

    // With room for every column and with none: a column in host memory
    // takes none, and is not moved out.
    for room in [1usize << 30, 0] {
        let _room = Memory::of(&kernels, room);
        let before = (counted(&kernels), kernels.device_traffic());
        let (lent, written) = (kernels.device_lent(), kernels.device_written());
        let by_purpose = kernels.device_traffic_by_purpose();
        let (mut made, sum) = TinygradBackend::lookup_columns(log_size, &entries, &relation, 4);
        let after = (counted(&kernels), kernels.device_traffic());
        let but_hashes = fetched_but_hashes(&kernels);
        assert_eq!(sum, want_sum);
        assert_eq!(made.len(), 12);
        let (others, last) = made.split_at(made.len() - 4);
        // The last column was summed down its rows by the CPU's kernels,
        // which write it: it is the host's alone, whoever made it.
        assert!(last.iter().all(|one| {
            let one = &one.values;
            one.is_in_host_memory() && !one.is_on_device() && !one.is_made_in_host()
        }));
        let wrote = kernels.device_written();
        if in_host {
            // Each of the twelve was written in host memory, once.
            assert_eq!(
                (wrote.0 - written.0, wrote.1 - written.1),
                (12, 12 * of_one)
            );
            // The eight the host has not written are in both places, which
            // are one.
            assert!(others.iter().all(|one| {
                let one = &one.values;
                one.is_made_in_host() && one.is_on_device() && one.is_in_host_memory()
            }));
            // Nothing was fetched: no column, and no byte for anything.
            assert_eq!(after.0.fetched, before.0.fetched);
            assert_eq!(after.1 .2, before.1 .2, "bytes fetched");
            assert!(copied_since(&kernels, &by_purpose)
                .iter()
                .all(|row| row.2 == 0));
            // They take none of the device's memory, are on no list, and
            // none was moved out, with room or without. The last column's
            // four were given back when the host took them to write.
            assert_eq!(
                (after.0.columns, after.0.bytes, after.0.moved_out),
                (before.0.columns, before.0.bytes, before.0.moved_out),
                "with room for {room}"
            );
            assert_eq!(after.0.kept - before.0.kept, 12);
            assert_eq!(kernels.device_lent().2, lent.2 + 8, "with room for {room}");
        } else {
            // On a card nothing is: the columns are the card's, or were
            // moved out of it.
            assert_eq!(wrote, (0, 0));
            assert!(others.iter().all(|one| !one.values.is_made_in_host()));
            assert_eq!(others.iter().all(|one| one.values.is_on_device()), room > 0);
        }
        // The values are the SIMD backend's: read by the host with the
        // kernels that wrote them launched a moment ago.
        for (index, (ours, theirs)) in made.iter().zip(&want).enumerate() {
            assert!(
                words(&ours.values) == words(&theirs.values),
                "column {index}, with room for {room}"
            );
        }
        if !in_host {
            continue;
        }
        // Read by the host, a column is where it was: nothing was fetched
        // for the reading, and the device reads it there still.
        let read = (counted(&kernels), kernels.device_traffic());
        assert_eq!((read.0.fetched, read.1 .2), (after.0.fetched, after.1 .2));
        assert!(made[..8]
            .iter()
            .all(|one| one.values.is_made_in_host() && one.values.is_on_device()));
        let lent_now = kernels.device_lent();
        assert_eq!(lent_now.2, lent.2 + 8);
        let sent = kernels.device_traffic().1;
        assert!(hashed(&made[0].values).to_cpu() == leaves::<SimdBackend>(&want[0].values));
        let sent = kernels.device_traffic().1 - sent;
        assert!(
            sent < of_one / 8,
            "{sent} bytes sent of a column in host memory"
        );
        assert_eq!(kernels.device_lent(), lent_now, "lent again, to be read");

        // One value is read in host memory: no kernel is launched for it,
        // and nothing is fetched.
        let asked = (counted(&kernels), kernels.device_traffic());
        for at in [0, 5, rows - 1] {
            assert_eq!(made[1].values.at(at), want[1].values.at(at));
        }
        let answered = (counted(&kernels), kernels.device_traffic());
        assert_eq!(answered.1, asked.1, "launched, sent or fetched for a value");
        assert_eq!(answered.0.read, asked.0.read);

        // The host writes one: the memory is taken from the device, which
        // has given it back, and nothing is copied. The device then reads
        // what was written, the column lent as any column of the host's.
        let mut theirs = want[2].values.clone();
        let was = made[2].values.host().as_slice().as_ptr();
        let written = BaseField::from_u32_unchecked(123_456_789);
        made[2].values.set(77, written);
        theirs.set(77, written);
        let ours = &made[2].values;
        assert!(!ours.is_made_in_host() && !ours.is_on_device() && ours.is_in_host_memory());
        assert_eq!(
            ours.host().as_slice().as_ptr(),
            was,
            "copied, to be written"
        );
        assert_eq!(kernels.device_lent().2, lent.2 + 7);
        assert!(words(ours) == words(&theirs));
        assert!(hashed(ours).to_cpu() == leaves::<SimdBackend>(&theirs));
        assert!(ours.is_lent());
        assert_eq!(kernels.device_lent().2, lent.2 + 8);
        assert_eq!(
            fetched_but_hashes(&kernels),
            but_hashes,
            "fetched, and no hash"
        );

        // Taken for good: the same memory, and no longer the device's.
        let one = made.remove(3).values;
        let was = one.host().as_slice().as_ptr();
        let taken: BaseColumn = one.into();
        assert_eq!(taken.as_slice().as_ptr(), was, "copied, to be taken");
        assert_eq!(kernels.device_lent().2, lent.2 + 7);
        assert!(words(&taken) == words(&want[3].values));
        drop(taken);

        // The rest dropped, the device is given back all of it by whoever
        // takes it next, and has what it had.
        drop(made);
        let left = counted(&kernels);
        assert_eq!(
            (left.columns, left.bytes),
            (before.0.columns, before.0.bytes)
        );
        assert_eq!(kernels.device_lent().2, idle, "with room for {room}");
    }

    // Many made and dropped unread, the kernels that write them still to
    // run: each buffer is given back, and then its memory freed.
    if in_host {
        for round in 0..4 {
            let (made, _) = TinygradBackend::lookup_columns(log_size, &entries, &relation, 4);
            assert_eq!(kernels.device_lent().2, idle + 8, "round {round}");
            drop(made);
            counted(&kernels);
            assert_eq!(kernels.device_lent().2, idle, "round {round}");
        }
    }
}

#[test]
fn a_tree_opened_at_the_queries_has_each_columns_rows_read_together() {
    let test = "a_tree_opened_at_the_queries_has_each_columns_rows_read_together";
    let Some((kernels, _alone)) = device(test) else {
        return;
    };
    let _room = Memory::of(&kernels, 1 << 30);
    let mut rng = Lcg(946);
    let (log_size, count) = (12u32, 40usize);
    let trace = trace(&mut rng, &[(log_size, count)]);
    let theirs = commit::<SimdBackend>(&trace, None);
    let ours = commit::<TinygradBackend>(&trace, None);
    // Thirty rows, in rising order, that no other test here asks a column
    // of this length for first.
    let mut queries: Vec<usize> = (0..30)
        .map(|index| (5000 + 97 * index) % (2 << log_size))
        .collect();
    queries.sort_unstable();
    let before = (counted(&kernels), kernels.device_traffic());
    let all = ours.polynomials.iter().map(|poly| &poly.evals.values);
    let (opened, _) = ours.commitment.decommit(&queries, all.collect());
    let after = (counted(&kernels), kernels.device_traffic());
    let all = theirs.polynomials.iter().map(|poly| &poly.evals.values);
    let (want, _) = theirs.commitment.decommit(&queries, all.collect());
    assert!(opened == want);
    // Every value asked for was read from the device, and no column was
    // fetched: each is where it was.
    assert_eq!(after.0.read - before.0.read, (count * queries.len()) as u64);
    assert_eq!(after.0.fetched, before.0.fetched);
    assert!(ours
        .polynomials
        .iter()
        .all(|poly| poly.evals.values.is_on_device() && !poly.evals.values.is_in_host_memory()));
    if kernels.device_reads_rows() {
        // The first column a value at a time, which is how its rows were
        // learnt. Each of the others together: a launch for each sixteen
        // rows, and one copy back of as many words.
        let launches = queries.len().div_ceil(16) as u64;
        assert_eq!(after.1 .0 - before.1 .0, (count as u64 - 1) * launches);
        assert_eq!(
            after.1 .2 - before.1 .2,
            4 * (queries.len() as u64 + (count as u64 - 1) * 16 * launches)
        );
    }
    // Asked again for other rows, the columns give those: what was read
    // together before is not what is given, and is not read again. The
    // first column is once more read a value at a time, and the others
    // together.
    let again: Vec<usize> = queries.iter().map(|row| row ^ 1).rev().collect();
    let mut again = again;
    again.sort_unstable();
    let before_again = kernels.device_traffic();
    let all = ours.polynomials.iter().map(|poly| &poly.evals.values);
    let (opened, _) = ours.commitment.decommit(&again, all.collect());
    let after_again = kernels.device_traffic();
    let all = theirs.polynomials.iter().map(|poly| &poly.evals.values);
    let (want, _) = theirs.commitment.decommit(&again, all.collect());
    assert!(opened == want);
    assert_eq!(counted(&kernels).fetched, before.0.fetched);
    if kernels.device_reads_rows() {
        let launches = again.len().div_ceil(16) as u64;
        assert_eq!(
            after_again.0 - before_again.0,
            (count as u64 - 1) * launches
        );
    }
}

/// Prints the room this process's columns were given on the device when it
/// was opened. It is run by the test after it, in a process of its own:
/// the tests here change the room, and a device is opened once.
#[test]
#[ignore = "run by a_process_that_shares_a_device_takes_its_part_of_the_room"]
fn the_room_a_process_is_opened_with() {
    let Some((kernels, _alone)) = device("the_room_a_process_is_opened_with") else {
        return;
    };
    println!("\nROOM {}", counted(&kernels).budget);
}

#[test]
fn a_process_that_shares_a_device_takes_its_part_of_the_room() {
    use tinystark_prover::handout::SHARERS_VARIABLE;
    use tinystark_prover::kernels::DEVICE_MEMORY_VARIABLE;

    let test = "a_process_that_shares_a_device_takes_its_part_of_the_room";
    let Some((_kernels, _alone)) = device(test) else {
        return;
    };
    // This test's own program, run for the one test that prints the room,
    // told that so many processes share the device, or told nothing.
    let room = |sharers: Option<&str>| -> Result<usize, String> {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", "the_room_a_process_is_opened_with"]);
        command.args(["--ignored", "--nocapture", "--test-threads", "1"]);
        command.env_remove(SHARERS_VARIABLE);
        if let Some(sharers) = sharers {
            command.env(SHARERS_VARIABLE, sharers);
        }
        let output = command.output().unwrap();
        let printed = String::from_utf8_lossy(&output.stdout).into_owned();
        let said = printed.lines().find_map(|line| line.strip_prefix("ROOM "));
        match (output.status.success(), said) {
            (true, Some(room)) => Ok(room.trim().parse().unwrap()),
            _ => Err(printed + &String::from_utf8_lossy(&output.stderr)),
        }
    };
    let (alone, one) = (room(None).unwrap(), room(Some("1")).unwrap());
    let (two, three) = (room(Some("2")).unwrap(), room(Some("3")).unwrap());
    // What is not a number of processes is refused, and no device opened.
    for sharers in ["0", "two", "-1"] {
        let why = room(Some(sharers)).unwrap_err();
        assert!(why.contains(SHARERS_VARIABLE), "{sharers}: {why}");
    }
    // Where the room is said outright it is what was said, shared or not.
    if let Ok(said) = std::env::var(DEVICE_MEMORY_VARIABLE) {
        let said: usize = said.trim().parse().unwrap();
        assert_eq!([alone, one, two, three], [said; 4]);
        return;
    }
    // What a device has free moves a little between one process and the
    // next: a sixteenth of a gigabyte is allowed for it.
    let near = |a: usize, b: usize| a.abs_diff(b) <= 1 << 26;
    assert!(near(alone, one), "{alone} alone, {one} told it is alone");
    assert!(
        alone > 0,
        "the device has no room: these figures say nothing"
    );
    assert!(two < alone && three < two, "{alone}, {two}, {three}");
    if three == 0 {
        // A part smaller than a process's margin is no room at all.
        return;
    }
    // A process has a part of what the device has to give, less what it
    // keeps back for itself, which is the same for each: nothing, where a
    // device's memory is the host's. So what the device has to give is
    // twice what two lose against one alone, and one and a half times what
    // three lose; and it is no less than one alone takes.
    let (by_two, by_three) = (2 * (alone - two), (alone - three) / 2 * 3);
    assert!(near(by_two, by_three), "{alone}, {two}, {three}");
    assert!(by_two + (1 << 26) >= alone, "{alone}, {two}");
}

/// Not a test of anything: prints what a commitment takes, for columns of
/// one size after another, by the SIMD backend, by the CPU's kernels, and
/// on the device with its columns left there. Each is the tree alone, from
/// the trace to the root: the twiddles are made before, nothing of a column
/// is read back, and giving the tree's memory back is not counted. Run
/// alone, and by name:
///
/// ```text
/// cargo test --release --features tinygrad-backend --test backend_device -- --ignored --nocapture
/// ```
#[test]
#[ignore = "a timing, not a test: run it by name, alone"]
fn a_commitment_timed_on_the_device_against_the_cpus_kernels() {
    let test = "a_commitment_timed_on_the_device_against_the_cpus_kernels";
    let Some((_, _alone)) = device(test) else {
        return;
    };
    // As the draft parameters commit: on four times the trace.
    let log_blowup = 2;
    let total_log = 24;
    let mut rng = Lcg(936);
    fn timed<B: ProverBackend>(trace: &[(u32, Vec<u32>)], log_blowup: u32) -> f64 {
        let twiddles = twiddles::<B>(trace[0].0 + log_blowup);
        let best = (0..3).map(|_| {
            let columns = trace
                .iter()
                .map(|(log_size, values)| {
                    CircleEvaluation::new(domain(*log_size), B::column(held(values)))
                })
                .collect();
            let pool = BaseColumnPool::new();
            let start = std::time::Instant::now();
            let polynomials = B::interpolate_columns(columns, &twiddles);
            let tree: Tree<B> =
                CommitmentTreeProver::new(polynomials, log_blowup, &twiddles, false, None, &pool);
            let took = start.elapsed().as_secs_f64();
            drop(tree);
            took
        });
        best.fold(f64::INFINITY, f64::min)
    }
    println!(
        "2^{total_log} values of trace in columns of one size, committed on 2^{log_blowup} \
         times as many: seconds, the best of three"
    );
    println!("  size  columns    simd   cpu's  device   sent MB  hashes MB  their fetch");
    for log_size in [12u32, 14, 15, 16, 17, 18, 20, 22] {
        let count = 1usize << (total_log - log_size);
        let trace = trace(&mut rng, &[(log_size, count)]);
        let simd = timed::<SimdBackend>(&trace, log_blowup);
        TinygradBackend::use_kernels(cpu_pack()).unwrap();
        let cpus = timed::<TinygradBackend>(&trace, log_blowup);
        TinygradBackend::use_kernels(pack()).unwrap();
        let kernels = TinygradBackend::kernels().unwrap();
        let _room = Memory::of(&kernels, 6 << 30);
        let before = (kernels.device_traffic(), kernels.device_hashes_fetched());
        let there = timed::<TinygradBackend>(&trace, log_blowup);
        let after = (kernels.device_traffic(), kernels.device_hashes_fetched());
        let megabytes = |bytes: u64| bytes as f64 / 3.0 / (1 << 20) as f64;
        println!(
            "  2^{log_size:<3} {count:>7} {simd:>7.3} {cpus:>7.3} {there:>7.3} {:>9.0} {:>10.0} {:>12.3}",
            megabytes(after.0 .1 - before.0 .1),
            megabytes(after.1 .0 - before.1 .0),
            (after.1 .1 - before.1 .1) / 3.0,
        );
    }
}
