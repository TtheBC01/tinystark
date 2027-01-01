//! A device's kernels against the CPU's: the same values, bit for bit.
//!
//! The CPU's kernels are held to the proof library's own results by the
//! other tests of the kernels and of the backend. Those tests hold a
//! device's kernels too, when they are run with a device named: see
//! `docs/TINYGRAD_BACKEND.md`. These are of the sizes those tests do not
//! reach, where a device's kernels are for many more rows than the CPU's,
//! and of what is counted: that the device did the work, and what was sent
//! to it.
//!
//! **They need a device and a pack for it**, and continuous integration
//! has neither. With no device named in the environment each test says so
//! and passes. The device is the one the build has a loader for, `DEVICE`,
//! and nothing here names it but the tests of what its loader refuses,
//! which are the loader's own. For a CUDA card:
//!
//! ```text
//! python -m tinystark kernels <dir> --device CUDA --min-log-rows 4 \
//!     --constraints prover/tests/data/kernels/constraints.json
//! TINYSTARK_DEVICE=CUDA TINYSTARK_DEVICE_PACK=<dir>/cuda cargo test --features tinygrad-backend
//! ```

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::{build_dir, changed_pack, cpu_pack, pack, repository_pack, same, Lcg};

use std::path::{Path, PathBuf};
use stwo::core::fields::m31::P;

use stwo::core::vcs::blake2_hash::Blake2sHasher;
use tinystark_prover::kernels::{
    device_of, CardColumn, Constraint, ConstraintValue, DeviceConstraint, DeviceConstraintValue,
    DeviceEvaluation, DeviceQuotientTerm, Evaluation, Fold, Interpolation, KernelPack, Layout,
    LookupEntry, LookupValue, Multiplicity, Place, Placed, QuotientTerm, DEVICE, DEVICE_DIRECTORY,
    DEVICE_IMAGE_FILE, DEVICE_LANGUAGE, DEVICE_PACK_VARIABLE, DEVICE_VARIABLE, LARGE_BYTES,
    LOOKUP_ELEMENTS, QUOTIENT_CONSTANTS, WEIGHT_CONSTANTS,
};

type Four = [Vec<u32>; 4];

/// The device is the process's, and so is its count of what it was asked:
/// the tests here run at once and share both. Every test holds this for
/// reading while it runs, and one that counts takes it alone.
static DEVICE_IN_USE: std::sync::RwLock<()> = std::sync::RwLock::new(());

thread_local! {
    /// This test's hold on [`DEVICE_IN_USE`], given up when its thread ends.
    static USING: std::cell::RefCell<Option<std::sync::RwLockReadGuard<'static, ()>>> =
        const { std::cell::RefCell::new(None) };
}

/// For a test that counts what the device was asked: the device to this
/// test alone, once the tests that are using it are done, until what is
/// returned is dropped.
fn alone() -> std::sync::RwLockWriteGuard<'static, ()> {
    USING.with(|using| using.borrow_mut().take());
    DEVICE_IN_USE
        .write()
        .unwrap_or_else(|failed| failed.into_inner())
}

/// What the device was sent and what it gave back for each purpose, by the
/// purpose's name, since `before` was read: the purposes of anything.
fn copied_since(
    device: &KernelPack,
    before: &[(&'static str, u64, u64)],
) -> Vec<(&'static str, u64, u64)> {
    let after = device.device_traffic_by_purpose();
    assert_eq!(after.len(), before.len());
    after
        .iter()
        .zip(before)
        .map(|(now, then)| {
            assert_eq!(now.0, then.0);
            (now.0, now.1 - then.1, now.2 - then.2)
        })
        .filter(|row| row.1 + row.2 > 0)
        .collect()
}

/// Holds that something was copied to the device or from it for each of
/// `purposes` since `before` was read, and nothing for any purpose that is
/// neither one of those nor one of `besides`: for a test that has the
/// device alone.
fn copied_for(
    device: &KernelPack,
    before: &[(&'static str, u64, u64)],
    purposes: &[&str],
    besides: &[&str],
) {
    let copied = copied_since(device, before);
    for purpose in purposes {
        assert!(
            copied.iter().any(|row| row.0 == *purpose),
            "nothing for {purpose}: {copied:?}"
        );
    }
    for row in &copied {
        assert!(
            purposes.contains(&row.0) || besides.contains(&row.0),
            "{row:?} of {copied:?}"
        );
    }
}

/// What the environment names for a device, taken apart, where it names
/// one that is not the CPU: what it is, and which of the machine's.
fn named() -> Option<(&'static str, usize)> {
    match std::env::var(DEVICE_VARIABLE) {
        Ok(device) if !device.trim().is_empty() => {
            Some(device_of(&device).unwrap()).filter(|&(kind, _)| kind != "CPU")
        }
        _ => None,
    }
}

/// Which of the machine's devices these tests are run on: the one the
/// environment names, and the first where it names none.
fn number() -> usize {
    named().map_or(0, |(_, number)| number)
}

/// The pack with a device's kernels and the pack without, or nothing where
/// the environment names no device.
fn packs(test: &str) -> Option<(KernelPack, KernelPack)> {
    match named() {
        Some((device, number)) => {
            USING.with(|using| {
                let held = DEVICE_IN_USE
                    .read()
                    .unwrap_or_else(|failed| failed.into_inner());
                *using.borrow_mut() = Some(held);
            });
            let on_device = pack();
            assert_eq!(on_device.device(), Some(device));
            assert_eq!(on_device.device_number(), Some(number));
            Some((on_device, cpu_pack()))
        }
        None => {
            eprintln!("{test}: not run, {DEVICE_VARIABLE} names no device");
            None
        }
    }
}

/// Values in `[0, P]`, with P and zero among them: a column holds zero
/// either way.
fn column(rng: &mut Lcg, len: usize) -> Vec<u32> {
    let mut values = rng.column(len);
    for index in 0..(len / 64).max(2) {
        let at = rng.element() as usize % len;
        values[at] = if index % 2 == 0 { P } else { 0 };
    }
    values
}

fn four(rng: &mut Lcg, len: usize) -> Four {
    std::array::from_fn(|_| column(rng, len))
}

fn unwritten(len: usize) -> Four {
    std::array::from_fn(|_| vec![0xDEAD_BEEF; len])
}

fn refs(columns: &Four) -> [&[u32]; 4] {
    columns.each_ref().map(Vec::as_slice)
}

fn muts(columns: &mut Four) -> [&mut [u32]; 4] {
    columns.each_mut().map(Vec::as_mut_slice)
}

/// Runs `work` and says how much more the device had done after it.
fn worked(pack: &KernelPack, work: impl FnOnce()) -> u64 {
    let before = pack.device_work();
    work();
    pack.device_work() - before
}

/// The sizes a device's kernels are tried at, as powers of two: one launch
/// of the largest kernels, several, and rows that take kernels of two sizes.
const LOG_ROWS: [u32; 5] = [12, 16, 17, 20, 21];

#[test]
fn a_devices_pack_is_beside_the_cpus_and_says_what_it_is() {
    let Some((device, cpu)) = packs("a_devices_pack_is_beside_the_cpus_and_says_what_it_is") else {
        return;
    };
    assert!(!device.device_name().unwrap().is_empty());
    assert_eq!(cpu.device(), None);
    assert_eq!(cpu.device_name(), None);
    assert_eq!(cpu.device_work(), 0);
    assert_eq!(cpu.device_traffic(), (0, 0, 0));
    // A second device's pack is refused: a pack has one device.
    let mut again = pack();
    let refused = again
        .attach_device(std::path::Path::new("/nonexistent"), number())
        .unwrap_err();
    assert!(refused.contains("already"), "{refused}");
}

#[test]
fn a_devices_folds_are_the_cpus() {
    let Some((device, cpu)) = packs("a_devices_folds_are_the_cpus") else {
        return;
    };
    let mut rng = Lcg(81);
    for kind in [Fold::Line, Fold::CircleIntoLine] {
        for log_rows in LOG_ROWS {
            let rows = 1usize << log_rows;
            let values = four(&mut rng, 2 * rows);
            let per = if kind == Fold::Line { rows } else { rows / 2 };
            let twiddles: Vec<u32> = rng.column(per).iter().map(|t| 2 * t).collect();
            let alpha: [u32; 4] = std::array::from_fn(|_| rng.element());
            let (mut ours, mut theirs) = (unwritten(rows), unwritten(rows));
            let did = worked(&device, || {
                device
                    .fold(kind, refs(&values), &twiddles, alpha, muts(&mut ours), 16)
                    .unwrap();
            });
            cpu.fold(kind, refs(&values), &twiddles, alpha, muts(&mut theirs), 16)
                .unwrap();
            assert!(ours == theirs, "{kind:?} into 2^{log_rows} rows");
            assert_eq!(did, rows as u64, "{kind:?} into 2^{log_rows} rows");
        }
    }
}

#[test]
fn a_devices_numerators_and_quotients_are_the_cpus() {
    let Some((device, cpu)) = packs("a_devices_numerators_and_quotients_are_the_cpus") else {
        return;
    };
    let mut rng = Lcg(82);
    for log_rows in LOG_ROWS {
        let rows = 1usize << log_rows;
        // Sixteens, fours and ones: 16 + 16 + 4 + 1.
        let columns: Vec<Vec<u32>> = (0..37).map(|_| column(&mut rng, rows)).collect();
        let columns: Vec<&[u32]> = columns.iter().map(Vec::as_slice).collect();
        let coefficients: Vec<[u32; 4]> = (0..columns.len())
            .map(|_| std::array::from_fn(|_| rng.element()))
            .collect();
        let start: [u32; 4] = std::array::from_fn(|_| rng.element());
        let (mut ours, mut theirs) = (unwritten(rows), unwritten(rows));
        let did = worked(&device, || {
            device
                .accumulate_numerators(&columns, &coefficients, start, muts(&mut ours), 16)
                .unwrap();
        });
        cpu.accumulate_numerators(&columns, &coefficients, start, muts(&mut theirs), 16)
            .unwrap();
        assert!(ours == theirs, "numerators over 2^{log_rows} rows");
        assert_eq!(did, (rows * columns.len()) as u64);

        // Three sample points: one of the quotient's own size, and two
        // lifted from smaller ones.
        let held: Vec<Four> = [0u32, 1, 3]
            .into_iter()
            .map(|log_ratio| four(&mut rng, rows >> log_ratio))
            .collect();
        let terms: Vec<QuotientTerm<'_>> = held
            .iter()
            .map(|numerators| QuotientTerm {
                numerators: refs(numerators),
                constants: std::array::from_fn::<_, QUOTIENT_CONSTANTS, _>(|_| rng.element()),
            })
            .collect();
        let (x, y) = (column(&mut rng, rows), column(&mut rng, rows));
        let (mut ours, mut theirs) = (unwritten(rows), unwritten(rows));
        let did = worked(&device, || {
            device
                .combine_quotients(&terms, &x, &y, muts(&mut ours), 16)
                .unwrap();
        });
        cpu.combine_quotients(&terms, &x, &y, muts(&mut theirs), 16)
            .unwrap();
        assert!(ours == theirs, "quotients of 2^{log_rows} rows");
        assert_eq!(did, (rows * terms.len()) as u64);
    }
}

#[test]
fn a_devices_fractions_are_the_cpus() {
    let Some((device, cpu)) = packs("a_devices_fractions_are_the_cpus") else {
        return;
    };
    let mut rng = Lcg(83);
    for log_rows in [12u32, 16, 17, 20] {
        let rows = 1usize << log_rows;
        let held: Vec<Vec<u32>> = (0..6).map(|_| column(&mut rng, rows)).collect();
        let elements: [u32; LOOKUP_ELEMENTS] = std::array::from_fn(|_| rng.element());
        let before = four(&mut rng, rows);
        let entries = [
            LookupEntry {
                multiplicity: Multiplicity::Negated(&held[0]),
                values: vec![
                    LookupValue::Constant(rng.element()),
                    LookupValue::Column(&held[1]),
                    LookupValue::Column(&held[2]),
                ],
            },
            LookupEntry {
                multiplicity: Multiplicity::One,
                values: (3..6).map(|k| LookupValue::Column(&held[k])).collect(),
            },
        ];
        for (count, previous) in [(2, Some(refs(&before))), (1, None)] {
            let (mut ours, mut theirs) = (unwritten(rows), unwritten(rows));
            let did = worked(&device, || {
                device
                    .lookup_fractions(&entries[..count], &elements, previous, muts(&mut ours), 16)
                    .unwrap();
            });
            cpu.lookup_fractions(
                &entries[..count],
                &elements,
                previous,
                muts(&mut theirs),
                16,
            )
            .unwrap();
            assert!(
                ours == theirs,
                "{count} entries' fractions over 2^{log_rows}"
            );
            assert_eq!(did, (rows * count) as u64);
        }
    }
}

#[test]
fn a_devices_hashes_are_the_cpus() {
    let Some((device, cpu)) = packs("a_devices_hashes_are_the_cpus") else {
        return;
    };
    let mut rng = Lcg(84);
    // Columns of several sizes in one tree, more than one compression's
    // worth of the largest, and a tree larger than its largest column.
    for (sizes, lifting) in [
        (vec![(5u32, 3usize), (12, 20), (16, 40)], 16u32),
        (vec![(16, 5), (17, 33)], 17),
        (vec![(4, 1), (18, 17)], 20),
        (vec![(20, 18)], 20),
        // The largest launch of a layer's hashing, of 2^20 pairs.
        (vec![(21, 2)], 21),
    ] {
        let held: Vec<Vec<u32>> = sizes
            .iter()
            .flat_map(|&(log_size, count)| vec![log_size; count])
            .map(|log_size| column(&mut rng, 1 << log_size))
            .collect();
        let columns: Vec<&[u32]> = held.iter().map(Vec::as_slice).collect();
        let mut ours = Vec::new();
        let did = worked(&device, || {
            ours = device.blake2s_leaves(&columns, lifting, 16).unwrap();
        });
        let theirs = cpu.blake2s_leaves(&columns, lifting, 16).unwrap();
        assert!(ours == theirs, "leaves of {sizes:?}");
        assert!(did > 0, "leaves of {sizes:?}");
        // And the layers above them, down to one a device has no kernel
        // for.
        let mut layer = ours;
        while layer.len() > 4 {
            let next = device.blake2s_next_layer(&layer, 16).unwrap();
            assert!(next == cpu.blake2s_next_layer(&layer, 16).unwrap());
            layer = next;
        }
    }
}

/// A column that a device evaluated and left there, with the same values
/// in the prover's memory: read on the device for as long as it is there.
struct OnDevice {
    there: CardColumn,
    here: Vec<u32>,
}

impl Placed for OnDevice {
    fn rows(&self) -> usize {
        self.here.len()
    }

    fn place(&self, _layout: Layout) -> Place<'_> {
        match self.there.pin().unwrap() {
            Some(pinned) => Place::Card(pinned),
            None => Place::Host(&self.here),
        }
    }
}

/// Columns of `2^log_size` values that `device` left on itself: the
/// evaluations of polynomials of as many random coefficients.
fn on_device(device: &KernelPack, rng: &mut Lcg, log_size: u32, count: usize) -> Vec<OnDevice> {
    let twiddles = line(rng, log_size);
    let held: Vec<Vec<u32>> = (0..count).map(|_| column(rng, 1 << log_size)).collect();
    let held: Vec<&[u32]> = held.iter().map(Vec::as_slice).collect();
    let asked: Vec<DeviceEvaluation<'_>> = held
        .iter()
        .map(|coefficients| DeviceEvaluation {
            coefficients,
            domain_log_size: log_size,
            line: twiddles.iter().map(Vec::as_slice).collect(),
        })
        .collect();
    let made = device.evaluate_on_device(&asked, 4).unwrap();
    made.into_iter()
        .map(|there| {
            in_its_place(&there);
            let here = there.to_host(4).unwrap();
            let here = here.as_slice().iter().map(|value| value.0).collect();
            OnDevice { there, here }
        })
        .collect()
}

/// The device's pack without the kernels of `operations`, beside the
/// CPU's: as a pack written before a device had them.
fn device_without(name: &str, operations: &[&str]) -> KernelPack {
    let dir = changed_device(
        name,
        |text| {
            let kept: Vec<&str> = text
                .lines()
                .filter(|line| {
                    let of = |operation: &&str| {
                        line.contains(&format!("\"operation\": \"{operation}\""))
                    };
                    !operations.iter().any(of)
                })
                .collect();
            assert!(kept.len() < text.lines().count());
            kept.join("\n") + "\n"
        },
        |images| images,
        false,
    );
    let mut pack = cpu_pack();
    pack.attach_device(&dir, number()).unwrap();
    pack
}

#[test]
fn columns_on_a_device_are_hashed_there_as_the_cpu_hashes_them() {
    let test = "columns_on_a_device_are_hashed_there_as_the_cpu_hashes_them";
    let Some((device, cpu)) = packs(test) else {
        return;
    };
    let _alone = alone();
    // A device's pack as it is, and as one that lacks the lifts, the
    // hashing of a layer from the one below, both, or the compression: a
    // column on the device is then lifted here, a layer is sent, or the
    // column is fetched a block at a time, and the hashes are the same.
    let lacking: [&[&str]; 4] = [
        &["lift"],
        &["blake2s_compress_pairs"],
        &["lift", "blake2s_compress_pairs"],
        &["blake2s_compress"],
    ];
    let mut devices = vec![("whole".to_owned(), device)];
    for operations in lacking {
        let name = format!("without-{}", operations.join("-"));
        devices.push((name.clone(), device_without(&name, operations)));
    }
    let mut rng = Lcg(87);
    // The sizes of a tree's columns that are on the device, how many of
    // each, and the tree's leaves, as powers of two; with columns of 2 and
    // of 2^4 values in the prover's memory before them. Between them: a
    // compression's sixteen of several sizes; rows that take more than one
    // launch, and launches of more than one size; a column lifted by more
    // than a launch's rows; and a tree taller than its columns.
    let shapes: [(&[(u32, usize)], u32); 6] = [
        // More rows than the largest launch has, from the columns to the
        // leaves and the layer above them.
        (&[(20, 16), (21, 2)], 22),
        (&[(5, 3), (9, 7), (12, 20)], 12),
        (&[(8, 30), (13, 5), (17, 3)], 17),
        (&[(12, 1), (16, 2), (18, 3)], 18),
        (&[(5, 2), (10, 2)], 21),
        (&[(16, 17)], 20),
    ];
    for (name, device) in &devices {
        for (sizes, lifting) in shapes {
            let there: Vec<OnDevice> = sizes
                .iter()
                .flat_map(|&(log_size, count)| on_device(device, &mut rng, log_size, count))
                .collect();
            let here = [column(&mut rng, 2), column(&mut rng, 16)];
            let here: Vec<&[u32]> = here.iter().map(Vec::as_slice).collect();
            let mut placed: Vec<&dyn Placed> = here.iter().map(|column| column as _).collect();
            placed.extend(there.iter().map(|column| column as &dyn Placed));
            let mut values = here.clone();
            values.extend(there.iter().map(|column| column.here.as_slice()));

            let before = device.device_traffic();
            let by_purpose = device.device_traffic_by_purpose();
            let (ours, mut on) = device.blake2s_leaves_of(&placed, lifting, 16).unwrap();
            let after = device.device_traffic();
            let sent = after.1 - before.1;
            // Every copy of it is counted as hashing's, and they are all of
            // the copies there were.
            let copied = copied_since(device, &by_purpose);
            assert!(
                copied.iter().all(|row| row.0 == "hashing a tree"),
                "{name}: {copied:?}"
            );
            let (sent_for, fetched_for) = copied.first().map_or((0, 0), |row| (row.1, row.2));
            assert_eq!(
                (sent_for, fetched_for),
                (sent, after.2 - before.2),
                "{name}"
            );
            let theirs = cpu.blake2s_leaves(&values, lifting, 16).unwrap();
            assert!(ours == theirs, "{name}: leaves of {sizes:?}");
            if name == "whole" {
                // Nothing of the columns that are on the device was sent:
                // the two in the prover's memory, and a launch's
                // parameters. Other tests use the card too, so this is of
                // the run of the test alone that says it.
                let on_device: usize = there.iter().map(|column| 4 * column.here.len()).sum();
                eprintln!("{name}: sent {sent} bytes to hash {on_device} that were there");
            }
            // The layers above: each from the one below where a device left
            // it, down to one it has no kernel for.
            let mut layer = ours;
            while layer.len() > 2 {
                let (next, kept) = device
                    .blake2s_next_layer_of(&layer, on.as_ref(), 16)
                    .unwrap();
                assert!(
                    next == cpu.blake2s_next_layer(&layer, 16).unwrap(),
                    "{name}: the layer of {} hashes of {sizes:?}",
                    next.len()
                );
                (layer, on) = (next, kept);
            }
        }
    }
}

/// The twiddles of a domain of `2^log_size` points, in their form: a slice
/// for each layer from 1 up, halving, each value doubled.
/// A column of `len` values that `device` was sent and keeps, with the
/// same values in the prover's memory.
fn kept(device: &KernelPack, rng: &mut Lcg, len: usize) -> OnDevice {
    let here = column(rng, len);
    let there = device.keep_on_device(&here).unwrap();
    OnDevice { there, here }
}

/// The four coordinates a driver left on the device, fetched.
fn fetched(made: [CardColumn; 4]) -> Four {
    made.map(|there| {
        in_its_place(&there);
        let here = there.to_host(4).unwrap();
        here.as_slice().iter().map(|value| value.0).collect()
    })
}

/// Holds a column a device made to where it should be: written in the
/// host's memory, where the device's memory is the host's and the column is
/// large enough to be lent, and in the device's own anywhere else.
fn in_its_place(there: &CardColumn) {
    let in_host = DEVICE == "METAL" && 4 * there.words() >= LARGE_BYTES;
    assert_eq!(
        there.is_in_host_memory(),
        in_host,
        "a column of {} values",
        there.words()
    );
}

/// Holds a driver to making room for the four columns it keeps before it
/// keeps them: `make` is its call, for columns of `rows` values. With room
/// on the device for one call's columns more than it holds, and no more,
/// two calls' are never there together: what was there goes for the
/// second's. Columns written in the host's memory take none of the
/// device's, and with them it holds what it held.
fn room_is_made_before(
    device: &KernelPack,
    rows: usize,
    what: &str,
    make: &dyn Fn() -> [CardColumn; 4],
) {
    let was = device.device_columns().unwrap();
    let one = 4 * 4 * rows;
    device.set_device_memory(was.bytes + one).unwrap();
    let both = (make(), make());
    let after = device.device_columns().unwrap();
    device.set_device_memory(was.budget).unwrap();
    let in_host = DEVICE == "METAL" && 4 * rows >= LARGE_BYTES;
    let most = was.bytes + if in_host { 0 } else { one };
    assert!(
        after.most <= most,
        "{what} of {rows} rows: {} bytes on the device, with room for {most}",
        after.most
    );
    drop(both);
}

/// Where row `index` of a column `2^log_ratio` times larger is in the
/// column itself: the proof library's lifting.
fn lifted(index: usize, log_ratio: u32) -> usize {
    ((index >> (log_ratio + 1)) << 1) | (index & 1)
}

/// A column of the extension field with some coordinates on the device and
/// some in the prover's memory, as what is read where it is and what is
/// sent: the coordinates, and each as a driver takes it.
struct Mixed {
    there: Vec<OnDevice>,
    here: Vec<Vec<u32>>,
}

impl Mixed {
    /// Coordinates 0 and 2 on the device, 1 and 3 in the prover's memory.
    fn new(device: &KernelPack, rng: &mut Lcg, len: usize) -> Self {
        Self {
            there: (0..2).map(|_| kept(device, rng, len)).collect(),
            here: (0..2).map(|_| column(rng, len)).collect(),
        }
    }

    fn slices(&self) -> [&[u32]; 4] {
        [
            &self.there[0].here,
            &self.here[0],
            &self.there[1].here,
            &self.here[1],
        ]
    }
}

/// The four coordinates of `mixed`, each where it is, for a driver.
macro_rules! placed {
    ($mixed:expr, $slices:ident) => {{
        $slices = [$mixed.here[0].as_slice(), $mixed.here[1].as_slice()];
        let placed: [&dyn Placed; 4] =
            [&$mixed.there[0], &$slices[0], &$mixed.there[1], &$slices[1]];
        placed
    }};
}

#[test]
fn what_follows_a_commitment_is_the_cpus_from_columns_where_they_are() {
    let test = "what_follows_a_commitment_is_the_cpus_from_columns_where_they_are";
    let Some((device, cpu)) = packs(test) else {
        return;
    };
    let _alone = alone();
    let began = device.device_traffic_by_purpose();
    // The same pack without the device's lifts, as one written before a
    // device had them: a column is then lifted in the prover's memory.
    let without = device_without("opening-without-lifts", &["lift"]);
    let mut rng = Lcg(91);
    // One launch's rows, and several launches', of two sizes of kernel.
    for log_rows in [12u32, 13, 16, 17] {
        let rows = 1usize << log_rows;
        assert!(device.device_numerators(rows) && device.device_quotients(rows));

        // The folds.
        for kind in [Fold::Line, Fold::CircleIntoLine] {
            assert!(device.device_folds(kind, rows));
            let values = Mixed::new(&device, &mut rng, 2 * rows);
            let per = if kind == Fold::Line { rows } else { rows / 2 };
            let twiddles: Vec<u32> = rng.column(per).iter().map(|t| 2 * t).collect();
            let alpha: [u32; 4] = std::array::from_fn(|_| rng.element());
            let mut theirs = unwritten(rows);
            cpu.fold(
                kind,
                values.slices(),
                &twiddles,
                alpha,
                muts(&mut theirs),
                16,
            )
            .unwrap();
            let slices;
            let made = device
                .fold_on_device(kind, placed!(values, slices), &twiddles, alpha)
                .unwrap();
            assert!(fetched(made) == theirs, "{kind:?} into 2^{log_rows} rows");
            // Twiddles of another fold's number are refused.
            let slices;
            let refused = device
                .fold_on_device(kind, placed!(values, slices), &twiddles[1..], alpha)
                .unwrap_err();
            assert!(refused.contains("twiddles"), "{refused}");
        }

        // A sample point's numerators: sixteens, fours and ones of columns,
        // some on the device and some sent, some longer than the rows that
        // are summed over, as a column is on its larger domain.
        let there: Vec<OnDevice> = (0..23)
            .map(|index| kept(&device, &mut rng, rows << (index % 3)))
            .collect();
        let here: Vec<Vec<u32>> = (0..14).map(|_| column(&mut rng, rows)).collect();
        let here: Vec<&[u32]> = here.iter().map(Vec::as_slice).collect();
        let mut columns: Vec<&dyn Placed> = Vec::new();
        let mut slices: Vec<&[u32]> = Vec::new();
        for index in 0..there.len().max(here.len()) {
            if let Some(there) = there.get(index) {
                columns.push(there);
                slices.push(&there.here);
            }
            if let Some(here) = here.get(index) {
                columns.push(here);
                slices.push(here);
            }
        }
        assert_eq!(columns.len(), 37);
        let coefficients: Vec<[u32; 4]> = (0..columns.len())
            .map(|_| std::array::from_fn(|_| rng.element()))
            .collect();
        let start: [u32; 4] = std::array::from_fn(|_| rng.element());
        let mut theirs = unwritten(rows);
        cpu.accumulate_numerators(&slices, &coefficients, start, muts(&mut theirs), 16)
            .unwrap();
        let did = worked(&device, || {
            let made = device
                .accumulate_numerators_on_device(&columns, &coefficients, start, rows)
                .unwrap();
            assert!(fetched(made) == theirs, "numerators over 2^{log_rows} rows");
        });
        assert!(did >= (rows * columns.len()) as u64);
        // Of no columns, every row's sum is what it starts from.
        let made = device
            .accumulate_numerators_on_device(&[], &[], start, rows)
            .unwrap();
        let from_nothing = fetched(made);
        for (coordinate, start) in from_nothing.iter().zip(start) {
            assert!(coordinate.iter().all(|value| *value == start));
        }

        // A smaller column lifted and added to a larger: of the same rows,
        // of half, of an eighth, and of two rows. With the device's lifts,
        // and by a pack that has none.
        for log_ratio in [0, 1, 3, log_rows - 1] {
            let smaller = Mixed::new(&device, &mut rng, rows >> log_ratio);
            let larger = Mixed::new(&device, &mut rng, rows);
            let (small, large) = (smaller.slices(), larger.slices());
            let want: Four = std::array::from_fn(|c| {
                (0..rows)
                    .map(|row| {
                        let sum =
                            u64::from(large[c][row]) + u64::from(small[c][lifted(row, log_ratio)]);
                        (sum % u64::from(P)) as u32
                    })
                    .collect()
            });
            for (pack, said) in [(&device, "its lifts"), (&without, "no lifts")] {
                let (of_small, of_large);
                let made = pack
                    .lift_and_accumulate_on_device(
                        placed!(smaller, of_small),
                        placed!(larger, of_large),
                    )
                    .unwrap();
                assert!(
                    fetched(made) == want,
                    "2^{log_rows} rows, lifted by 2^{log_ratio}, with {said}"
                );
            }
        }

        // The quotient: three sample points, one of the quotient's own
        // rows and two lifted from fewer; the domain's points on the
        // device, of which the first rows are read.
        let held: Vec<Mixed> = [0u32, 1, 3]
            .into_iter()
            .map(|log_ratio| Mixed::new(&device, &mut rng, rows >> log_ratio))
            .collect();
        let constants: Vec<[u32; QUOTIENT_CONSTANTS]> = (0..held.len())
            .map(|_| std::array::from_fn(|_| rng.element()))
            .collect();
        let (x, y) = (
            kept(&device, &mut rng, 4 * rows),
            kept(&device, &mut rng, 4 * rows),
        );
        let terms: Vec<QuotientTerm<'_>> = held
            .iter()
            .zip(&constants)
            .map(|(numerators, constants)| QuotientTerm {
                numerators: numerators.slices(),
                constants: *constants,
            })
            .collect();
        let mut theirs = unwritten(rows);
        cpu.combine_quotients(
            &terms,
            &x.here[..rows],
            &y.here[..rows],
            muts(&mut theirs),
            16,
        )
        .unwrap();
        let (first, second, third);
        let terms = [
            DeviceQuotientTerm {
                numerators: placed!(held[0], first),
                constants: constants[0],
            },
            DeviceQuotientTerm {
                numerators: placed!(held[1], second),
                constants: constants[1],
            },
            DeviceQuotientTerm {
                numerators: placed!(held[2], third),
                constants: constants[2],
            },
        ];
        for (pack, said) in [(&device, "its lifts"), (&without, "no lifts")] {
            let made = pack
                .combine_quotients_on_device(&terms, &x, &y, rows)
                .unwrap();
            assert!(
                fetched(made) == theirs,
                "quotients of 2^{log_rows} rows, with {said}"
            );
        }
        // The domain's points in the prover's memory are sent, and it is
        // the same quotient; of no sample point, it is nothing.
        let (xs, ys) = (x.here.as_slice(), y.here.as_slice());
        let made = device
            .combine_quotients_on_device(&terms, &xs, &ys, rows)
            .unwrap();
        assert!(fetched(made) == theirs);
        let made = device
            .combine_quotients_on_device(&[], &x, &y, rows)
            .unwrap();
        assert!(fetched(made).iter().flatten().all(|value| *value == 0));
        // Room is made for a quotient's columns before they are kept.
        room_is_made_before(&device, rows, "a quotient", &|| {
            device
                .combine_quotients_on_device(&terms, &x, &y, rows)
                .unwrap()
        });
    }
    // What it copied was counted for what it did.
    copied_for(
        &device,
        &began,
        &["FRI's quotients", "FRI's folds"],
        &[
            "a host's column sent to stay",
            "a column the host read",
            "a column moved out for room",
            "a point's weights",
            "a column times weights",
        ],
    );
}

#[test]
fn a_devices_weights_and_sums_in_parts_are_refused_unless_they_are_what_they_say() {
    let test = "a_devices_weights_and_sums_in_parts_are_refused_unless_they_are_what_they_say";
    if packs(test).is_none() {
        return;
    }
    let untouched = |images: Vec<u8>| images;
    fn sized(role: &str, size: usize) -> String {
        format!("{{\"role\": \"{role}\", \"dtype\": \"uint32\", \"size\": {size}}}")
    }
    assert_eq!(WEIGHT_CONSTANTS, 12);
    // A point's weights at 2^8 rows: 1024 words from the two coordinates
    // of 256 points and twelve constants.
    let weights = "\"tinystark_barycentric_weights_8\"";
    let takes = "does not take what a point's weights of 2^8 rows take";
    let cases: Vec<(&str, OfLine, &str)> = vec![
        (
            "weights-written-short",
            Box::new(|line| line.replace(&sized("output", 1024), &sized("output", 512))),
            takes,
        ),
        (
            "weights-of-half-a-domain",
            Box::new(|line| line.replace(&sized("x", 256), &sized("x", 128))),
            takes,
        ),
        (
            "weights-of-a-quotients-constants",
            Box::new(|line| line.replace(&sized("constants", 12), &sized("constants", 10))),
            takes,
        ),
        (
            "weights-of-one-coordinate",
            Box::new(|line| line.replace(&sized("y", 256), &sized("x", 256))),
            takes,
        ),
        (
            "weights-of-another",
            Box::new(|line| line.replace(&sized("y", 256), &sized("twiddles", 256))),
            takes,
        ),
        (
            "weights-and-more",
            Box::new(|line| {
                let y = sized("y", 256);
                line.replace(&y, &format!("{y}, {}", sized("carry", 4)))
            }),
            takes,
        ),
        (
            "weights-of-a-layer",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 8, \"layer\": 1,")),
            "no point's weights of 2^8 rows",
        ),
        (
            "weights-of-few",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 3,")),
            "no point's weights of 2^3 rows",
        ),
        (
            "weights-of-many",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 23,")),
            "no point's weights of 2^23 rows",
        ),
        (
            "weights-twice",
            Box::new(|line| {
                let again = line.replace("barycentric_weights_8", "barycentric_weights_8_again");
                format!("{line}\n{again}")
            }),
            "two kernels for a point's weights of 2^8 rows",
        ),
    ];
    for (name, edit, says) in cases {
        let dir = changed_device(
            name,
            |text| line_changed(&text, weights, edit),
            untouched,
            false,
        );
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // The sum of 2^8 rows in parts: sixteen parts' four coordinates, from
    // 256 values and 1024 words of weights, in that order.
    let parts = "\"tinystark_inner_product_parts_8\"";
    let takes = "does not take what a sum in parts of 2^8 rows takes";
    let cases: Vec<(&str, OfLine, &str)> = vec![
        (
            "parts-of-one-part",
            Box::new(|line| line.replace(&sized("output", 64), &sized("output", 4))),
            takes,
        ),
        (
            "parts-of-a-part-to-a-row",
            Box::new(|line| line.replace(&sized("output", 64), &sized("output", 1024))),
            takes,
        ),
        (
            "parts-of-one-coordinate",
            Box::new(|line| line.replace(&sized("weights", 1024), &sized("weights", 256))),
            takes,
        ),
        (
            "parts-turned-round",
            Box::new(|line| {
                let (values, weights) = (sized("values", 256), sized("weights", 1024));
                line.replace(&values, "VALUES")
                    .replace(&weights, &values)
                    .replace("VALUES", &weights)
            }),
            takes,
        ),
        (
            "parts-and-a-carry",
            Box::new(|line| {
                let weights = sized("weights", 1024);
                line.replace(&weights, &format!("{weights}, {}", sized("carry", 4)))
            }),
            takes,
        ),
        (
            "parts-of-a-layer",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 8, \"layer\": 0,")),
            "no sum in parts of 2^8 rows",
        ),
        (
            "parts-of-few",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 3,")),
            "no sum in parts of 2^3 rows",
        ),
        (
            "parts-twice",
            Box::new(|line| {
                let again = line.replace("inner_product_parts_8", "inner_product_parts_8_again");
                format!("{line}\n{again}")
            }),
            "two kernels for the sum in parts of 2^8 rows",
        ),
    ];
    for (name, edit, says) in cases {
        let dir = changed_device(
            name,
            |text| line_changed(&text, parts, edit),
            untouched,
            false,
        );
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // Neither is a kernel of the CPU's pack: they read what is left on a
    // device.
    for (name, operation, says) in [
        (
            "cpu-weights",
            "barycentric_weights",
            "no point's weights of",
        ),
        ("cpu-parts", "inner_product_parts", "no sum in parts of"),
    ] {
        let dir = changed_pack(
            name,
            |text| {
                line_changed(&text, "\"tinystark_scale_8\"", |line| {
                    line.replace(
                        "\"operation\": \"scale\"",
                        &format!("\"operation\": \"{operation}\""),
                    )
                })
            },
            same,
            false,
        );
        let refusal = common::refusal(&dir);
        assert!(
            refusal.contains(says) && refusal.contains("a device's"),
            "{name}: {refusal}"
        );
    }

    // A pack written before a device had them is a pack still: the weights
    // are then the proof library's, and a column is summed by the CPU's
    // kernels.
    for (name, operations) in [
        ("without-weights", &["barycentric_weights"][..]),
        ("without-parts", &["inner_product_parts"][..]),
        (
            "without-what-follows",
            &[
                "barycentric_weights",
                "inner_product_parts",
                "accumulate_numerators",
                "combine_quotients",
                "fold_line",
                "fold_circle_into_line",
            ][..],
        ),
    ] {
        let pack = device_without(name, operations);
        assert!(!pack.device_weights(1 << 16), "{name}");
        assert_eq!(
            pack.device_numerators(1 << 16),
            name != "without-what-follows"
        );
    }
}

fn line(rng: &mut Lcg, log_size: u32) -> Vec<Vec<u32>> {
    (0..log_size as usize - 1)
        .map(|index| {
            rng.column(1 << (log_size as usize - 2 - index))
                .iter()
                .map(|t| 2 * t)
                .collect()
        })
        .collect()
}

#[test]
fn a_devices_transforms_are_the_cpus() {
    let Some((device, cpu)) = packs("a_devices_transforms_are_the_cpus") else {
        return;
    };
    let _alone = alone();
    let began = device.device_traffic_by_purpose();
    let written = device.device_written();
    let mut rng = Lcg(85);
    // Up to the size at which coefficients are kept in their natural order,
    // and past it.
    for log_size in [5u32, 9, 14, 16, 17, 20] {
        let n = 1usize << log_size;
        let twiddles = line(&mut rng, log_size);
        let inverse_size = rng.element();
        let values: Vec<Vec<u32>> = (0..3).map(|_| column(&mut rng, n)).collect();
        // `count` of the columns at once. The device takes the first of a
        // call's columns, and the CPU's threads the others if they come to
        // them first: with one column to a call, the device does every one.
        let interpolated = |pack: &KernelPack, count: usize| {
            let mut work = values.clone();
            let mut made = vec![vec![0xDEAD_BEEFu32; n]; work.len()];
            for (work, made) in work.chunks_mut(count).zip(made.chunks_mut(count)) {
                let mut columns: Vec<Interpolation<'_>> = work
                    .iter_mut()
                    .zip(made)
                    .map(|(values, coefficients)| Interpolation {
                        values,
                        coefficients,
                        line: twiddles.iter().map(Vec::as_slice).collect(),
                        inverse_size,
                    })
                    .collect();
                pack.interpolate_columns(&mut columns, 16).unwrap();
            }
            made
        };
        let mut ours = Vec::new();
        let did = worked(&device, || ours = interpolated(&device, 1));
        let theirs = interpolated(&cpu, 3);
        assert!(ours == theirs, "interpolating 2^{log_size} values");
        assert_eq!(did, (values.len() * n) as u64);
        // And shared with the CPU's threads: the same, whoever did which.
        let did = worked(&device, || {
            assert!(interpolated(&device, 3) == theirs);
        });
        assert!(did >= n as u64 && did <= (values.len() * n) as u64);

        // Onto the domain itself and onto one four times as large, which is
        // four of the smaller.
        for log_blowup in [0u32, 2] {
            let domain = line(&mut rng, log_size + log_blowup);
            let evaluated = |pack: &KernelPack, count: usize| {
                let mut made = vec![vec![0xDEAD_BEEFu32; n << log_blowup]; ours.len()];
                for (from, made) in ours.chunks(count).zip(made.chunks_mut(count)) {
                    let mut columns: Vec<Evaluation<'_>> = from
                        .iter()
                        .zip(made)
                        .map(|(coefficients, evaluations)| Evaluation {
                            coefficients,
                            evaluations,
                            line: domain.iter().map(Vec::as_slice).collect(),
                        })
                        .collect();
                    pack.evaluate_columns(&mut columns, 16).unwrap();
                }
                made
            };
            let mut on_device = Vec::new();
            let did = worked(&device, || on_device = evaluated(&device, 1));
            let theirs = evaluated(&cpu, 3);
            assert!(
                on_device == theirs,
                "evaluating 2^{log_size} coefficients on 2^{} points",
                log_size + log_blowup
            );
            assert_eq!(did, ((ours.len() * n) << log_blowup) as u64);
            assert!(evaluated(&device, 3) == theirs);
        }
    }
    // What it copied was counted for what it did.
    copied_for(&device, &began, &["the FFT"], &[]);
    // What is fetched as soon as it is made is made in the device's own
    // memory, of any size: none of the host's is lent to be written for it.
    assert_eq!(device.device_written(), written);
}

#[test]
fn what_a_device_is_sent_and_gives_back_is_counted() {
    let Some((device, _)) = packs("what_a_device_is_sent_and_gives_back_is_counted") else {
        return;
    };
    let _alone = alone();
    let mut rng = Lcg(86);
    let rows = 1usize << 16;
    let values = four(&mut rng, 2 * rows);
    let twiddles: Vec<u32> = rng.column(rows).iter().map(|t| 2 * t).collect();
    let mut folded = unwritten(rows);
    let before = device.device_traffic();
    let by_purpose = device.device_traffic_by_purpose();
    device
        .fold(
            Fold::Line,
            refs(&values),
            &twiddles,
            [1, 2, 3, 4],
            muts(&mut folded),
            1,
        )
        .unwrap();
    let after = device.device_traffic();
    assert!(after.0 > before.0);
    assert!(after.1 - before.1 >= 4 * (4 * 2 * rows + rows + 4) as u64);
    assert!(after.2 - before.2 >= 4 * (4 * rows) as u64);
    // And by what for: values in the prover's memory, sent for a kernel
    // and its result fetched. Nothing is counted for anything else, and
    // what is counted is all there was.
    assert_eq!(
        copied_since(&device, &by_purpose),
        vec![(
            "a kernel with its values sent",
            after.1 - before.1,
            after.2 - before.2
        )]
    );
    // Every purpose has its row, whether or not anything was copied for
    // it, and the rows are all the copies this process has made.
    let rows = device.device_traffic_by_purpose();
    assert_eq!(rows.len(), 14);
    let total = device.device_traffic();
    assert_eq!(rows.iter().map(|row| row.1).sum::<u64>(), total.1);
    assert_eq!(rows.iter().map(|row| row.2).sum::<u64>(), total.2);
    let unsaid = rows.iter().find(|row| row.0 == "no purpose said").unwrap();
    assert_eq!((unsaid.1, unsaid.2), (0, 0), "a copy with no purpose said");
}

#[test]
fn columns_of_two_domains_in_one_call_have_each_its_own_twiddles() {
    let Some((device, cpu)) =
        packs("columns_of_two_domains_in_one_call_have_each_its_own_twiddles")
    else {
        return;
    };
    // Twiddles are sent once for the columns that share them. Two domains
    // of one size share none.
    //
    // Three large columns and one thread of the CPU's: the device takes
    // the first, the thread the last, and whichever is done first takes the
    // second. Which that is depends on what else the card is doing, so this
    // holds the results whoever did which; that a card with two domains'
    // columns gives each its own twiddles is held in the crate, where a
    // card can be handed both (`kernels/fft.rs`).
    let mut rng = Lcg(88);
    let log_size = 20u32;
    let n = 1usize << log_size;
    let lines: Vec<Vec<Vec<u32>>> = (0..3).map(|_| line(&mut rng, log_size)).collect();
    let values: Vec<Vec<u32>> = (0..3).map(|_| column(&mut rng, n)).collect();
    let interpolated = |pack: &KernelPack, count: usize| {
        let mut work = values.clone();
        let mut made = vec![vec![0xDEAD_BEEFu32; n]; 3];
        let mut columns: Vec<Interpolation<'_>> = work
            .iter_mut()
            .zip(&mut made)
            .zip(&lines)
            .map(|((values, coefficients), line)| Interpolation {
                values,
                coefficients,
                line: line.iter().map(Vec::as_slice).collect(),
                inverse_size: 5,
            })
            .collect();
        for columns in columns.chunks_mut(count) {
            pack.interpolate_columns(columns, 1).unwrap();
        }
        made
    };
    let coefficients = interpolated(&cpu, 1);
    let mut most = 0;
    for _ in 0..4 {
        let mut ours = Vec::new();
        let did = worked(&device, || ours = interpolated(&device, 3));
        assert!(ours == coefficients, "interpolating on three domains");
        most = most.max(did);
    }
    assert!(most >= n as u64, "the device had no column of a call");
    let evaluated = |pack: &KernelPack, count: usize| {
        let mut made = vec![vec![0xDEAD_BEEFu32; n]; 3];
        let mut columns: Vec<Evaluation<'_>> = coefficients
            .iter()
            .zip(&mut made)
            .zip(&lines)
            .map(|((coefficients, evaluations), line)| Evaluation {
                coefficients,
                evaluations,
                line: line.iter().map(Vec::as_slice).collect(),
            })
            .collect();
        for columns in columns.chunks_mut(count) {
            pack.evaluate_columns(columns, 1).unwrap();
        }
        made
    };
    let evaluations = evaluated(&cpu, 1);
    let mut most = 0;
    for _ in 0..4 {
        let mut ours = Vec::new();
        let did = worked(&device, || ours = evaluated(&device, 3));
        assert!(ours == evaluations, "evaluating on three domains");
        most = most.max(did);
    }
    assert!(most >= n as u64, "the device had no column of a call");
}

/// The structures of the repository's file of constraints: each one's name,
/// and how many values and constants of each field it reads.
fn structures() -> Vec<(String, usize, usize, usize)> {
    let text = std::fs::read_to_string(repository_pack().join("constraints.json")).unwrap();
    let file: serde_json::Value = serde_json::from_str(&text).unwrap();
    file["structures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|text| {
            let text = text.as_str().unwrap();
            let name = Blake2sHasher::hash(text.as_bytes())
                .0
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            let structure: serde_json::Value = serde_json::from_str(text).unwrap();
            let count = |key: &str| structure[key].as_u64().unwrap() as usize;
            (name, count("values"), count("base"), count("secure"))
        })
        .collect()
}

#[test]
fn a_devices_constraints_are_the_cpus_and_a_table_is_one_or_the_others() {
    let test = "a_devices_constraints_are_the_cpus_and_a_table_is_one_or_the_others";
    let Some((device, cpu)) = packs(test) else {
        return;
    };
    // The device's pack says whether it has constraints' kernels: where its
    // manifest has their records, the pack that was opened has them.
    let manifest = std::fs::read_to_string(device_pack().join("kernels.json")).unwrap();
    let written = manifest.matches("\"operation\": \"constraint\"").count();
    let Some((kernels, log_launch)) = device.device_constraint_kernels() else {
        assert_eq!(written, 0, "the device's constraints were not kept");
        eprintln!("{test}: not run, the device's pack has no constraints");
        return;
    };
    let structures = structures();
    assert_eq!((kernels, written), (structures.len(), structures.len()));
    assert_eq!(cpu.device_constraint_kernels(), None);
    // A pack whose device lacks the kernel of the first structure.
    let lacking = changed_device(
        "no-constraint",
        |text| {
            let name = &structures[0].0;
            let lines: Vec<&str> = text.lines().filter(|line| !line.contains(name)).collect();
            assert_eq!(lines.len() + 1, text.lines().count());
            lines.join("\n") + "\n"
        },
        |images| images,
        false,
    );
    let mut mixed = cpu_pack();
    mixed.attach_device(&lacking, number()).unwrap();
    assert_eq!(
        mixed.device_constraint_kernels(),
        Some((kernels - 1, log_launch))
    );

    let mut rng = Lcg(89);
    // A table of half a launch's rows, on two cosets: one launch. One of
    // four times that: several. And where a launch is of more than 32 rows,
    // one too small for it, which is the CPU's kernels'.
    let mut sizes = vec![log_launch - 1, log_launch + 1];
    if log_launch > 6 {
        sizes.push(log_launch - 2);
    }
    for table_log_size in sizes {
        let rows = 2usize << table_log_size;
        let fits = table_log_size + 1 >= log_launch;
        // Constraints of this table: with the first structure, and without.
        for (of, device_has_all) in [(0..5usize, false), (1..6, true)] {
            let held: Vec<Vec<Vec<u32>>> = structures[of.clone()]
                .iter()
                .map(|(_, values, ..)| (0..*values).map(|_| column(&mut rng, rows)).collect())
                .collect();
            let constants: Vec<(Vec<u32>, Vec<u32>)> = structures[of.clone()]
                .iter()
                .map(|(_, _, base, secure)| (rng.column(*base), rng.column(4 * secure)))
                .collect();
            let constraints: Vec<Constraint<'_>> = structures[of.clone()]
                .iter()
                .zip(&held)
                .zip(&constants)
                .map(|(((name, ..), columns), (base, secure))| Constraint {
                    structure: name,
                    values: columns
                        .iter()
                        .enumerate()
                        .map(|(index, column)| ConstraintValue {
                            column,
                            // Some from the row before, and some the row after.
                            offset: [0, 0, -1, 1][index % 4],
                        })
                        .collect(),
                    base,
                    secure,
                    coefficients: (0..2)
                        .map(|_| std::array::from_fn(|_| rng.element()))
                        .collect(),
                })
                .collect();
            let start = four(&mut rng, rows);
            let run = |pack: &KernelPack| {
                let mut accumulator = start.clone();
                let did = worked(pack, || {
                    pack.accumulate_constraints(
                        &constraints,
                        table_log_size,
                        muts(&mut accumulator),
                        16,
                    )
                    .unwrap();
                });
                (accumulator, did)
            };
            let (theirs, none) = run(&cpu);
            assert_eq!(none, 0);
            let all = (rows * constraints.len()) as u64;
            // The device has every structure's kernel: the table is its.
            let (ours, did) = run(&device);
            assert!(ours == theirs, "a table of 2^{table_log_size} rows");
            assert_eq!(did, if fits { all } else { 0 });
            // It lacks one of this table's: the table is the CPU's kernels',
            // all of it. A table's sum is carried from one constraint to
            // the next where the kernels are.
            let (ours, did) = run(&mixed);
            assert!(ours == theirs, "a table of 2^{table_log_size} rows");
            assert_eq!(did, if fits && device_has_all { all } else { 0 });
        }
    }
}

#[test]
fn a_tables_constraints_on_a_device_are_the_cpus_from_columns_where_they_are() {
    let test = "a_tables_constraints_on_a_device_are_the_cpus_from_columns_where_they_are";
    let Some((device, cpu)) = packs(test) else {
        return;
    };
    let _alone = alone();
    let began = device.device_traffic_by_purpose();
    let Some((_, log_launch)) = device.device_constraint_kernels() else {
        eprintln!("{test}: not run, the device's pack has no constraints");
        return;
    };
    let structures = structures();
    let of = &structures[..6];
    let named = || {
        let each = of.iter();
        each.map(|(name, values, base, secure)| (name.as_str(), *values, *base, *secure))
    };
    let mut rng = Lcg(92);
    // A table whose two cosets are two launches' rows, one of eight, and
    // one of a single launch, whose rows are then of both cosets. And one
    // of 2^16 rows at the least, whose sums are columns large enough to be
    // written in the host's memory where that is the device's.
    let mut sizes = vec![log_launch, log_launch + 2, log_launch - 1];
    if log_launch + 2 < 15 {
        sizes.push(15);
    }
    for table_log_size in sizes {
        let rows = 2usize << table_log_size;
        assert!(device.device_constraints(named(), [0], table_log_size, table_log_size + 1));
        // A pack has the kernels that move a column to a neighbouring row
        // for the sizes of its FFT's. Where it has them the table reads the
        // row before and the row after; where it has not, such a table is
        // the CPU's kernels', and this one reads a row's own alone.
        let neighbours =
            device.device_constraints(named(), [0, -1, 1], table_log_size, table_log_size + 1);
        assert!(neighbours || table_log_size != log_launch);
        // A table whose rows are fewer than a launch's is not the device's,
        // whatever it reads.
        let fewer = table_log_size.min(log_launch - 2);
        assert!(!device.device_constraints(named(), [0], fewer, fewer + 1));
        // It has no kernel for a row two on, nor for a table on four
        // cosets.
        assert!(!device.device_constraints(named(), [2], table_log_size, table_log_size + 1));
        assert!(!device.device_constraints(named(), [1], table_log_size - 1, table_log_size + 1));
        // Each constraint's columns on the device, some twice as long as
        // the rows that are read, as a column is on the domain it is
        // committed on; every third value's is in the prover's memory.
        let held: Vec<Vec<OnDevice>> = of
            .iter()
            .map(|(_, values, ..)| {
                let each = (0..*values).map(|index| kept(&device, &mut rng, rows << (index % 2)));
                each.collect()
            })
            .collect();
        let constants: Vec<(Vec<u32>, Vec<u32>)> = of
            .iter()
            .map(|(_, _, base, secure)| (rng.column(*base), rng.column(4 * secure)))
            .collect();
        let coefficients: Vec<Vec<[u32; 4]>> = of
            .iter()
            .map(|_| {
                let each = (0..2).map(|_| std::array::from_fn(|_| rng.element()));
                each.collect()
            })
            .collect();
        // A constraint's second value is its first's column again, at the
        // row before, and its fourth the same column at the row after: one
        // column read at three rows. The others are from a row's own, the
        // row before and the row after.
        let which = |index: usize| if index == 1 || index == 3 { 0 } else { index };
        let offset = |index: usize| match neighbours {
            true => [0, -1, 0, 1, -1][index % 5],
            false => 0,
        };
        let slices: Vec<Vec<&[u32]>> = held
            .iter()
            .map(|columns| {
                columns
                    .iter()
                    .map(|column| column.here.as_slice())
                    .collect()
            })
            .collect();
        let theirs_given: Vec<Constraint<'_>> = (0..of.len())
            .map(|k| Constraint {
                structure: &of[k].0,
                values: (0..held[k].len())
                    .map(|index| ConstraintValue {
                        column: slices[k][which(index)],
                        offset: offset(index),
                    })
                    .collect(),
                base: &constants[k].0,
                secure: &constants[k].1,
                coefficients: coefficients[k].clone(),
            })
            .collect();
        let ours_given: Vec<DeviceConstraint<'_>> = (0..of.len())
            .map(|k| DeviceConstraint {
                structure: &of[k].0,
                values: (0..held[k].len())
                    .map(|index| DeviceConstraintValue {
                        column: if which(index) % 3 == 2 {
                            &slices[k][which(index)] as &dyn Placed
                        } else {
                            &held[k][which(index)] as &dyn Placed
                        },
                        offset: offset(index),
                    })
                    .collect(),
                base: &constants[k].0,
                secure: &constants[k].1,
                coefficients: coefficients[k].clone(),
            })
            .collect();
        let start = Mixed::new(&device, &mut rng, rows);
        let mut theirs: Four = start.slices().map(<[u32]>::to_vec);
        cpu.accumulate_constraints(&theirs_given, table_log_size, muts(&mut theirs), 16)
            .unwrap();
        let before = device.device_tables();
        let slices_of_start;
        let made = device
            .accumulate_constraints_on_device(
                &ours_given,
                table_log_size,
                placed!(start, slices_of_start),
            )
            .unwrap();
        assert!(
            fetched(made) == theirs,
            "a table of 2^{table_log_size} rows"
        );
        assert!(device.device_tables().0 > before.0);
        // A second table's are added to what the first left on the device.
        let slices_of_start;
        let first = device
            .accumulate_constraints_on_device(
                &ours_given[..3],
                table_log_size,
                placed!(start, slices_of_start),
            )
            .unwrap();
        let first: Vec<OnDevice> = first
            .into_iter()
            .map(|there| {
                in_its_place(&there);
                let here = there.to_host(4).unwrap();
                let here = here.as_slice().iter().map(|value| value.0).collect();
                OnDevice { there, here }
            })
            .collect();
        let both = device
            .accumulate_constraints_on_device(
                &ours_given[3..],
                table_log_size,
                [&first[0], &first[1], &first[2], &first[3]],
            )
            .unwrap();
        assert!(fetched(both) == theirs, "2^{table_log_size} rows, in two");
        // What a constraint is not given is refused.
        let slices_of_start;
        let refused = device
            .accumulate_constraints_on_device(
                &ours_given,
                table_log_size + 1,
                placed!(start, slices_of_start),
            )
            .unwrap_err();
        assert!(
            refused.contains("more rows than the table has"),
            "{refused}"
        );
        // Room is made for a table's sums before they are kept.
        let slices_of_start;
        let from = placed!(start, slices_of_start);
        room_is_made_before(&device, rows, "a table's sums", &|| {
            device
                .accumulate_constraints_on_device(&ours_given, table_log_size, from)
                .unwrap()
        });
    }
    // What it copied was counted for what it did.
    // The table's columns are sent to stay, and what they add up to is
    // read.
    copied_for(
        &device,
        &began,
        &["a table's constraints", "a host's column sent to stay"],
        &["a column the host read", "a column moved out for room"],
    );
}

#[test]
fn a_tables_lookup_columns_made_on_a_device_are_the_cpus() {
    let test = "a_tables_lookup_columns_made_on_a_device_are_the_cpus";
    let Some((device, cpu)) = packs(test) else {
        return;
    };
    let _alone = alone();
    let began = device.device_traffic_by_purpose();
    let mut rng = Lcg(93);
    let elements: [u32; LOOKUP_ELEMENTS] = std::array::from_fn(|_| rng.element());
    // One launch's rows, and several launches', of two sizes of kernel.
    for log_rows in [12u32, 13, 16, 17] {
        let rows = 1usize << log_rows;
        assert!(device.device_fractions(rows));
        let columns: Vec<Vec<u32>> = (0..9).map(|_| column(&mut rng, rows)).collect();
        let of = |index: usize| LookupValue::Column(&columns[index]);
        // Entries of six values and of fewer, of columns and of constants,
        // with each kind of multiplicity, some reading a column another
        // reads: three columns of two entries and one of one.
        let entries = [
            LookupEntry {
                multiplicity: Multiplicity::One,
                values: vec![of(0), of(1), LookupValue::Constant(7), of(2), of(3), of(4)],
            },
            LookupEntry {
                multiplicity: Multiplicity::Column(&columns[5]),
                values: vec![of(1), LookupValue::Constant(P - 1)],
            },
            LookupEntry {
                multiplicity: Multiplicity::Negated(&columns[6]),
                values: vec![of(7), of(0), of(8)],
            },
            LookupEntry {
                multiplicity: Multiplicity::Negated(&columns[5]),
                values: vec![LookupValue::Constant(0)],
            },
            LookupEntry {
                multiplicity: Multiplicity::One,
                values: vec![],
            },
            LookupEntry {
                multiplicity: Multiplicity::Column(&columns[8]),
                values: vec![of(2), of(2), of(2), of(2), of(2), of(2)],
            },
            LookupEntry {
                multiplicity: Multiplicity::Negated(&columns[0]),
                values: vec![of(6)],
            },
        ];
        let pairs: Vec<&[LookupEntry<'_>]> = entries.chunks(2).collect();
        let mut theirs: Vec<Four> = Vec::new();
        for pair in &pairs {
            let mut made = unwritten(rows);
            cpu.lookup_fractions(
                pair,
                &elements,
                theirs.last().map(refs),
                muts(&mut made),
                16,
            )
            .unwrap();
            theirs.push(made);
        }
        let before = (device.device_tables(), device.lookup_rows());
        let (lent, sent) = (device.device_lent(), device.device_traffic().1);
        let written = device.device_written();
        let ours = device
            .lookup_columns_on_device(&pairs, &elements, rows)
            .unwrap();
        // The nine columns the entries read. Where the device's memory is
        // the host's they are lent for the call, each once, and nothing of
        // them is sent; on a card, and under the least that is lent, they
        // are sent. What was lent is given back by the call's end.
        let (made, bytes, now) = device.device_lent();
        let sent = device.device_traffic().1 - sent;
        let of_columns = (9 * 4 * rows) as u64;
        if DEVICE == "METAL" && 4 * rows >= LARGE_BYTES {
            assert_eq!((made - lent.0, bytes - lent.1), (9, of_columns));
            assert!(sent < of_columns / 9, "{sent} bytes sent at 2^{log_rows}");
        } else {
            assert_eq!((made, bytes), (lent.0, lent.1), "2^{log_rows} rows");
            assert!(sent >= of_columns, "{sent} bytes sent at 2^{log_rows}");
        }
        // The columns it made, four coordinates each, are written in the
        // host's memory where that is the device's, and are the device's
        // to read there for as long as they are kept: memory lent to be
        // written, and nothing else that the call was lent is.
        let made_in_host = DEVICE == "METAL" && 4 * rows >= LARGE_BYTES;
        let (count, bytes) = device.device_written();
        let wrote = if made_in_host {
            4 * pairs.len() as u64
        } else {
            0
        };
        assert_eq!(
            (count - written.0, bytes - written.1),
            (wrote, wrote * 4 * rows as u64),
            "2^{log_rows} rows"
        );
        assert_eq!(
            now,
            lent.2 + wrote,
            "what a call was lent, it has given back"
        );
        assert_eq!(ours.len(), theirs.len());
        for (index, (ours, theirs)) in ours.into_iter().zip(&theirs).enumerate() {
            assert!(ours
                .iter()
                .all(|one| one.is_in_host_memory() == made_in_host));
            assert!(
                fetched(ours) == *theirs,
                "column {index} of 2^{log_rows} rows"
            );
        }
        // Dropped, the columns' memory is given back by whoever takes the
        // device next.
        device.device_columns().unwrap();
        assert_eq!(device.device_lent().2, lent.2, "2^{log_rows} rows");
        let after = (device.device_tables(), device.lookup_rows());
        assert!(after.0 .1 > before.0 .1);
        assert_eq!(after.1 .0 - before.1 .0, (rows * entries.len()) as u64);
        // A column of three entries is refused, and one of another length.
        let refused = device
            .lookup_columns_on_device(&[&entries[..3]], &elements, rows)
            .unwrap_err();
        assert!(refused.contains("one or of two"), "{refused}");
        let refused = device
            .lookup_columns_on_device(&pairs, &elements, 2 * rows)
            .unwrap_err();
        assert!(refused.contains("is not of the"), "{refused}");
    }
    // What it copied was counted for what it did.
    // The columns are made there and read here to be held to the CPU's:
    // fetched because the host read them, or, where the device has no room
    // for a column, as soon as they were made.
    let fetched = ["a column the host read", "a column moved out for room"];
    copied_for(&device, &began, &["the lookup columns"], &fetched);
    let whole = copied_since(&device, &began);
    assert!(whole
        .iter()
        .any(|row| fetched.contains(&row.0) && row.2 > 0));
    // Which of the two it was is the device's room: with none every
    // column is moved out, and with a gigabyte and more these small ones
    // stay until they are read.
    let room = device.device_columns().unwrap().budget;
    let by_name = |name: &str| whole.iter().any(|row| row.0 == name);
    if room == 0 {
        // But a column the device wrote in the host's memory is not moved
        // out, having no room to give up: the test's larger ones, read as
        // a card's are, by a copy.
        let in_host = DEVICE == "METAL";
        assert!(
            by_name(fetched[1]) && by_name(fetched[0]) == in_host,
            "{whole:?}"
        );
    } else if room >= 1 << 30 {
        assert!(by_name(fetched[0]) && !by_name(fetched[1]), "{whole:?}");
    }
}

#[test]
fn a_columns_rows_read_together_from_a_device_are_its_values() {
    let test = "a_columns_rows_read_together_from_a_device_are_its_values";
    let Some((device, _)) = packs(test) else {
        return;
    };
    let _alone = alone();
    assert!(device.device_reads_rows());
    let mut rng = Lcg(94);
    let column = kept(&device, &mut rng, 1 << 14);
    if column.there.pin().unwrap().is_none() {
        // With no room on the device the column was moved out as soon as
        // it was sent: there is nothing there to read, and nothing is.
        let rows: std::sync::Arc<[usize]> = vec![1, 2, 3].into();
        assert!(!device.read_rows(&column.there, &rows).unwrap());
        assert_eq!(column.there.read_before(1), None);
        return;
    }
    // No row, one, a launch's sixteen, one more, and many, some twice.
    for count in [0usize, 1, 16, 17, 116] {
        let rows: std::sync::Arc<[usize]> = (0..count)
            .map(|index| (index * 7919 + index / 3) % column.here.len())
            .chain((count > 20).then_some(7919))
            .collect();
        assert!(column.there.read_before(5).is_none() || rows.contains(&5) || count == 0);
        let before = device.device_traffic();
        let by_purpose = device.device_traffic_by_purpose();
        assert!(device.read_rows(&column.there, &rows).unwrap());
        let after = device.device_traffic();
        let copied = copied_since(&device, &by_purpose);
        let read = ("rows read for the host", 0, after.2 - before.2);
        assert!(copied == vec![read] || (rows.is_empty() && copied.is_empty()));
        for row in rows.iter() {
            assert_eq!(column.there.read_before(*row), Some(column.here[*row]));
        }
        assert_eq!(column.there.read_before(3), None);
        // A launch for each sixteen, and one copy back of as many words.
        assert_eq!(after.0 - before.0, rows.len().div_ceil(16) as u64);
        assert_eq!(after.2 - before.2, 4 * 16 * rows.len().div_ceil(16) as u64);
        assert_eq!(after.1, before.1);
    }
    // A pack written before a device had the kernel reads none together.
    let without = device_without("without-pick", &["pick"]);
    assert!(!without.device_reads_rows());
    let rows: std::sync::Arc<[usize]> = vec![1, 2, 3].into();
    assert!(!without.read_rows(&column.there, &rows).unwrap());
}

// ---------------------------------------------------------------------------
// What is refused
// ---------------------------------------------------------------------------

#[test]
fn a_device_is_opened_by_its_number_and_one_the_machine_lacks_is_refused() {
    let test = "a_device_is_opened_by_its_number_and_one_the_machine_lacks_is_refused";
    let Some((device, cpu)) = packs(test) else {
        return;
    };
    // The device is the one of the number the environment names.
    assert_eq!(device.device_number(), Some(number()));
    assert_eq!(cpu.device_number(), None);
    // No machine has this many. The refusal says how many this one has,
    // and a Mac that it has one GPU.
    let refused = match cpu_pack().attach_device(&device_pack(), 4096) {
        Ok(()) => panic!("a device of number 4096 was opened"),
        Err(why) => why,
    };
    if DEVICE == "CUDA" {
        assert!(refused.contains("CUDA:4096"), "{refused}");
        assert!(refused.contains("numbered from 0"), "{refused}");
    } else {
        assert!(refused.contains("METAL:4096"), "{refused}");
        assert!(refused.contains("one GPU"), "{refused}");
    }
    // Nor is another of the machine's devices opened by a process that has
    // one. On a machine with one device its number is one the machine has
    // not, and the count refuses it; on a machine with more, it is refused
    // because a process has one card, which is the test of that refusal.
    let other = usize::from(number() == 0);
    let refused = match cpu_pack().attach_device(&device_pack(), other) {
        Ok(()) => panic!(
            "a process with {DEVICE}:{} open opened {DEVICE}:{other}",
            number()
        ),
        Err(why) => why,
    };
    assert!(refused.contains(&format!("{DEVICE}:{other}")), "{refused}");
    if DEVICE == "CUDA" {
        let has_one = format!("this process has CUDA:{} open", number());
        assert!(
            refused.contains("numbered from 0") || refused.contains(&has_one),
            "{refused}"
        );
    } else {
        assert!(refused.contains("one GPU"), "{refused}");
    }
    // What was refused is not what the process is left with: the device
    // it had is still the one it has, and still computes.
    let mut again = cpu_pack();
    again.attach_device(&device_pack(), number()).unwrap();
    assert_eq!(again.device_number(), Some(number()));
    let (rows, mut rng) = (1usize << 12, Lcg(83));
    let values = four(&mut rng, 2 * rows);
    let twiddles: Vec<u32> = rng.column(rows).iter().map(|t| 2 * t).collect();
    let alpha: [u32; 4] = std::array::from_fn(|_| rng.element());
    let (mut ours, mut theirs) = (unwritten(rows), unwritten(rows));
    let did = worked(&again, || {
        let (values, ours) = (refs(&values), muts(&mut ours));
        again
            .fold(Fold::Line, values, &twiddles, alpha, ours, 16)
            .unwrap();
    });
    let theirs_into = muts(&mut theirs);
    cpu.fold(Fold::Line, refs(&values), &twiddles, alpha, theirs_into, 16)
        .unwrap();
    assert!(ours == theirs);
    assert_eq!(did, rows as u64);
}

/// The device's pack these tests are run with.
fn device_pack() -> PathBuf {
    match std::env::var(DEVICE_PACK_VARIABLE) {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => repository_pack().join(DEVICE_DIRECTORY),
    }
}

/// A copy of the device's pack with its manifest and its images changed.
/// `rehash` says whether the manifest's hash is made the changed images'.
fn changed_device(
    name: &str,
    manifest: impl FnOnce(String) -> String,
    images: impl FnOnce(Vec<u8>) -> Vec<u8>,
    rehash: bool,
) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("device-changed")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let old = std::fs::read(device_pack().join(DEVICE_IMAGE_FILE)).unwrap();
    let hash = |bytes: &[u8]| -> String {
        Blake2sHasher::hash(bytes)
            .0
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    let mut text = std::fs::read_to_string(device_pack().join("kernels.json")).unwrap();
    assert!(text.contains(&hash(&old)));
    let new = images(old.clone());
    if rehash {
        text = text.replace(&hash(&old), &hash(&new));
    }
    std::fs::write(dir.join(DEVICE_IMAGE_FILE), new).unwrap();
    std::fs::write(dir.join("kernels.json"), manifest(text)).unwrap();
    dir
}

/// What attaching the device's pack in `dir` is refused with.
fn refused(dir: &Path) -> String {
    match cpu_pack().attach_device(dir, number()) {
        Ok(()) => panic!("{} was attached", dir.display()),
        Err(why) => why,
    }
}

/// `text` with its first line that has `containing` in it put through
/// `edit`: a manifest has a kernel to a line.
fn line_changed(text: &str, containing: &str, edit: impl Fn(&str) -> String) -> String {
    let mut found = false;
    let lines: Vec<String> = text
        .lines()
        .map(|line| {
            if !found && line.contains(containing) {
                found = true;
                edit(line)
            } else {
                line.to_owned()
            }
        })
        .collect();
    assert!(found, "no line with {containing:?}");
    lines.join("\n") + "\n"
}

/// The text of `line` from `key` up to and including the bracket that
/// closes its value: `"global": [1, 2, 3]`.
fn field(line: &str, key: &str) -> String {
    let from = line
        .find(key)
        .unwrap_or_else(|| panic!("no {key} in {line}"));
    let to = from + line[from..].find(']').unwrap() + 1;
    line[from..to].to_owned()
}

/// A change to a manifest's text, and one to a line of it.
type OfText = Box<dyn FnOnce(String) -> String>;
type OfLine = Box<dyn Fn(&str) -> String>;

#[test]
fn a_devices_pack_that_is_not_this_provers_is_refused() {
    if packs("a_devices_pack_that_is_not_this_provers_is_refused").is_none() {
        return;
    }
    let untouched = |images: Vec<u8>| images;
    let replaced = |old: &str, new: &str| {
        let (old, new) = (old.to_owned(), new.to_owned());
        move |text: String| {
            assert!(text.contains(&old), "{old:?} is not in the manifest");
            text.replacen(&old, &new, 1)
        }
    };
    // The manifest's own words for the device and for what its kernels are.
    let device = format!("\"device\": \"{DEVICE}\"");
    let language = format!("\"language\": \"{DEVICE_LANGUAGE}\"");
    // What the manifest's head says.
    let cases: Vec<(&str, OfText, &str)> = vec![
        (
            "format",
            Box::new(replaced("tinystark-kernels/4", "tinystark-kernels/3")),
            "is of format",
        ),
        (
            "device",
            // A device no build has a loader for.
            Box::new(replaced(&device, "\"device\": \"WEBGPU\"")),
            "the device this prover has beyond the CPU is",
        ),
        (
            "cpu",
            Box::new(replaced(&device, "\"device\": \"CPU\"")),
            "the device this prover has beyond the CPU is",
        ),
        (
            "language",
            Box::new(replaced(&language, "\"language\": \"C\"")),
            "whose kernels are",
        ),
        (
            "tinygrad",
            Box::new(|text: String| {
                line_changed(&text, "\"tinygrad\"", |_| {
                    " \"tinygrad\": \"0.0.1\",".into()
                })
            }),
            "written by tinygrad 0.0.1",
        ),
        (
            "field",
            Box::new(replaced(
                &format!("{language},"),
                &format!("{language}, \"note\": 1,"),
            )),
            "unknown field",
        ),
    ];
    for (name, manifest, says) in cases {
        let dir = changed_device(name, manifest, untouched, false);
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // What a pack was compiled for is the loader's to read, in the loader's
    // words: a card's compute capability, or the family of a Mac's GPU and
    // the version of Metal's language.
    let without = |field: &'static str| {
        move |text: String| {
            let line = text.lines().find(|line| line.contains(field)).unwrap();
            text.replacen(&format!("{line}\n"), "", 1)
        }
    };
    let with = |field: &'static str, value: &'static str| {
        move |text: String| line_changed(&text, field, |_| format!(" {field}: \"{value}\","))
    };
    let cases: Vec<(&str, OfText, &str)> = if DEVICE == "METAL" {
        let unsaid = "does not say what GPU";
        let version = "what version of Metal's language";
        vec![
            ("no-arch", Box::new(without("\"arch\"")), unsaid),
            ("arch-name", Box::new(with("\"arch\"", "sm_86")), unsaid),
            ("arch-none", Box::new(with("\"arch\"", "Apple0")), unsaid),
            // A family no GPU is of yet.
            (
                "arch",
                Box::new(with("\"arch\"", "Apple99")),
                "of the family Apple99",
            ),
            (
                "no-language-version",
                Box::new(without("\"language_version\"")),
                version,
            ),
            (
                "language-version",
                Box::new(with("\"language_version\"", "metal9.9")),
                version,
            ),
        ]
    } else {
        let unsaid = "does not say what card";
        vec![
            ("no-arch", Box::new(without("\"arch\"")), unsaid),
            ("arch-name", Box::new(with("\"arch\"", "x86")), unsaid),
            (
                "arch",
                Box::new(with("\"arch\"", "sm_999")),
                "compute capability 999",
            ),
            // A language's version is what another device's pack says.
            (
                "language-version",
                Box::new(replaced(
                    &format!("{language},"),
                    &format!("{language}, \"language_version\": \"metal4.0\","),
                )),
                "which a card's pack does not say",
            ),
        ]
    };
    for (name, manifest, says) in cases {
        let dir = changed_device(name, manifest, untouched, false);
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // What a kernel's record says of its image and its launch. An image is
    // a card's text, which ends with its one zero byte, or one of Metal's
    // libraries, from its first four letters to its last four.
    let (whole, launched) = if DEVICE == "METAL" {
        ("is not a Metal library", "a GPU does not launch")
    } else {
        ("ends with a zero byte", "a card does not launch")
    };

    let first = "\"operation\": ";
    let cases: Vec<(&str, OfLine, &str)> = vec![
        (
            "image-outside",
            Box::new(|line| {
                let image = field(line, "\"image\"");
                line.replace(&image, "\"image\": [4000000000, 100]")
            }),
            "not inside the pack's file",
        ),
        (
            "image-overflow",
            Box::new(|line| {
                let image = field(line, "\"image\"");
                line.replace(&image, "\"image\": [18446744073709551615, 2]")
            }),
            "not inside the pack's file",
        ),
        (
            "image-cut",
            Box::new(|line| {
                // One byte fewer: the image is then not all of itself.
                let image = field(line, "\"image\"");
                let length: usize = image[image.rfind(' ').unwrap() + 1..image.len() - 1]
                    .parse()
                    .unwrap();
                let cut = image.replace(&format!(" {length}]"), &format!(" {}]", length - 1));
                line.replace(&image, &cut)
            }),
            whole,
        ),
        (
            "image-two",
            Box::new(|line| {
                // And one byte more: it runs into the next.
                let image = field(line, "\"image\"");
                let length: usize = image[image.rfind(' ').unwrap() + 1..image.len() - 1]
                    .parse()
                    .unwrap();
                let more = image.replace(&format!(" {length}]"), &format!(" {}]", length + 1));
                line.replace(&image, &more)
            }),
            whole,
        ),
        (
            "no-image",
            Box::new(|line| line.replace(&format!(", {}", field(line, "\"image\"")), "")),
            "does not say how it is launched or where its image is",
        ),
        (
            "no-global",
            Box::new(|line| line.replace(&format!(", {}", field(line, "\"global\"")), "")),
            "does not say how it is launched or where its image is",
        ),
        (
            "no-local",
            Box::new(|line| line.replace(&format!(", {}", field(line, "\"local\"")), "")),
            "does not say how it is launched or where its image is",
        ),
        (
            "no-groups",
            Box::new(|line| line.replace(&field(line, "\"global\""), "\"global\": [0, 1, 1]")),
            launched,
        ),
        (
            "no-threads",
            Box::new(|line| line.replace(&field(line, "\"local\""), "\"local\": [1, 0, 1]")),
            launched,
        ),
        (
            "threads",
            Box::new(|line| line.replace(&field(line, "\"local\""), "\"local\": [64, 32, 1]")),
            launched,
        ),
        (
            "groups",
            // More groups along an axis than a card starts. Metal has no
            // such number, and there the case is of no groups along one.
            Box::new(|line| {
                let many = if DEVICE == "METAL" {
                    "[1, 0, 1]"
                } else {
                    "[1, 65536, 1]"
                };
                line.replace(&field(line, "\"global\""), &format!("\"global\": {many}"))
            }),
            launched,
        ),
        (
            "two-axes",
            Box::new(|line| line.replace(&field(line, "\"local\""), "\"local\": [32, 1]")),
            "kernels.json",
        ),
    ];
    for (name, edit, says) in cases {
        let dir = changed_device(
            name,
            |text| line_changed(&text, first, |line| edit(line)),
            untouched,
            false,
        );
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // A sum is the CPU's kernels': a record of one, with all a device's
    // record has, is refused as that.
    let dir = changed_device(
        "sum",
        |text| {
            line_changed(&text, first, |line| {
                format!(
                    "  {{\"operation\": \"sum_rows\", \"log_size\": 4, \"function\": \
                     \"tinystark_sum_rows_4\", \"arguments\": [{{\"role\": \"output\", \"dtype\": \
                     \"uint32\", \"size\": 4}}, {{\"role\": \"carry\", \"dtype\": \"uint32\", \
                     \"size\": 4}}, {{\"role\": \"values\", \"dtype\": \"uint32\", \"size\": \
                     64}}], {}, {}, {}}},",
                    field(line, "\"global\""),
                    field(line, "\"local\""),
                    field(line, "\"image\"")
                )
            })
        },
        untouched,
        false,
    );
    let refusal = refused(&dir);
    assert!(refusal.contains("is a sum"), "{refusal}");

    // The images are not the ones the manifest hashed: one byte of them
    // changed, and one fewer.
    let dir = changed_device(
        "byte",
        same,
        |mut images| {
            images[100] ^= 1;
            images
        },
        false,
    );
    assert!(refused(&dir).contains("not the file its manifest was written for"));
    let dir = changed_device(
        "short",
        same,
        |mut images| {
            images.pop();
            images
        },
        false,
    );
    assert!(refused(&dir).contains("not the file its manifest was written for"));
    // No pack there at all.
    let nowhere = Path::new(env!("CARGO_TARGET_TMPDIR")).join("device-changed/nowhere");
    assert!(refused(&nowhere).contains("kernels.json"));
}

#[test]
fn a_devices_lifts_and_hashing_of_pairs_are_refused_unless_they_are_what_they_say() {
    let test = "a_devices_lifts_and_hashing_of_pairs_are_refused_unless_they_are_what_they_say";
    if packs(test).is_none() {
        return;
    }
    let untouched = |images: Vec<u8>| images;
    // A lift of a column's rows by 2^3 to 2^8 rows: 256 values from 32.
    let lift = "\"tinystark_lift_8_by_3_of_1\"";
    const OUT: &str = "{\"role\": \"output\", \"dtype\": \"uint32\", \"size\": 256}";
    const VALUES: &str = "{\"role\": \"values\", \"dtype\": \"uint32\", \"size\": 32}";
    fn sized(role: &str, size: usize) -> String {
        format!("{{\"role\": \"{role}\", \"dtype\": \"uint32\", \"size\": {size}}}")
    }
    let takes = "does not take what a lift to 2^8 rows takes";
    let cases: Vec<(&str, OfLine, &str)> = vec![
        (
            "lift-of-two-words",
            Box::new(|line| {
                line.replace(OUT, &sized("output", 512))
                    .replace(VALUES, &sized("values", 64))
            }),
            takes,
        ),
        (
            "lift-by-nothing",
            Box::new(|line| line.replace(VALUES, &sized("values", 256))),
            takes,
        ),
        (
            "lift-by-its-rows",
            Box::new(|line| line.replace(VALUES, &sized("values", 1))),
            takes,
        ),
        (
            "lift-of-no-values",
            Box::new(|line| line.replace(VALUES, &sized("values", 0))),
            takes,
        ),
        (
            "lift-by-no-power",
            Box::new(|line| line.replace(VALUES, &sized("values", 48))),
            takes,
        ),
        (
            "lift-of-another",
            Box::new(|line| line.replace(VALUES, &sized("column", 32))),
            takes,
        ),
        (
            "lift-of-two",
            Box::new(|line| line.replace(VALUES, &format!("{VALUES}, {VALUES}"))),
            takes,
        ),
        (
            "lift-of-a-layer",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 8, \"layer\": 1,")),
            "no lift to 2^8 rows",
        ),
        (
            "lift-to-few",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 3,")),
            "no lift to 2^3 rows",
        ),
        (
            "lift-to-many",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 23,")),
            "no lift to 2^23 rows",
        ),
        (
            "lift-twice",
            Box::new(|line| {
                let again = line.replace("lift_8_by_3_of_1", "lift_8_by_3_of_1_again");
                format!("{line}\n{again}")
            }),
            "two kernels for the lift of rows of 1 words by 2^3 to 2^8 rows",
        ),
    ];
    for (name, edit, says) in cases {
        let dir = changed_device(
            name,
            |text| line_changed(&text, lift, edit),
            untouched,
            false,
        );
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // The hashing of 2^8 pairs: 2048 words of states from as many, and
    // 4096 of the layer below.
    let pairs = "\"tinystark_blake2s_compress_pairs_8\"";
    const BELOW: &str = "{\"role\": \"pairs\", \"dtype\": \"uint32\", \"size\": 4096}";
    const STATE: &str = "{\"role\": \"state\", \"dtype\": \"uint32\", \"size\": 2048}";
    let takes = "does not take what a hashing of 2^8 pairs takes";
    let cases: Vec<(&str, OfLine, &str)> = vec![
        (
            "pairs-of-half",
            Box::new(|line| line.replace(BELOW, &sized("pairs", 2048))),
            takes,
        ),
        (
            "pairs-of-columns",
            Box::new(|line| line.replace(BELOW, &sized("message_0", 4096))),
            takes,
        ),
        (
            "pairs-twice",
            Box::new(|line| line.replace(STATE, BELOW)),
            takes,
        ),
        (
            "pairs-and-more",
            Box::new(|line| line.replace(BELOW, &format!("{BELOW}, {}", sized("zeros", 256)))),
            takes,
        ),
        (
            "pairs-written-short",
            Box::new(|line| line.replace(&sized("output", 2048), &sized("output", 1024))),
            takes,
        ),
        (
            "pairs-of-a-layer",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 8, \"layer\": 0,")),
            "no hashing of 2^8 pairs",
        ),
        (
            "pairs-of-few",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 3,")),
            "no hashing of 2^3 pairs",
        ),
    ];
    for (name, edit, says) in cases {
        let dir = changed_device(
            name,
            |text| line_changed(&text, pairs, edit),
            untouched,
            false,
        );
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // Neither is a kernel of the CPU's pack: they read what is left on a
    // device.
    for (name, operation, says) in [
        ("cpu-lift", "lift", "no lift to"),
        ("cpu-pairs", "blake2s_compress_pairs", "no hashing of"),
    ] {
        let dir = changed_pack(
            name,
            |text| {
                line_changed(&text, "\"tinystark_scale_8\"", |line| {
                    line.replace(
                        "\"operation\": \"scale\"",
                        &format!("\"operation\": \"{operation}\""),
                    )
                })
            },
            same,
            false,
        );
        let refusal = common::refusal(&dir);
        assert!(
            refusal.contains(says) && refusal.contains("a device's"),
            "{name}: {refusal}"
        );
    }
}

#[test]
fn a_devices_neighbouring_rows_and_pick_are_refused_unless_they_are_what_they_say() {
    let test = "a_devices_neighbouring_rows_and_pick_are_refused_unless_they_are_what_they_say";
    if packs(test).is_none() {
        return;
    }
    let untouched = |images: Vec<u8>| images;
    fn sized(role: &str, size: usize) -> String {
        format!("{{\"role\": \"{role}\", \"dtype\": \"uint32\", \"size\": {size}}}")
    }
    // The rows one back of 2^8 rows: 256 values from 256, and a step.
    let neighbour = "\"tinystark_neighbour_8_back_1\"";
    let takes = "does not take what the neighbouring rows of 2^8 rows take";
    let none = "no neighbouring rows of 2^";
    let cases: Vec<(&str, OfLine, &str)> = vec![
        (
            "neighbour-by-no-step",
            Box::new(|line| line.replace("\"step\": -1, ", "")),
            none,
        ),
        (
            "neighbour-by-nothing",
            Box::new(|line| line.replace("\"step\": -1,", "\"step\": 0,")),
            none,
        ),
        (
            "neighbour-of-a-layer",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 8, \"layer\": 1,")),
            none,
        ),
        (
            "neighbour-of-few",
            Box::new(|line| line.replace("\"log_size\": 8,", "\"log_size\": 5,")),
            none,
        ),
        (
            "neighbour-of-half",
            Box::new(|line| line.replace(&sized("values", 256), &sized("values", 128))),
            takes,
        ),
        (
            "neighbour-written-short",
            Box::new(|line| line.replace(&sized("output", 256), &sized("output", 128))),
            takes,
        ),
        (
            "neighbour-of-two",
            Box::new(|line| {
                let values = sized("values", 256);
                line.replace(&values, &format!("{values}, {}", sized("twiddles", 256)))
            }),
            takes,
        ),
        (
            "neighbour-twice",
            Box::new(|line| {
                let again = line.replace("neighbour_8_back_1", "neighbour_8_back_1_again");
                format!("{line}\n{again}")
            }),
            "two kernels for the rows -1 on of 2^8 rows",
        ),
    ];
    for (name, edit, says) in cases {
        let dir = changed_device(
            name,
            |text| line_changed(&text, neighbour, edit),
            untouched,
            false,
        );
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }
    // A step is a neighbouring row's kernel's alone.
    let dir = changed_device(
        "a-fold-by-a-step",
        |text| {
            line_changed(&text, "\"tinystark_fold_line_8\"", |line| {
                line.replace("\"log_size\": 8,", "\"log_size\": 8, \"step\": 1,")
            })
        },
        untouched,
        false,
    );
    let refusal = refused(&dir);
    assert!(refusal.contains("no kernel that does"), "{refusal}");

    // The pick of sixteen words, each from a buffer of one.
    let pick = "\"tinystark_pick_0_of_16\"";
    let takes = "does not take what a pick of 16 words takes";
    let cases: Vec<(&str, OfLine, &str)> = vec![
        (
            "pick-of-fifteen",
            Box::new(|line| line.replace(&format!("{}, ", sized("word_3", 1)), "")),
            takes,
        ),
        (
            "pick-of-two-words-in-one",
            Box::new(|line| line.replace(&sized("word_3", 1), &sized("word_3", 2))),
            takes,
        ),
        (
            "pick-of-one-word-twice",
            Box::new(|line| line.replace(&sized("word_3", 1), &sized("word_4", 1))),
            takes,
        ),
        (
            "pick-written-short",
            Box::new(|line| line.replace(&sized("output", 16), &sized("output", 8))),
            takes,
        ),
        (
            "pick-of-rows",
            Box::new(|line| line.replace("\"log_size\": 0,", "\"log_size\": 4,")),
            "no pick of words of 2^4 rows",
        ),
        (
            "pick-of-a-layer",
            Box::new(|line| line.replace("\"log_size\": 0,", "\"log_size\": 0, \"layer\": 0,")),
            "no pick of words of 2^0 rows",
        ),
        (
            "pick-twice",
            Box::new(|line| {
                let again = line.replace("pick_0_of_16", "pick_0_of_16_again");
                format!("{line}\n{again}")
            }),
            "two kernels for the pick of 16 words",
        ),
    ];
    for (name, edit, says) in cases {
        let dir = changed_device(
            name,
            |text| line_changed(&text, pick, edit),
            untouched,
            false,
        );
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // Neither is a kernel of the CPU's pack.
    for (name, operation, says) in [
        ("cpu-neighbour", "neighbour", "no neighbouring rows of"),
        ("cpu-pick", "pick", "no pick of words of"),
    ] {
        let dir = changed_pack(
            name,
            |text| {
                line_changed(&text, "\"tinystark_scale_8\"", |line| {
                    line.replace(
                        "\"operation\": \"scale\"",
                        &format!("\"operation\": \"{operation}\""),
                    )
                })
            },
            same,
            false,
        );
        let refusal = common::refusal(&dir);
        assert!(
            refusal.contains(says) && refusal.contains("a device's"),
            "{name}: {refusal}"
        );
    }

    // A pack written before a device had them is a pack still: a table
    // that reads a neighbouring row is then the CPU's kernels' to do, and
    // a column is opened a value at a time.
    let structures = structures();
    let named = || {
        let each = structures.iter().take(3);
        each.map(|(name, values, base, secure)| (name.as_str(), *values, *base, *secure))
    };
    let without = device_without("without-neighbours", &["neighbour"]);
    assert!(without.device_constraints(named(), [0], 8, 9));
    assert!(!without.device_constraints(named(), [0, -1], 8, 9));
    let without = device_without("without-fractions", &["lookup_fractions"]);
    assert!(!without.device_fractions(1 << 12));
}

#[test]
fn a_device_is_named_by_one_of_two_names_and_its_pack_is_looked_for() {
    // These need no card: nothing of a card's is opened before they fail.
    let refused = |device: &str| match KernelPack::open_on(&repository_pack(), &build_dir(), device)
    {
        Ok(_) => panic!("opened on {device}"),
        Err(why) => why,
    };
    for device in ["cuda", "GPU", "WEBGPU", ""] {
        assert!(refused(device).contains("unknown device"), "{device}");
    }
    // The repository keeps no pack for a device: it is a machine's.
    assert!(refused(DEVICE).contains(DEVICE_DIRECTORY));
    // A device's number follows a colon, as tinygrad names devices, and
    // with none it is 0: the first card.
    assert_eq!(device_of("CPU"), Ok(("CPU", 0)));
    assert_eq!(device_of("CPU:0"), Ok(("CPU", 0)));
    assert_eq!(device_of(DEVICE), Ok((DEVICE, 0)));
    assert_eq!(device_of(&format!("{DEVICE}:0")), Ok((DEVICE, 0)));
    assert!(refused(&format!("{DEVICE}:0")).contains(DEVICE_DIRECTORY));
    // What follows the colon is a number in digits, and nothing else.
    for number in ["", "x", "-1", "+1", " 1", "1 ", "1:2", "0x1", "1.0"] {
        let device = format!("{DEVICE}:{number}");
        let why = refused(&device);
        assert!(
            why.contains("unknown device") && why.contains("digits"),
            "{why}"
        );
    }
    let why = refused(&format!("{DEVICE}:99999999999999999999999999"));
    assert!(
        why.contains("unknown device") && why.contains("that many"),
        "{why}"
    );
    assert!(refused(":0").contains("unknown device"));
    // The CPU has no number but 0, and neither has a Mac's GPU.
    let why = refused("CPU:1");
    assert!(
        why.contains("unknown device") && why.contains("takes no number"),
        "{why}"
    );
    if DEVICE == "CUDA" {
        // A card has: which cards a machine has is asked when one is
        // opened, and before that its pack is looked for.
        assert_eq!(device_of("CUDA:1"), Ok(("CUDA", 1)));
        assert_eq!(device_of("CUDA:07"), Ok(("CUDA", 7)));
        assert!(refused("CUDA:1").contains(DEVICE_DIRECTORY));
        // This prover's other device is not a Mac's GPU, by any number.
        assert!(refused("METAL:1").contains("unknown device"));
    } else {
        let why = refused("METAL:1");
        assert!(
            why.contains("unknown device") && why.contains("takes no number"),
            "{why}"
        );
        assert!(refused("CUDA:1").contains("unknown device"));
    }
    // What a pack calls the device, where it is and what its kernels are
    // compiled to are what the Python side writes: for a CUDA card these.
    let written = (DEVICE_DIRECTORY, DEVICE_LANGUAGE, DEVICE_IMAGE_FILE);
    if DEVICE == "CUDA" {
        assert_eq!(written, ("cuda", "PTX", "kernels.ptx"));
    } else {
        assert_eq!(DEVICE, "METAL");
        assert_eq!(written, ("metal", "MTLB", "kernels.mtlb"));
    }
    for cpu in ["CPU", "CPU:0"] {
        let pack = KernelPack::open_on(&repository_pack(), &build_dir(), cpu).unwrap();
        assert_eq!((pack.device(), pack.device_number()), (None, None));
    }
    // A record of the CPU's pack that says how it is launched, as a
    // device's does, is refused: a pack is for one device.
    let function = "\"function\": \"tinystark_scale_5\",";
    for (name, more) in [
        ("cpu-global", "\"global\": [1, 1, 1],"),
        ("cpu-local", "\"local\": [1, 1, 1],"),
        ("cpu-image", "\"image\": [0, 2],"),
    ] {
        let dir = changed_pack(
            name,
            |text| {
                assert!(text.contains(function));
                text.replacen(function, &format!("{function} {more}"), 1)
            },
            same,
            false,
        );
        let refusal = match KernelPack::open(&dir, &build_dir()) {
            Ok(_) => panic!("{name} was opened"),
            Err(why) => why,
        };
        assert!(
            refusal.contains("as a device's kernel is"),
            "{name}: {refusal}"
        );
    }
    // And one that says what card it was compiled for, or what version of
    // a device's language its kernels are.
    for (name, more) in [
        ("cpu-arch", "\"arch\": \"sm_80\""),
        ("cpu-language-version", "\"language_version\": \"metal4.0\""),
    ] {
        let dir = changed_pack(
            name,
            |text| {
                text.replacen(
                    "\"language\": \"C\",",
                    &format!("\"language\": \"C\", {more},"),
                    1,
                )
            },
            same,
            false,
        );
        match KernelPack::open(&dir, &build_dir()) {
            Ok(_) => panic!("{name} was opened"),
            Err(why) => assert!(why.contains("the pack a prover opens first is C"), "{why}"),
        }
    }
}

/// The least of three timings of `work`, in milliseconds.
fn best(mut work: impl FnMut()) -> f64 {
    (0..3)
        .map(|_| {
            let start = std::time::Instant::now();
            work();
            start.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// Each operation on the device and on the CPU's kernels, at the sizes a
/// proof has. Not a test of anything: it prints, for the report.
///
/// ```text
/// TINYSTARK_DEVICE=CUDA TINYSTARK_DEVICE_PACK=<dir>/cuda cargo test --release \
///     --features tinygrad-backend --test kernels_device -- --ignored --nocapture
/// ```
#[test]
#[ignore = "timings, for a machine with a card"]
fn a_devices_kernels_timed_against_the_cpus() {
    let Some((device, cpu)) = packs("a_devices_kernels_timed_against_the_cpus") else {
        return;
    };
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut rng = Lcg(87);
    println!("milliseconds, the least of three; {threads} threads; rows as a power of two");
    println!(
        "{:34} {:>4} {:>9} {:>9} {:>9} {:>9} {:>8} {:>8}",
        "", "rows", "CPU", "device", "sending", "fetching", "MB sent", "fetched"
    );
    let both = |what: &str, log_rows: u32, run: &mut dyn FnMut(&KernelPack)| {
        let on_cpu = best(|| run(&cpu));
        // Once more on the device first: its kernels are compiled for the
        // card the first time they are launched.
        run(&device);
        let (seconds, traffic) = (device.device_seconds(), device.device_traffic());
        let on_device = best(|| run(&device));
        let (after, moved) = (device.device_seconds(), device.device_traffic());
        // Of three runs, a run's share.
        let each = |from: f64, to: f64| (to - from) * 1e3 / 3.0;
        let megabytes = |from: u64, to: u64| (to - from) as f64 / 3e6;
        println!(
            "{what:34} {log_rows:>4} {on_cpu:9.2} {on_device:9.2} {:9.2} {:9.2} {:8.1} {:8.1}",
            each(seconds.0, after.0),
            each(seconds.1, after.1),
            megabytes(traffic.1, moved.1),
            megabytes(traffic.2, moved.2),
        );
    };
    for log_rows in [12u32, 16, 18, 20, 22] {
        let rows = 1usize << log_rows;
        let values = four(&mut rng, 2 * rows);
        let twiddles: Vec<u32> = rng.column(rows).iter().map(|t| 2 * t).collect();
        let mut out = unwritten(rows);
        both("fold a line", log_rows, &mut |pack| {
            pack.fold(
                Fold::Line,
                refs(&values),
                &twiddles,
                [1, 2, 3, 4],
                muts(&mut out),
                threads,
            )
            .unwrap();
        });
        let held: Vec<Vec<u32>> = (0..64).map(|_| column(&mut rng, rows)).collect();
        let columns: Vec<&[u32]> = held.iter().map(Vec::as_slice).collect();
        let coefficients = vec![[5u32, 6, 7, 8]; columns.len()];
        both("numerators of 64 columns", log_rows, &mut |pack| {
            pack.accumulate_numerators(&columns, &coefficients, [0; 4], muts(&mut out), threads)
                .unwrap();
        });
        let numerators: Vec<Four> = (0..3).map(|_| four(&mut rng, rows)).collect();
        let terms: Vec<QuotientTerm<'_>> = numerators
            .iter()
            .map(|numerators| QuotientTerm {
                numerators: refs(numerators),
                constants: [9; QUOTIENT_CONSTANTS],
            })
            .collect();
        both("quotients of 3 points", log_rows, &mut |pack| {
            pack.combine_quotients(&terms, &held[0], &held[1], muts(&mut out), threads)
                .unwrap();
        });
        let elements = [11u32; LOOKUP_ELEMENTS];
        let entries: Vec<LookupEntry<'_>> = (0..2)
            .map(|entry| LookupEntry {
                multiplicity: Multiplicity::Column(&held[entry]),
                values: (0..4)
                    .map(|k| LookupValue::Column(&held[2 + 4 * entry + k]))
                    .collect(),
            })
            .collect();
        both("fractions of 2 entries", log_rows, &mut |pack| {
            pack.lookup_fractions(&entries, &elements, None, muts(&mut out), threads)
                .unwrap();
        });
        both("leaves of 64 columns", log_rows, &mut |pack| {
            pack.blake2s_leaves(&columns, log_rows, threads).unwrap();
        });
        let hashes = cpu
            .blake2s_leaves(&columns[..1], log_rows, threads)
            .unwrap();
        both("a layer of a tree", log_rows - 1, &mut |pack| {
            pack.blake2s_next_layer(&hashes, threads).unwrap();
        });
        let twiddles = line(&mut rng, log_rows);
        let domain = line(&mut rng, log_rows + 2);
        let mut made = vec![vec![0u32; rows]; 16];
        // The device takes the first column of a call and the CPU's threads
        // the others, as they come to them. A column to a call is the card
        // alone; all in one call is the card as one more worker.
        for (what, alone) in [
            ("interpolate 16, the card alone", true),
            ("interpolate 16, with the CPU", false),
        ] {
            both(what, log_rows, &mut |pack| {
                let count = if alone && pack.device().is_some() {
                    1
                } else {
                    16
                };
                let mut work: Vec<Vec<u32>> = held[..16].to_vec();
                let mut columns: Vec<Interpolation<'_>> = work
                    .iter_mut()
                    .zip(&mut made)
                    .map(|(values, coefficients)| Interpolation {
                        values,
                        coefficients,
                        line: twiddles.iter().map(Vec::as_slice).collect(),
                        inverse_size: 3,
                    })
                    .collect();
                for columns in columns.chunks_mut(count) {
                    pack.interpolate_columns(columns, threads).unwrap();
                }
            });
        }
        if log_rows <= 20 {
            let mut onto = vec![vec![0u32; 4 * rows]; 16];
            for (what, alone) in [
                ("evaluate 16 on 4x, the card alone", true),
                ("evaluate 16 on 4x, with the CPU", false),
            ] {
                both(what, log_rows, &mut |pack| {
                    let count = if alone && pack.device().is_some() {
                        1
                    } else {
                        16
                    };
                    let mut columns: Vec<Evaluation<'_>> = held[..16]
                        .iter()
                        .zip(&mut onto)
                        .map(|(coefficients, evaluations)| Evaluation {
                            coefficients,
                            evaluations,
                            line: domain.iter().map(Vec::as_slice).collect(),
                        })
                        .collect();
                    for columns in columns.chunks_mut(count) {
                        pack.evaluate_columns(columns, threads).unwrap();
                    }
                });
            }
        }
    }
}
