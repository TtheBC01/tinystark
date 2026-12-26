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
//! **They need a card and a pack for it**, and continuous integration has
//! neither. With no device named in the environment each test says so and
//! passes:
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
    Constraint, ConstraintValue, Evaluation, Fold, Interpolation, KernelPack, LookupEntry,
    LookupValue, Multiplicity, QuotientTerm, DEVICE_PACK_VARIABLE, DEVICE_VARIABLE,
    LOOKUP_ELEMENTS, QUOTIENT_CONSTANTS,
};

type Four = [Vec<u32>; 4];

/// The pack with a device's kernels and the pack without, or nothing where
/// the environment names no device.
fn packs(test: &str) -> Option<(KernelPack, KernelPack)> {
    match std::env::var(DEVICE_VARIABLE) {
        Ok(device) if !device.trim().is_empty() && device != "CPU" => {
            let on_device = pack();
            assert_eq!(on_device.device(), Some(device.as_str()));
            Some((on_device, cpu_pack()))
        }
        _ => {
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
        .attach_device(std::path::Path::new("/nonexistent"))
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

/// The twiddles of a domain of `2^log_size` points, in their form: a slice
/// for each layer from 1 up, halving, each value doubled.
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
}

#[test]
fn what_a_device_is_sent_and_gives_back_is_counted() {
    let Some((device, _)) = packs("what_a_device_is_sent_and_gives_back_is_counted") else {
        return;
    };
    let mut rng = Lcg(86);
    let rows = 1usize << 16;
    let values = four(&mut rng, 2 * rows);
    let twiddles: Vec<u32> = rng.column(rows).iter().map(|t| 2 * t).collect();
    let mut folded = unwritten(rows);
    let before = device.device_traffic();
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
    // Other tests of this process use the card too: at least this much.
    assert!(after.0 > before.0);
    assert!(after.1 - before.1 >= 4 * (4 * 2 * rows + rows + 4) as u64);
    assert!(after.2 - before.2 >= 4 * (4 * rows) as u64);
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
    mixed.attach_device(&lacking).unwrap();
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

// ---------------------------------------------------------------------------
// What is refused
// ---------------------------------------------------------------------------

/// The device's pack these tests are run with.
fn device_pack() -> PathBuf {
    match std::env::var(DEVICE_PACK_VARIABLE) {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => repository_pack().join("cuda"),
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
    let old = std::fs::read(device_pack().join("kernels.ptx")).unwrap();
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
    std::fs::write(dir.join("kernels.ptx"), new).unwrap();
    std::fs::write(dir.join("kernels.json"), manifest(text)).unwrap();
    dir
}

/// What attaching the device's pack in `dir` is refused with.
fn refused(dir: &Path) -> String {
    match cpu_pack().attach_device(dir) {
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
    let replaced = |old: &'static str, new: &'static str| {
        move |text: String| {
            assert!(text.contains(old), "{old:?} is not in the manifest");
            text.replacen(old, new, 1)
        }
    };
    // What the manifest's head says.
    let cases: Vec<(&str, OfText, &str)> = vec![
        (
            "format",
            Box::new(replaced("tinystark-kernels/4", "tinystark-kernels/3")),
            "is of format",
        ),
        (
            "device",
            Box::new(replaced("\"device\": \"CUDA\"", "\"device\": \"METAL\"")),
            "the devices this prover has beyond the CPU are CUDA cards",
        ),
        (
            "cpu",
            Box::new(replaced("\"device\": \"CUDA\"", "\"device\": \"CPU\"")),
            "the devices this prover has beyond the CPU are CUDA cards",
        ),
        (
            "language",
            Box::new(replaced("\"language\": \"PTX\"", "\"language\": \"C\"")),
            "whose kernels are PTX",
        ),
        (
            "no-arch",
            Box::new(|text: String| {
                let arch = text
                    .lines()
                    .find(|line| line.contains("\"arch\""))
                    .unwrap()
                    .to_owned();
                text.replacen(&(arch + "\n"), "", 1)
            }),
            "does not say what card",
        ),
        (
            "arch",
            Box::new(|text: String| {
                line_changed(&text, "\"arch\"", |_| " \"arch\": \"sm_999\",".into())
            }),
            "compute capability 999",
        ),
        (
            "arch-name",
            Box::new(|text: String| {
                line_changed(&text, "\"arch\"", |_| " \"arch\": \"x86\",".into())
            }),
            "does not say what card",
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
                "\"language\": \"PTX\",",
                "\"language\": \"PTX\", \"note\": 1,",
            )),
            "unknown field",
        ),
    ];
    for (name, manifest, says) in cases {
        let dir = changed_device(name, manifest, untouched, false);
        let refusal = refused(&dir);
        assert!(refusal.contains(says), "{name}: {refusal}");
    }

    // What a kernel's record says of its image and its launch.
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
                // One byte fewer: the image's last is then not the zero.
                let image = field(line, "\"image\"");
                let length: usize = image[image.rfind(' ').unwrap() + 1..image.len() - 1]
                    .parse()
                    .unwrap();
                let cut = image.replace(&format!(" {length}]"), &format!(" {}]", length - 1));
                line.replace(&image, &cut)
            }),
            "ends with a zero byte",
        ),
        (
            "image-two",
            Box::new(|line| {
                // And one byte more: it is two images.
                let image = field(line, "\"image\"");
                let length: usize = image[image.rfind(' ').unwrap() + 1..image.len() - 1]
                    .parse()
                    .unwrap();
                let more = image.replace(&format!(" {length}]"), &format!(" {}]", length + 1));
                line.replace(&image, &more)
            }),
            "ends with a zero byte",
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
            "a card does not launch",
        ),
        (
            "no-threads",
            Box::new(|line| line.replace(&field(line, "\"local\""), "\"local\": [1, 0, 1]")),
            "a card does not launch",
        ),
        (
            "threads",
            Box::new(|line| line.replace(&field(line, "\"local\""), "\"local\": [64, 32, 1]")),
            "a card does not launch",
        ),
        (
            "groups",
            Box::new(|line| line.replace(&field(line, "\"global\""), "\"global\": [1, 65536, 1]")),
            "a card does not launch",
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
fn a_device_is_named_by_one_of_two_names_and_its_pack_is_looked_for() {
    // These need no card: nothing of a card's is opened before they fail.
    let refused = |device: &str| match KernelPack::open_on(&repository_pack(), &build_dir(), device)
    {
        Ok(_) => panic!("opened on {device}"),
        Err(why) => why,
    };
    for device in ["cuda", "GPU", "METAL", ""] {
        assert!(refused(device).contains("unknown device"), "{device}");
    }
    // The repository keeps no pack for a card: it is a machine's.
    assert!(refused("CUDA").contains("cuda"));
    assert_eq!(
        KernelPack::open_on(&repository_pack(), &build_dir(), "CPU")
            .unwrap()
            .device(),
        None
    );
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
    // And one that says what card it was compiled for.
    let dir = changed_pack(
        "cpu-arch",
        |text| {
            text.replacen(
                "\"language\": \"C\",",
                "\"language\": \"C\", \"arch\": \"sm_80\",",
                1,
            )
        },
        same,
        false,
    );
    assert!(KernelPack::open(&dir, &build_dir()).is_err());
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
///     --features tinygrad-backend --test kernels_cuda -- --ignored --nocapture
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
