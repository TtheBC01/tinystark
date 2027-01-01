//! Several proofs at once, each in a process of its own on a device of its
//! own (`docs/MULTI_GPU.md`).
//!
//! A chain's segments are proved without one another, and so are a model's
//! runs. Where the environment names several devices, as
//! `TINYSTARK_DEVICE=CUDA:0,CUDA:1`, the `prove` command opens no device
//! itself. It starts one process of this program for each proof, gives each
//! one device of the list, and gives the next proof to whichever device
//! comes free. What a process proves, and the bytes of its proof, are what
//! the command makes in turn with one device named.
//!
//! - **A device named twice is two proofs at once on it.** Each process on
//!   a shared card is told how many share it, [`SHARERS_VARIABLE`], and
//!   lets its columns take that part of the card.
//! - **The processes divide the threads.** Each is given an equal part of
//!   the machine's, [`THREADS_VARIABLE`], unless the user has said how many
//!   a process takes. Two proofs at once, each with every thread, were
//!   slower on the machine this was measured on than two with half each.
//! - **A process that fails stops the handing out.** The proofs that are
//!   being made are finished, no other is started, and the caller is told
//!   which failed and which were never started.
//!
//! Nothing here computes anything of a proof.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;

use crate::air::{column_log_sizes, size, TableSpec};
use crate::backend::BackendChoice;

/// The environment variable that names the device to compute on, for a
/// process that was not told another way: see `kernels::DEVICE_VARIABLE`,
/// which is this one. A list of names with commas between them is the
/// devices that proofs are handed out to: [`slots`].
pub const DEVICE_VARIABLE: &str = "TINYSTARK_DEVICE";
/// The environment variable by which a process is told how many processes
/// share its device, itself among them, when there are more than one. Its
/// columns then take that part of the device's memory and no more. It is
/// set by the process that hands the proofs out, and is not a setting of a
/// user's: `TINYSTARK_DEVICE_MEMORY` is, and where that is set it is what
/// a process goes by.
pub const SHARERS_VARIABLE: &str = "TINYSTARK_DEVICE_SHARERS";
/// The environment variable by which a process is told how many threads to
/// compute on: the proof library's pool reads it, and so does this prover.
pub const THREADS_VARIABLE: &str = "RAYON_NUM_THREADS";
/// The flag of `prove` that proves against a commitment the model's files
/// do not match, which a process is given when the command was.
pub const MISMATCH_FLAG: &str = "--allow-commitment-mismatch";

const CPU: &str = "CPU";

/// One place of the list of devices: a device by the name it was given,
/// and how many places of the list are that device's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub name: String,
    pub sharers: usize,
}

/// Whether what [`DEVICE_VARIABLE`] says is a list of devices, and not one
/// device's name: a list has a comma.
pub fn is_list(named: &str) -> bool {
    named.contains(',')
}

/// The places of a list of devices, in the order given: `CUDA:0,CUDA:1`
/// is two cards, and `CUDA:0,CUDA:0` one card twice. Each name is a
/// device's as `kernels::device_of` reads it, on the tinygrad backend; on
/// the SIMD backend, which computes on the CPU, each is `CPU`.
///
/// Refused: a name that is empty, which a comma at either end or two
/// together make, and a name that is no device's on this backend.
pub fn slots(list: &str, backend: BackendChoice) -> Result<Vec<Slot>, String> {
    let mut devices = Vec::new();
    for name in list.split(',') {
        if name.is_empty() {
            return Err(format!(
                "{list:?} has a comma with no device's name on one side of it"
            ));
        }
        devices.push((name, device_of(name, backend)?));
    }
    let sharers = |device: &(&str, usize)| match device.0 {
        // The processor is not a card to be divided: each process has its
        // own memory.
        CPU => 1,
        _ => devices.iter().filter(|(_, other)| other == device).count(),
    };
    Ok(devices
        .iter()
        .map(|(name, device)| Slot {
            name: (*name).to_owned(),
            sharers: sharers(device),
        })
        .collect())
}

/// What a name of a list is, and which of the machine's: two names are one
/// device when these are the same.
fn device_of(name: &str, backend: BackendChoice) -> Result<(&'static str, usize), String> {
    match backend {
        #[cfg(feature = "tinygrad-backend")]
        BackendChoice::Tinygrad => crate::kernels::device_of(name),
        BackendChoice::Simd => match name {
            "CPU" | "CPU:0" => Ok((CPU, 0)),
            _ => Err(format!(
                "unknown device {name:?}: the SIMD backend computes on the CPU, and a list for \
                 it is of that name alone, as \"CPU,CPU\". Another device is the tinygrad \
                 backend's"
            )),
        },
    }
}

/// How large the proof of a model with these tables is, for
/// [`largest_first`]: the rows of its tallest column, as a power of two,
/// and the cells it commits to in all its trees. Both are its
/// commitment's to say, and nothing of the model is read.
pub fn proof_size(tables: &[TableSpec]) -> (u32, u64) {
    let tallest = column_log_sizes(tables).iter().flatten().copied().max();
    (tallest.unwrap_or(0), size(tables).cells.iter().sum())
}

/// The order to hand proofs out in, largest first, so that the long ones
/// are begun early and the short fill in behind them. `sizes` says of each
/// proof how many rows its tallest column has, as a power of two, and how
/// many cells it commits to in all.
///
/// The tallest column comes first. A proof's time follows its cells among
/// proofs of one height, and not across heights: of SmolLM2's ten segments
/// the one that ends in the argmax commits to the fewest cells, has the
/// tallest columns, and takes the longest. Of two of one height, the one
/// with more cells is first; of two alike, the earlier.
pub fn largest_first(sizes: &[(u32, u64)]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    // A sort that keeps the order of equals.
    order.sort_by_key(|&index| std::cmp::Reverse(sizes[index]));
    order
}

/// What became of one unit of work: the place it was done in and how it
/// ended, or nothing where it was never started.
pub type Outcome = Option<(usize, Result<(), String>)>;

struct State {
    waiting: VecDeque<usize>,
    stopped: bool,
    outcomes: Vec<Outcome>,
}

/// Does `units` pieces of work, numbered from 0, in `slots` places at once:
/// `work(unit, slot)` is called once for each unit, and no place has two
/// at a time.
///
/// The units are taken in their order. The first goes to the first place,
/// the second to the second, and so on for as many as there are places;
/// after that, whichever place comes free takes the next. So with fewer
/// units than places, the places used are the first ones.
///
/// When a unit fails, no unit is started after it is known. Those being
/// done are finished. What is returned says, for each unit, where it was
/// done and how it ended, or nothing for one that was never started.
pub fn hand_out<W>(units: usize, slots: usize, work: W) -> Vec<Outcome>
where
    W: Fn(usize, usize) -> Result<(), String> + Sync,
{
    let first = slots.min(units);
    let state = Mutex::new(State {
        waiting: (first..units).collect(),
        stopped: false,
        outcomes: vec![None; units],
    });
    std::thread::scope(|scope| {
        let (state, work) = (&state, &work);
        for slot in 0..first {
            scope.spawn(move || {
                let mut unit = Some(slot);
                while let Some(now) = unit {
                    let result = work(now, slot);
                    // Written and asked under one lock: a unit is not
                    // started once a failure is written.
                    let mut state = state.lock().unwrap_or_else(|held| held.into_inner());
                    state.stopped |= result.is_err();
                    state.outcomes[now] = Some((slot, result));
                    unit = match state.stopped {
                        true => None,
                        false => state.waiting.pop_front(),
                    };
                }
            });
        }
    });
    state
        .into_inner()
        .unwrap_or_else(|held| held.into_inner())
        .outcomes
}

/// What the threads are divided from: what the user has said of how many a
/// process takes, by [`THREADS_VARIABLE`], and how many the machine has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Threads {
    pub said: Option<String>,
    pub available: usize,
}

impl Threads {
    /// Those of this process's environment and this machine.
    pub fn here() -> Self {
        Self {
            said: std::env::var(THREADS_VARIABLE).ok(),
            available: std::thread::available_parallelism().map_or(1, usize::from),
        }
    }

    /// How many threads each of `places` processes at work at once is
    /// given: an equal part of the machine's, and one at least. Nothing
    /// where the user has said how many a process takes, which each then
    /// goes by as it finds it.
    pub fn each(&self, places: usize) -> Option<usize> {
        match self.said.as_deref().map(str::trim) {
            Some(said) if !said.is_empty() => None,
            _ => Some((self.available / places.max(1)).max(1)),
        }
    }
}

/// One proof to hand out: what it is called in what is printed, the
/// model's directory, and the runs to prove it on.
pub type Unit = (String, PathBuf, Vec<PathBuf>);

/// Proves each of `units` in a process of `program`, which is this one, on
/// one of `slots`, as many at once as there are places, the units in the
/// order given. `run` runs a process's command to its end, which is
/// [`run`] but for a test, and `said` is told of each unit that is proved,
/// and the device it was proved on.
///
/// The processes at work at once divide the threads: as many as there are
/// places, or units where those are fewer. When one fails the others being
/// made are finished and no other is started; the error says each that
/// failed, the device it was on and its own words, and how many were never
/// started.
pub fn prove_each(
    program: &Path,
    units: &[Unit],
    slots: &[Slot],
    allow_mismatch: bool,
    threads: &Threads,
    run: impl Fn(&mut Command) -> Result<(), String> + Sync,
    said: impl Fn(&str, &str) + Sync,
) -> Result<(), String> {
    let each = threads.each(slots.len().min(units.len()));
    let outcomes = hand_out(units.len(), slots.len(), |unit, slot| {
        let (name, model_dir, run_dirs) = &units[unit];
        let slot = &slots[slot];
        run(&mut child(
            program,
            model_dir,
            run_dirs,
            allow_mismatch,
            slot,
            each,
        ))?;
        said(name, &slot.name);
        Ok(())
    });
    let failed: Vec<String> = outcomes
        .iter()
        .zip(units)
        .filter_map(|(outcome, (name, ..))| match outcome {
            Some((slot, Err(why))) => Some(format!("{name}, on {}: {why}", slots[*slot].name)),
            _ => None,
        })
        .collect();
    if failed.is_empty() {
        return Ok(());
    }
    let left = outcomes.iter().filter(|outcome| outcome.is_none()).count();
    let unstarted = match left {
        0 => String::new(),
        _ => format!("\n{left} more not started"),
    };
    Err(failed.join("\n") + &unstarted)
}

/// The command that proves the model in `model_dir` on each of `run_dirs`
/// in a process of its own, on the device of `slot`: this program's own
/// `prove`, given one device's name, which it then does itself. With
/// `threads`, it is told to compute on that many.
pub fn child(
    program: &Path,
    model_dir: &Path,
    run_dirs: &[PathBuf],
    allow_mismatch: bool,
    slot: &Slot,
    threads: Option<usize>,
) -> Command {
    let mut command = Command::new(program);
    command.arg("prove").arg(model_dir).args(run_dirs);
    if allow_mismatch {
        command.arg(MISMATCH_FLAG);
    }
    command.env(DEVICE_VARIABLE, &slot.name);
    // What this process was told of its own device is not its children's.
    command.env_remove(SHARERS_VARIABLE);
    if slot.sharers > 1 {
        command.env(SHARERS_VARIABLE, slot.sharers.to_string());
    }
    if let Some(threads) = threads {
        command.env(THREADS_VARIABLE, threads.to_string());
    }
    command.stdin(Stdio::null());
    command
}

/// Runs `command` to its end, keeping what it prints apart from what any
/// other prints. A process that ends without success is an error, in its
/// own words.
pub fn run(command: &mut Command) -> Result<(), String> {
    let output = command
        .output()
        .map_err(|why| format!("the process for it could not be started: {why}"))?;
    if output.status.success() {
        return Ok(());
    }
    let said = String::from_utf8_lossy(&output.stderr);
    let said = said.trim();
    // The program's own name is before what it says: once is enough.
    let said = said.strip_prefix("tinystark-prover: ").unwrap_or(said);
    Err(match said.is_empty() {
        true => format!("its process ended without a word ({})", output.status),
        false => said.to_owned(),
    })
}

/// How many processes share this process's device, as [`SHARERS_VARIABLE`]
/// says it: one where it says nothing.
///
/// Refused: what is not a number, and none.
pub fn sharers_of(said: Option<&str>) -> Result<usize, String> {
    match said.map(str::trim) {
        None | Some("") => Ok(1),
        Some(count) => match count.parse::<usize>() {
            Ok(sharers) if sharers >= 1 => Ok(sharers),
            _ => Err(format!(
                "{SHARERS_VARIABLE} is {count:?}: it is how many processes share a device, one \
                 or more"
            )),
        },
    }
}

/// [`sharers_of`] what the environment says.
pub fn sharers() -> Result<usize, String> {
    sharers_of(std::env::var(SHARERS_VARIABLE).ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    /// What was done where, and the most that was being done at once in
    /// all places and in any one.
    fn record(
        units: usize,
        slots: usize,
        fails: &[usize],
    ) -> (Vec<Outcome>, Vec<(usize, usize)>, usize, usize) {
        let calls = Mutex::new(Vec::new());
        let (running, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let in_slot: Vec<AtomicUsize> = (0..slots).map(|_| AtomicUsize::new(0)).collect();
        let most_in_slot = AtomicUsize::new(0);
        let outcomes = hand_out(units, slots, |unit, slot| {
            most.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            most_in_slot.fetch_max(
                in_slot[slot].fetch_add(1, Ordering::SeqCst) + 1,
                Ordering::SeqCst,
            );
            calls.lock().unwrap().push((unit, slot));
            // The first unit of each place waits for the others', so that
            // the places are all seen at work at once; a unit after those
            // takes a little time, of its own length.
            let first = slots.min(units);
            let since = std::time::Instant::now();
            while unit < first
                && most.load(Ordering::SeqCst) < first
                && since.elapsed() < Duration::from_secs(20)
            {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(1 + (unit as u64 * 7) % 5));
            in_slot[slot].fetch_sub(1, Ordering::SeqCst);
            running.fetch_sub(1, Ordering::SeqCst);
            match fails.contains(&unit) {
                true => Err(format!("unit {unit} failed")),
                false => Ok(()),
            }
        });
        (
            outcomes,
            calls.into_inner().unwrap(),
            most.into_inner(),
            most_in_slot.into_inner(),
        )
    }

    #[test]
    fn every_unit_is_done_once_and_no_place_has_two_at_a_time() {
        // More units than places, as many, fewer, one place, and none of
        // either.
        for (units, slots) in [
            (10, 3),
            (7, 2),
            (4, 4),
            (2, 5),
            (1, 3),
            (5, 1),
            (0, 3),
            (3, 0),
        ] {
            let (outcomes, mut calls, most, most_in_slot) = record(units, slots, &[]);
            assert_eq!(outcomes.len(), units);
            if slots == 0 {
                // With no place nothing is done, and nothing is said to be.
                assert!(calls.is_empty() && outcomes.iter().all(Option::is_none));
                continue;
            }
            // Each unit once, each in the place its outcome names.
            for (unit, outcome) in outcomes.iter().enumerate() {
                let (slot, result) = outcome.as_ref().expect("done");
                assert_eq!(result, &Ok(()));
                assert_eq!(
                    calls.iter().filter(|call| **call == (unit, *slot)).count(),
                    1
                );
            }
            assert_eq!(calls.len(), units, "{units} units in {slots} places");
            // The first units go to the first places, one each.
            for (unit, outcome) in outcomes.iter().enumerate().take(slots) {
                assert_eq!(outcome.as_ref().unwrap().0, unit);
            }
            calls.sort();
            assert!(calls.iter().all(|&(_, slot)| slot < slots.min(units)));
            // As many at once as there are places with something to do, and
            // never two in one place.
            assert_eq!(most, slots.min(units), "{units} units in {slots} places");
            assert_eq!(most_in_slot, usize::from(units > 0));
        }
    }

    #[test]
    fn a_failure_stops_the_handing_out_and_what_is_running_is_finished() {
        // Two places and many units. The first unit fails while the second
        // is being done; the second is finished, and no other is started.
        let failed = AtomicBool::new(false);
        let started = AtomicUsize::new(0);
        // Each waits for the other, and not for ever: handed out wrongly,
        // this is a test that fails and not one that never ends.
        let wait = |ready: &dyn Fn() -> bool| {
            let since = std::time::Instant::now();
            while !ready() {
                assert!(since.elapsed() < Duration::from_secs(20), "waited too long");
                std::thread::yield_now();
            }
        };
        let outcomes = hand_out(40, 2, |unit, _| {
            started.fetch_add(1, Ordering::SeqCst);
            match unit {
                0 => {
                    // Not before the other place is at work.
                    wait(&|| started.load(Ordering::SeqCst) >= 2);
                    failed.store(true, Ordering::SeqCst);
                    Err("the first failed".to_owned())
                }
                1 => {
                    wait(&|| failed.load(Ordering::SeqCst));
                    // The failure is written in less time than this.
                    std::thread::sleep(Duration::from_millis(300));
                    Ok(())
                }
                _ => Ok(()),
            }
        });
        assert_eq!(outcomes[0], Some((0, Err("the first failed".to_owned()))));
        assert_eq!(outcomes[1], Some((1, Ok(()))));
        assert!(outcomes[2..].iter().all(Option::is_none), "{outcomes:?}");
        assert_eq!(started.into_inner(), 2);
        // A failure of the last unit stops nothing that was to be done.
        let (outcomes, calls, ..) = record(6, 1, &[5]);
        assert_eq!(calls.len(), 6);
        assert!(outcomes[..5]
            .iter()
            .all(|outcome| outcome == &Some((0, Ok(())))));
        assert_eq!(outcomes[5], Some((0, Err("unit 5 failed".to_owned()))));
        // And in one place, what comes after a failure is not started.
        let (outcomes, calls, ..) = record(6, 1, &[2]);
        assert_eq!(calls, [(0, 0), (1, 0), (2, 0)]);
        assert!(outcomes[3..].iter().all(Option::is_none));
    }

    #[test]
    fn the_largest_is_first_by_its_tallest_column_and_then_by_its_cells() {
        assert_eq!(largest_first(&[]), [] as [usize; 0]);
        assert_eq!(largest_first(&[(9, 100)]), [0]);
        // Among proofs of one height, by their cells.
        assert_eq!(largest_first(&[(19, 5), (19, 9), (19, 7)]), [1, 2, 0]);
        // The tallest first, however few its cells.
        assert_eq!(
            largest_first(&[(22, 955), (19, 656), (18, 742), (23, 348)]),
            [3, 0, 1, 2]
        );
        // Of two alike, the earlier.
        assert_eq!(
            largest_first(&[(19, 7), (20, 1), (19, 7), (20, 1)]),
            [1, 3, 0, 2]
        );
        // SmolLM2's ten segments, by their tallest column and their
        // millions of cells: the argmax, the embedding, and the blocks.
        let smollm2 = [
            (22, 955),
            (19, 656),
            (18, 742),
            (19, 670),
            (19, 649),
            (19, 648),
            (19, 681),
            (19, 639),
            (18, 462),
            (23, 348),
        ];
        assert_eq!(largest_first(&smollm2), [9, 0, 6, 3, 1, 4, 5, 7, 2, 8]);
    }

    #[test]
    fn a_proofs_size_is_its_tallest_column_and_all_its_cells() {
        use crate::model::Matmul;
        // A dense layer's tables, with an input of so many rows: the
        // tables `air.rs` counts by hand.
        let layer = |log_size| {
            vec![
                TableSpec::Input { log_size },
                TableSpec::MatmulCheck {
                    ops: vec![0],
                    log_size: 4,
                    c_out: 9,
                    positions: 1,
                    w_cols: 9,
                    x_cols: 1,
                    by_position: false,
                },
                TableSpec::Rescale {
                    ops: vec![0],
                    log_size: 4,
                    shift: 7,
                    q_bits: 12,
                    matmul: Matmul::Check,
                    bits: 8,
                },
                TableSpec::Activation { id: 0, bits: 8 },
                TableSpec::Range {},
            ]
        };
        // The tallest column is the tallest table's, whichever that is: a
        // tall input's, or else a table's whose height is its own, which a
        // small input does not change.
        let small = proof_size(&layer(4));
        assert_eq!(proof_size(&layer(20)).0, 20);
        assert_eq!(proof_size(&layer(19)).0, 19);
        assert_eq!(proof_size(&layer(5)).0, small.0);
        assert!((4..19).contains(&small.0), "{small:?}");
        // The cells are those of every tree, and a taller table is more of
        // them.
        let trees = size(&layer(4)).cells;
        assert!(trees.iter().all(|&cells| cells > 0), "{trees:?}");
        assert_eq!(small.1, trees.iter().sum::<u64>());
        assert!(proof_size(&layer(5)).1 > small.1);
    }

    #[test]
    fn a_list_of_devices_is_names_with_commas_and_says_who_shares() {
        let simd = BackendChoice::Simd;
        let names = |slots: &[Slot]| -> Vec<(String, usize)> {
            slots
                .iter()
                .map(|slot| (slot.name.clone(), slot.sharers))
                .collect()
        };
        assert!(is_list("CPU,CPU") && is_list(",") && !is_list("CPU") && !is_list(""));
        // The processor's places share nothing, however many they are, and
        // a name is kept as it was given.
        assert_eq!(
            names(&slots("CPU,CPU:0,CPU", simd).unwrap()),
            [("CPU".into(), 1), ("CPU:0".into(), 1), ("CPU".into(), 1)]
        );
        assert_eq!(names(&slots("CPU", simd).unwrap()), [("CPU".into(), 1)]);
        // A comma with nothing on one side of it.
        for list in [",", "CPU,", ",CPU", "CPU,,CPU", ""] {
            let why = slots(list, simd).unwrap_err();
            assert!(why.contains("no device's name"), "{list:?}: {why}");
        }
        // On the SIMD backend a device is the CPU, and a name is exact.
        for list in [
            "CPU,CUDA",
            "CUDA:0,CUDA:1",
            "CPU,CPU:1",
            "CPU, CPU",
            "CPU,cpu",
            "CPU,GPU",
        ] {
            let why = slots(list, simd).unwrap_err();
            assert!(why.contains("unknown device"), "{list:?}: {why}");
            assert!(why.contains("SIMD backend"), "{list:?}: {why}");
        }
    }

    #[cfg(feature = "tinygrad-backend")]
    #[test]
    fn on_the_tinygrad_backend_a_card_named_twice_is_shared_by_two() {
        use crate::kernels::DEVICE;
        let tinygrad = BackendChoice::Tinygrad;
        let sharers = |list: &str| -> Vec<usize> {
            let slots = slots(list, tinygrad).unwrap();
            assert_eq!(
                slots
                    .iter()
                    .map(|slot| slot.name.as_str())
                    .collect::<Vec<_>>(),
                list.split(',').collect::<Vec<_>>()
            );
            slots.iter().map(|slot| slot.sharers).collect()
        };
        assert_eq!(sharers("CPU,CPU"), [1, 1]);
        // The device without a number is the one numbered 0.
        assert_eq!(sharers(&format!("{DEVICE},{DEVICE}:0")), [2, 2]);
        assert_eq!(
            sharers(&format!("{DEVICE}:0,CPU,{DEVICE},{DEVICE}")),
            [3, 1, 3, 3]
        );
        assert_eq!(sharers(&format!("CPU,{DEVICE}")), [1, 1]);
        if DEVICE == "CUDA" {
            assert_eq!(sharers("CUDA:0,CUDA:1"), [1, 1]);
            assert_eq!(
                sharers("CUDA:1,CUDA:0,CUDA:1,CUDA:2,CUDA:01"),
                [3, 1, 3, 1, 3]
            );
        }
        // A name that is no device's is refused as it is for one device.
        for list in [
            "CPU,GPU",
            "CPU,CPU:1",
            &format!("{DEVICE},{DEVICE}:x"),
            "CPU, CPU",
        ] {
            let why = slots(list, tinygrad).unwrap_err();
            assert!(why.contains("unknown device"), "{list:?}: {why}");
        }
        let why = slots(&format!("{DEVICE},"), tinygrad).unwrap_err();
        assert!(why.contains("no device's name"), "{why}");
    }

    #[test]
    fn a_process_is_given_its_device_and_told_who_shares_it() {
        let told = |command: &Command, variable: &str| -> Option<Option<String>> {
            command
                .get_envs()
                .find(|(name, _)| *name == variable)
                .map(|(_, value)| value.map(|value| value.to_string_lossy().into_owned()))
        };
        let args = |command: &Command| -> Vec<String> {
            command
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect()
        };
        let runs = [
            PathBuf::from("run-a/segments/003"),
            PathBuf::from("run-b/segments/003"),
        ];
        let alone = Slot {
            name: "CUDA:1".into(),
            sharers: 1,
        };
        let command = child(
            Path::new("prover"),
            Path::new("model/segments/003"),
            &runs,
            false,
            &alone,
            None,
        );
        assert_eq!(command.get_program(), "prover");
        assert_eq!(
            args(&command),
            [
                "prove",
                "model/segments/003",
                "run-a/segments/003",
                "run-b/segments/003"
            ]
        );
        assert_eq!(told(&command, DEVICE_VARIABLE), Some(Some("CUDA:1".into())));
        // Alone on its device it is told of no sharing, whatever this
        // process was told of its own.
        assert_eq!(told(&command, SHARERS_VARIABLE), Some(None));
        // And of no number of threads: it finds what this process has.
        assert_eq!(told(&command, THREADS_VARIABLE), None);
        let shared = Slot {
            name: "CUDA".into(),
            sharers: 3,
        };
        let command = child(
            Path::new("prover"),
            Path::new("model"),
            &runs[..1],
            true,
            &shared,
            Some(8),
        );
        assert_eq!(
            args(&command),
            ["prove", "model", "run-a/segments/003", MISMATCH_FLAG]
        );
        assert_eq!(told(&command, DEVICE_VARIABLE), Some(Some("CUDA".into())));
        assert_eq!(told(&command, SHARERS_VARIABLE), Some(Some("3".into())));
        assert_eq!(told(&command, THREADS_VARIABLE), Some(Some("8".into())));
    }

    #[test]
    fn the_processes_at_work_at_once_divide_the_threads() {
        let threads = |said: Option<&str>, available| Threads {
            said: said.map(str::to_owned),
            available,
        };
        // An equal part each, rounded down, and one at least.
        assert_eq!(threads(None, 16).each(1), Some(16));
        assert_eq!(threads(None, 16).each(2), Some(8));
        assert_eq!(threads(None, 16).each(3), Some(5));
        assert_eq!(threads(None, 14).each(4), Some(3));
        assert_eq!(threads(None, 2).each(4), Some(1));
        assert_eq!(threads(None, 1).each(1), Some(1));
        assert_eq!(threads(None, 8).each(0), Some(8));
        // Said to be nothing is not said.
        assert_eq!(threads(Some(""), 16).each(2), Some(8));
        assert_eq!(threads(Some(" "), 16).each(2), Some(8));
        // What the user has said a process takes is left as it is.
        assert_eq!(threads(Some("4"), 16).each(2), None);
        assert_eq!(threads(Some("16"), 16).each(8), None);
        // Here, it is this machine's threads and what this process's
        // environment says.
        let here = Threads::here();
        let machine = std::thread::available_parallelism().map_or(1, usize::from);
        assert_eq!(here.available, machine);
        assert_eq!(here.said, std::env::var(THREADS_VARIABLE).ok());
        assert_eq!(THREADS_VARIABLE, "RAYON_NUM_THREADS");
    }

    #[test]
    fn what_the_user_said_of_the_threads_is_read_from_the_environment() {
        // The test before this one, in a process of its own that is told
        // a number of threads: it holds what is read to what was said.
        let told = |threads: &str| {
            let name = "handout::tests::the_processes_at_work_at_once_divide_the_threads";
            let mut command = Command::new(std::env::current_exe().unwrap());
            command.args(["--exact", name, "--test-threads", "1"]);
            command.env(THREADS_VARIABLE, threads);
            let output = command.output().unwrap();
            let printed = String::from_utf8_lossy(&output.stdout).into_owned();
            assert!(
                printed.contains("1 passed") || !output.status.success(),
                "{printed}"
            );
            output.status.success()
        };
        assert!(told("3"));
        assert!(told("16"));
    }

    /// What [`prove_each`] asked to be run, with `fails` failing: each
    /// command's model, device, threads and flag, sorted by model, what it
    /// returned, and what it said.
    #[allow(clippy::type_complexity)]
    fn proved_each(
        units: usize,
        slots: &[Slot],
        threads: &Threads,
        allow_mismatch: bool,
        fails: &[usize],
    ) -> (
        Result<(), String>,
        Vec<(String, String, Option<String>, bool)>,
        Vec<String>,
    ) {
        let named: Vec<Unit> = (0..units)
            .map(|unit| {
                let runs = vec![PathBuf::from(format!("run/{unit}"))];
                (
                    format!("unit {unit}"),
                    PathBuf::from(format!("model/{unit}")),
                    runs,
                )
            })
            .collect();
        let (ran, said) = (Mutex::new(Vec::new()), Mutex::new(Vec::new()));
        let result = prove_each(
            Path::new("prover"),
            &named,
            slots,
            allow_mismatch,
            threads,
            |command| {
                let args: Vec<String> = command
                    .get_args()
                    .map(|arg| arg.to_string_lossy().into_owned())
                    .collect();
                let told = |variable: &str| {
                    command
                        .get_envs()
                        .find(|(name, _)| *name == variable)
                        .and_then(|(_, value)| value.map(|v| v.to_string_lossy().into_owned()))
                };
                assert_eq!(command.get_program(), "prover");
                assert_eq!(args[0], "prove");
                let flagged = args.last().map(String::as_str) == Some(MISMATCH_FLAG);
                ran.lock().unwrap().push((
                    args[1].clone(),
                    told(DEVICE_VARIABLE).unwrap(),
                    told(THREADS_VARIABLE),
                    flagged,
                ));
                let unit: usize = args[1].strip_prefix("model/").unwrap().parse().unwrap();
                assert_eq!(args[2], format!("run/{unit}"));
                match fails.contains(&unit) {
                    true => Err(format!("unit {unit} could not be proved")),
                    false => Ok(()),
                }
            },
            |name, device| said.lock().unwrap().push(format!("{name} on {device}")),
        );
        let (mut ran, mut said) = (ran.into_inner().unwrap(), said.into_inner().unwrap());
        ran.sort();
        said.sort();
        (result, ran, said)
    }

    #[test]
    fn each_proof_is_a_process_with_a_device_and_its_part_of_the_threads() {
        let slot = |name: &str| Slot {
            name: name.into(),
            sharers: 1,
        };
        let sixteen = Threads {
            said: None,
            available: 16,
        };
        // Five proofs in two places: each process has half the threads,
        // each proof is run once, and each is said when it is proved.
        let two = [slot("CUDA:0"), slot("CUDA:1")];
        let (result, ran, said) = proved_each(5, &two, &sixteen, false, &[]);
        assert_eq!(result, Ok(()));
        assert_eq!(ran.len(), 5);
        for (unit, (model, device, threads, flagged)) in ran.iter().enumerate() {
            assert_eq!(model, &format!("model/{unit}"));
            assert!(device == "CUDA:0" || device == "CUDA:1");
            assert_eq!((threads.as_deref(), *flagged), (Some("8"), false));
        }
        assert_eq!((ran[0].1.as_str(), ran[1].1.as_str()), ("CUDA:0", "CUDA:1"));
        assert_eq!(said.len(), 5);
        assert!(said.contains(&"unit 0 on CUDA:0".to_owned()) && said[4].starts_with("unit 4 on "));
        // Two proofs in three places are two at work at once, not three:
        // they have half the threads each. And the flag reaches each.
        let three = [slot("CPU"), slot("CPU"), slot("CPU")];
        let (result, ran, _) = proved_each(2, &three, &sixteen, true, &[]);
        assert_eq!(result, Ok(()));
        assert_eq!(ran.len(), 2);
        for (_, _, threads, flagged) in &ran {
            assert_eq!((threads.as_deref(), *flagged), (Some("8"), true));
        }
        // One proof has them all; seven in three places a third each.
        let (_, ran, _) = proved_each(1, &three, &sixteen, false, &[]);
        assert_eq!(ran[0].2.as_deref(), Some("16"));
        let (_, ran, _) = proved_each(7, &three, &sixteen, false, &[]);
        assert!(ran.iter().all(|run| run.2.as_deref() == Some("5")));
        // What the user said a process takes is not said again.
        let said_four = Threads {
            said: Some("4".into()),
            available: 16,
        };
        let (_, ran, _) = proved_each(5, &two, &said_four, false, &[]);
        assert!(ran.len() == 5 && ran.iter().all(|run| run.2.is_none()));
        // A proof that fails in one place: it is named with its device and
        // its own words, what was not started is counted, and what was
        // proved was said.
        let one = [slot("CUDA:0")];
        let (result, ran, said) = proved_each(5, &one, &sixteen, false, &[1]);
        let why = "unit 1, on CUDA:0: unit 1 could not be proved\n3 more not started";
        assert_eq!(result, Err(why.to_owned()));
        assert_eq!((ran.len(), said), (2, vec!["unit 0 on CUDA:0".to_owned()]));
        // The last one failing leaves none unstarted, and nothing is said
        // of any.
        let (result, ..) = proved_each(3, &one, &sixteen, false, &[2]);
        let why = "unit 2, on CUDA:0: unit 2 could not be proved";
        assert_eq!(result, Err(why.to_owned()));
        // Two that fail at once are both named, in the units' order.
        let (result, ran, said) = proved_each(4, &two, &sixteen, false, &[0, 1]);
        let why = "unit 0, on CUDA:0: unit 0 could not be proved\n\
                   unit 1, on CUDA:1: unit 1 could not be proved\n2 more not started";
        assert_eq!(result, Err(why.to_owned()));
        assert!(ran.len() == 2 && said.is_empty());
    }

    #[test]
    fn how_many_share_a_device_is_a_number_of_one_or_more() {
        assert_eq!(sharers_of(None), Ok(1));
        assert_eq!(sharers_of(Some("")), Ok(1));
        assert_eq!(sharers_of(Some(" ")), Ok(1));
        assert_eq!(sharers_of(Some("1")), Ok(1));
        assert_eq!(sharers_of(Some("2")), Ok(2));
        assert_eq!(sharers_of(Some(" 12 ")), Ok(12));
        for said in ["0", "-1", "two", "1.5", "2,2"] {
            let why = sharers_of(Some(said)).unwrap_err();
            assert!(why.contains(SHARERS_VARIABLE), "{said:?}: {why}");
        }
    }

    #[test]
    fn a_process_that_fails_is_an_error_in_its_own_words() {
        // The system's own programs stand in for the prover here.
        if !Path::new("/bin/sh").exists() {
            return;
        }
        let shell = |script: &str| {
            let mut command = Command::new("/bin/sh");
            command.arg("-c").arg(script);
            run(&mut command)
        };
        assert_eq!(shell("echo printed; echo warned >&2; exit 0"), Ok(()));
        assert_eq!(
            shell("echo 'tinystark-prover: the witness is wrong' >&2; exit 1"),
            Err("the witness is wrong".to_owned())
        );
        assert_eq!(
            shell("echo ' two\nlines ' >&2; exit 3"),
            Err("two\nlines".to_owned())
        );
        let silent = shell("exit 7").unwrap_err();
        assert!(
            silent.contains("without a word") && silent.contains('7'),
            "{silent}"
        );
        let killed = shell("kill -9 $$").unwrap_err();
        assert!(
            killed.contains("without a word") && killed.contains('9'),
            "{killed}"
        );
        let missing = run(&mut Command::new("/nonexistent/tinystark-prover")).unwrap_err();
        assert!(missing.contains("could not be started"), "{missing}");
    }
}
