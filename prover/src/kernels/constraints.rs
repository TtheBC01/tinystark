//! A table's constraints, on the kernels tinygrad wrote for them.
//!
//! A kernel is for one constraint's **structure**: its operations, with its
//! values and constants numbered and left out (`src/symbols.rs`). It does 32
//! rows in a call: it reads the rows' values gathered into one buffer, with
//! each row's coefficient after them, and the constraint's constants, and
//! adds the constraint times the coefficient to what it is given of the
//! accumulator.
//!
//! This file hands a table's rows to its constraints' kernels a block at a
//! time: it gathers each constraint's values from the table's columns, at
//! the row or at the row a few before or after it in the table's own order,
//! and carries the accumulator's block from one kernel to the next. It does
//! no arithmetic.
//!
//! **On a device** the columns are read where they are:
//! [`KernelPack::accumulate_constraints_on_device`]. A launch's rows of
//! each value are copied there to where the kernel reads them, a row's
//! coefficient is filled in, and a column that is read at a neighbouring
//! row is first moved there whole by a kernel of the device's own, which
//! computes nothing: every value it writes is a value it read.

use std::sync::atomic::Ordering;

use stwo::core::utils::offset_bit_reversed_circle_domain_index;

use super::card;
use super::opening::{keep_four, spread, Held};
use super::resident::{self, CardColumn, Layout, Placed};
use super::secure::{copy_out, in_runs_of, order_of, Chain, Ordered, MAX_DEVICE_LOG_ROWS};
use super::{ArgumentJson, KernelJson, KernelPack, Shared, Wanted};

/// The rows a constraint kernel for the CPU does in a call, as a power of
/// two: what the proof library's SIMD backend evaluates constraints on at a
/// time. A kernel for a device does these or more in a launch.
pub const CONSTRAINT_LOG_ROWS: u32 = 5;
const ROWS: usize = 1 << CONSTRAINT_LOG_ROWS;

/// A value of the extension field is four of the base field.
const COORDINATES: usize = 4;

/// The fewest rows a thread is started for, as a power of two. A row of a
/// table is hundreds of products.
const THREAD_LOG_ROWS: u32 = 10;

/// A structure's name: a BLAKE2s hash in hexadecimal.
const NAME_LENGTH: usize = 64;

/// A constraint's kernel, and what it reads.
#[derive(Debug)]
pub(super) struct ConstraintKernel {
    kernel: Ordered,
    /// The rows it does in a call, as a power of two.
    log_rows: u32,
    /// How many values of the table it reads at a row.
    values: usize,
    /// How many constants of the base field it has.
    base: usize,
    /// How many constants of the extension field it has.
    secure: usize,
}

/// What a constraint kernel's manifest entry is, if it is one this prover
/// can launch: its structure's name, and what it reads.
pub(super) fn constraint_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    let most = if kernel.on_device {
        MAX_DEVICE_LOG_ROWS
    } else {
        CONSTRAINT_LOG_ROWS
    };
    if !(CONSTRAINT_LOG_ROWS..=most).contains(&kernel.log_size) || kernel.layer.is_some() {
        return Err(format!(
            "{name}: a constraint's kernel is of 2^{CONSTRAINT_LOG_ROWS} rows for the CPU, of \
             that to 2^{MAX_DEVICE_LOG_ROWS} for a device, and has no layer"
        ));
    }
    let block = 1usize << kernel.log_size;
    let structure = match &kernel.structure {
        Some(structure)
            if structure.len() == NAME_LENGTH
                && structure
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) =>
        {
            structure.clone()
        }
        _ => return Err(format!("{name} does not name the structure it is of")),
    };
    // What it reads is told by its buffers' sizes: values a block's worth
    // each with the four coordinates of the rows' coefficients after them,
    // and its constants of each field if it has any.
    let refused = || format!("{name} does not take what a constraint's kernel takes");
    let size_of = |role: &str| {
        let mut found = kernel.arguments.iter().filter(|a| a.role == role);
        match (found.next(), found.next()) {
            (Some(argument), None) => Ok(Some(argument.size)),
            (None, _) => Ok(None),
            _ => Err(refused()),
        }
    };
    let values = size_of("values")?.ok_or_else(refused)?;
    if values % block != 0 || values / block <= COORDINATES {
        return Err(refused());
    }
    let mut takes = vec![
        ArgumentJson::uint32("carry", COORDINATES * block),
        ArgumentJson::uint32("values", values),
    ];
    let secure = size_of("secure")?;
    if let Some(size) = secure {
        if size == 0 || size % COORDINATES != 0 {
            return Err(refused());
        }
        takes.push(ArgumentJson::uint32("secure", size));
    }
    let base = size_of("base")?;
    if let Some(size) = base {
        if size == 0 {
            return Err(refused());
        }
        takes.push(ArgumentJson::uint32("base", size));
    }
    let order = order_of(kernel, COORDINATES * block, &takes).ok_or_else(refused)?;
    let described = format!("the constraint {structure}");
    Ok((
        Wanted::Constraint {
            structure,
            log_rows: kernel.log_size,
            values: values / block - COORDINATES,
            base: base.unwrap_or(0),
            secure: secure.unwrap_or(0) / COORDINATES,
            order,
        },
        described,
    ))
}

/// The rows a kernel of neighbouring rows is for, as powers of two: twice
/// the rows of a table a device's FFT is for.
const NEIGHBOUR_LOG_ROWS: std::ops::RangeInclusive<u32> = 6..=27;

/// What the manifest entry of a kernel of neighbouring rows is, if it is
/// one this prover can launch.
pub(super) fn neighbour_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let (name, log_rows) = (&kernel.function, kernel.log_size);
    let step = kernel.step.filter(|step| *step != 0);
    let (true, true, None, Some(step)) = (
        kernel.on_device,
        NEIGHBOUR_LOG_ROWS.contains(&log_rows),
        kernel.layer,
        step,
    ) else {
        return Err(format!(
            "{name}: no neighbouring rows of 2^{log_rows} rows; they are a device's, of 2^{} to \
             2^{} rows, a step on or back, and have no layer",
            NEIGHBOUR_LOG_ROWS.start(),
            NEIGHBOUR_LOG_ROWS.end()
        ));
    };
    let rows = 1usize << log_rows;
    let takes = [
        ArgumentJson::uint32("output", rows),
        ArgumentJson::uint32("values", rows),
    ];
    if kernel.arguments != takes {
        return Err(format!(
            "{name} does not take what the neighbouring rows of 2^{log_rows} rows take"
        ));
    }
    Ok((
        Wanted::Neighbour(log_rows, step),
        format!("the rows {step} on of 2^{log_rows} rows"),
    ))
}

impl ConstraintKernel {
    pub(super) fn new(
        address: *mut std::ffi::c_void,
        values: usize,
        base: usize,
        secure: usize,
        order: Vec<u8>,
    ) -> Self {
        Self {
            kernel: Ordered::new(address, order),
            log_rows: CONSTRAINT_LOG_ROWS,
            values,
            base,
            secure,
        }
    }

    /// A constraint's kernel of a pack for a card.
    pub(super) fn on_card(
        kernel: card::Kernel,
        log_rows: u32,
        values: usize,
        base: usize,
        secure: usize,
        order: Vec<u8>,
    ) -> Self {
        Self {
            kernel: Ordered::on_card(kernel, order),
            log_rows,
            values,
            base,
            secure,
        }
    }
}

/// A value a constraint reads: a column of the table on the rows the
/// constraints are evaluated on, and how many rows of the table from each.
#[derive(Clone, Copy)]
pub struct ConstraintValue<'a> {
    /// The column's values, in bit-reversed order: as many as the
    /// accumulator has, or more, of which the first are read.
    pub column: &'a [u32],
    /// How many rows after a row, in the table's own order.
    pub offset: isize,
}

/// One constraint of a table, with what its kernel is given.
pub struct Constraint<'a> {
    /// The name of the constraint's structure.
    pub structure: &'a str,
    /// The values it reads, in the structure's order.
    pub values: Vec<ConstraintValue<'a>>,
    /// Its constants of the base field, in the structure's order.
    pub base: &'a [u32],
    /// Its constants of the extension field, four words each, in the
    /// structure's order.
    pub secure: &'a [u32],
    /// Its coefficient on each coset of the table's domain that the rows
    /// are in, in bit-reversed order.
    pub coefficients: Vec<[u32; COORDINATES]>,
}

/// A value a constraint reads, of a column where it is.
#[derive(Clone, Copy)]
pub struct DeviceConstraintValue<'a> {
    /// As [`ConstraintValue::column`]: read on the device if it is there,
    /// and sent if it is not.
    pub column: &'a dyn Placed,
    /// As [`ConstraintValue::offset`].
    pub offset: isize,
}

/// One constraint of a table, with what its kernel is given, from columns
/// where they are.
pub struct DeviceConstraint<'a> {
    /// As [`Constraint::structure`].
    pub structure: &'a str,
    /// As [`Constraint::values`].
    pub values: Vec<DeviceConstraintValue<'a>>,
    /// As [`Constraint::base`].
    pub base: &'a [u32],
    /// As [`Constraint::secure`].
    pub secure: &'a [u32],
    /// As [`Constraint::coefficients`].
    pub coefficients: Vec<[u32; COORDINATES]>,
}

/// A column by where it is in the prover's memory: the same column asked
/// for twice is one column.
fn same(column: &dyn Placed) -> *const () {
    std::ptr::from_ref(column).cast()
}

/// How many places of a half of `2^log_rows` rows a row `offset` on in a
/// table of `2^table_log_size` rows is: what a kernel of neighbouring rows
/// is for.
fn step_of(offset: isize, table_log_size: u32, log_rows: u32) -> Option<i32> {
    let places = offset.checked_mul(1 << log_rows.checked_sub(table_log_size + 1)?)?;
    i32::try_from(places).ok()
}

impl KernelPack {
    /// Whether the device evaluates a table's constraints on `2^log_rows`
    /// rows from columns where they are:
    /// [`KernelPack::accumulate_constraints_on_device`]. It does if it has
    /// a kernel for each of `structures`, given with how many values and
    /// constants of each field it reads, of a launch of no more rows than
    /// these; and, for each of `offsets` that is another row than a row's
    /// own, the kernel that moves a column there.
    pub fn device_constraints<'a>(
        &self,
        structures: impl IntoIterator<Item = (&'a str, usize, usize, usize)>,
        offsets: impl IntoIterator<Item = isize>,
        table_log_size: u32,
        log_rows: u32,
    ) -> bool {
        let mut any = false;
        let kernels = structures.into_iter().all(|(name, values, base, secure)| {
            any = true;
            self.device_constraints.get(name).is_some_and(|kernel| {
                kernel.log_rows <= log_rows
                    && (kernel.values, kernel.base, kernel.secure) == (values, base, secure)
            })
        });
        kernels
            && any
            && table_log_size < log_rows
            && offsets.into_iter().all(|offset| {
                offset == 0
                    || step_of(offset, table_log_size, log_rows)
                        .is_some_and(|step| self.device_neighbours.contains_key(&(log_rows, step)))
            })
    }

    /// [`KernelPack::accumulate_constraints`] on the device: each of
    /// `constraints` at each row, times its coefficient on the row's
    /// coset, added to `accumulator`, whose four coordinates are returned
    /// as columns left on the device.
    ///
    /// Each column a constraint reads is read where it is, its first rows,
    /// and is held there for the whole of the table. A value at another
    /// row than a row's own is of the column moved there on the device, by
    /// the kernel for it. A launch's rows of each value are copied on the
    /// device to where the constraint's kernel reads them, and a row's
    /// coefficient is filled in after them: nothing is sent but a column
    /// that was not on the device, and nothing is fetched.
    ///
    /// The table must be one [`KernelPack::device_constraints`] says the
    /// device evaluates.
    pub fn accumulate_constraints_on_device(
        &self,
        constraints: &[DeviceConstraint<'_>],
        table_log_size: u32,
        accumulator: [&dyn Placed; COORDINATES],
    ) -> Result<[CardColumn; COORDINATES], String> {
        let rows = accumulator[0].rows();
        if !rows.is_power_of_two() || rows < ROWS || accumulator.iter().any(|c| c.rows() != rows) {
            return Err(format!(
                "constraints on {rows} rows: a power of two of them, {ROWS} at least, in each \
                 coordinate"
            ));
        }
        let log_rows = rows.ilog2();
        if table_log_size >= log_rows {
            return Err(format!(
                "a table of 2^{table_log_size} rows with constraints on 2^{log_rows} on a \
                 device: they are evaluated there on more rows than the table has"
            ));
        }
        let cosets = rows >> table_log_size;
        let mut kernels = Vec::with_capacity(constraints.len());
        for constraint in constraints {
            let name = constraint.structure;
            let Some(kernel) = self.device_constraints.get(name) else {
                return Err(format!(
                    "the device has no kernel for the constraint {name}"
                ));
            };
            if constraint.values.len() != kernel.values
                || constraint.base.len() != kernel.base
                || constraint.secure.len() != COORDINATES * kernel.secure
                || constraint.coefficients.len() != cosets
            {
                return Err(format!(
                    "the constraint {name} is not given what its kernel reads"
                ));
            }
            if constraint.values.iter().any(|v| v.column.rows() < rows) {
                return Err(format!(
                    "a column of the constraint {name} is shorter than the {rows} rows"
                ));
            }
            kernels.push(kernel);
        }
        let Some(log_block) = kernels.first().map(|kernel| kernel.log_rows) else {
            return Err("a table of no constraints is not evaluated on a device".into());
        };
        if kernels.iter().any(|kernel| kernel.log_rows != log_block) || log_block > log_rows {
            return Err(format!(
                "the device's constraints are of launches of two sizes, or of more than the \
                 {rows} rows"
            ));
        }
        let block = 1usize << log_block;
        let most = kernels
            .iter()
            .map(|kernel| kernel.values)
            .max()
            .unwrap_or(0);

        // Each column once, where it is, for the whole of the table; and
        // the accumulator's four.
        let mut columns: Vec<(*const (), &dyn Placed)> = Vec::new();
        for value in constraints.iter().flat_map(|one| &one.values) {
            if !columns
                .iter()
                .any(|(known, _)| *known == same(value.column))
            {
                columns.push((same(value.column), value.column));
            }
        }
        let places: Vec<_> = columns
            .iter()
            .map(|(_, column)| column.place(Layout::Held))
            .collect();
        let before = accumulator.map(|column| column.place(Layout::Held));
        let card = card::device()?;
        let session = &mut card.session()?;
        let mut held = Held::default();
        resident::make_room(session, 4 * COORDINATES * rows)?;
        let mut there = Vec::with_capacity(places.len());
        for place in &places {
            there.push(held.there(session, place, rows)?);
        }
        let mut sums_before = [card::Address::NONE; COORDINATES];
        let mut made = [0; COORDINATES];
        for ((before, sums_before), made) in before.iter().zip(&mut sums_before).zip(&mut made) {
            *sums_before = held.there(session, before, rows)?;
            *made = held.take(session, rows)?;
        }
        let at = |column: &dyn Placed| {
            let which = columns
                .iter()
                .position(|(known, _)| *known == same(column))
                .expect("every column was placed above");
            there[which]
        };
        // Each column that is read at another row, moved there once.
        let mut moved: Vec<((*const (), isize), card::Address)> = Vec::new();
        for value in constraints.iter().flat_map(|one| &one.values) {
            let key = (same(value.column), value.offset);
            if value.offset == 0 || moved.iter().any(|(known, _)| *known == key) {
                continue;
            }
            let kernel = step_of(value.offset, table_log_size, log_rows)
                .and_then(|step| self.device_neighbours.get(&(log_rows, step)))
                .ok_or_else(|| {
                    format!(
                        "the device has no kernel for the rows {} on of a table of \
                         2^{table_log_size} rows on 2^{log_rows}",
                        value.offset
                    )
                })?;
            let into = held.take(session, rows)?;
            session.launch(kernel, &[held.at(into, 0), at(value.column)])?;
            moved.push((key, held.at(into, 0)));
        }
        // Each constraint's constants, sent once.
        let mut constants = Vec::with_capacity(constraints.len());
        for constraint in constraints {
            let mut of_one = [None, None];
            for (which, words) in [constraint.secure, constraint.base].into_iter().enumerate() {
                if !words.is_empty() {
                    of_one[which] = Some(held.sent(session, words)?);
                }
            }
            constants.push(of_one);
        }
        // Two places for a launch's rows of the accumulator, written in
        // turn, and one for the values a kernel reads.
        let turn = [
            held.take(session, COORDINATES * block)?,
            held.take(session, COORDINATES * block)?,
        ];
        let gathered = held.take(session, (most + COORDINATES) * block)?;
        let into = made.map(|which| held.at(which, 0));
        // The rows of a coset that lie in a launch's rows: all of them, or
        // the coset's whole run.
        let run = block.min(1 << table_log_size);
        for first in (0..rows).step_by(block) {
            for (c, before) in sums_before.into_iter().enumerate() {
                session.copy(held.at(turn[0], c * block), before.further(first), block)?;
            }
            let mut sums = 0;
            for ((constraint, kernel), of_one) in constraints.iter().zip(&kernels).zip(&constants) {
                for (slot, value) in constraint.values.iter().enumerate() {
                    let from = if value.offset == 0 {
                        at(value.column)
                    } else {
                        let key = (same(value.column), value.offset);
                        let found = moved.iter().find(|(known, _)| *known == key);
                        found.expect("every such column was moved above").1
                    };
                    session.copy(held.at(gathered, slot * block), from.further(first), block)?;
                }
                // After its values, the four coordinates of each row's
                // coefficient: its coset's.
                let after = constraint.values.len();
                for c in 0..COORDINATES {
                    for within in (0..block).step_by(run) {
                        let coset = (first + within) >> table_log_size;
                        session.fill(
                            held.at(gathered, (after + c) * block + within),
                            constraint.coefficients[coset][c],
                            run,
                        )?;
                    }
                }
                let mut inputs = vec![held.at(turn[sums], 0), held.at(gathered, 0)];
                inputs.extend(of_one.iter().flatten().map(|which| held.at(*which, 0)));
                kernel
                    .kernel
                    .launch(session, held.at(turn[1 - sums], 0), &inputs)?;
                sums = 1 - sums;
            }
            spread(session, into, held.at(turn[sums], 0), first, block)?;
        }
        let kept = keep_four(session, &mut held, made);
        drop(held);
        resident::settle(session)?;
        self.constraint_rows
            .fetch_add((rows * constraints.len()) as u64, Ordering::Relaxed);
        self.device_tables[0].fetch_add(1, Ordering::Relaxed);
        self.device_done(true, rows * constraints.len())?;
        Ok(kept)
    }

    /// Whether the pack has a kernel for the constraint of this structure
    /// that reads this many values and constants.
    pub fn has_constraint(
        &self,
        structure: &str,
        values: usize,
        base: usize,
        secure: usize,
    ) -> bool {
        self.constraints.get(structure).is_some_and(|kernel| {
            (kernel.values, kernel.base, kernel.secure) == (values, base, secure)
        })
    }

    /// How many constraints' kernels the pack has.
    pub fn constraint_kernels(&self) -> usize {
        self.constraints.len()
    }

    /// How many constraints' kernels the pack has for a device, and the rows
    /// each does in a launch, as a power of two: nothing, for a pack with
    /// no device or with a device that is sent no constraints.
    pub fn device_constraint_kernels(&self) -> Option<(usize, u32)> {
        let log_rows = self.device_constraints.values().next()?.log_rows;
        Some((self.device_constraints.len(), log_rows))
    }

    /// How many rows of constraints this pack's kernels have evaluated: a
    /// row of a table, once for each of its constraints.
    pub fn constraint_rows(&self) -> u64 {
        self.constraint_rows.load(Ordering::Relaxed)
    }

    /// Adds to `accumulator` each of `constraints` at each row, times its
    /// coefficient on the row's coset.
    ///
    /// `accumulator` is the four coordinates of a column of the extension
    /// field: a power of two of rows, 32 at least, in bit-reversed order,
    /// values in `[0, P]`. What is written is below P. The table has
    /// `2^table_log_size` rows, and the accumulator's rows are a power of
    /// two times as many: its cosets, each a run of rows. A constraint that
    /// reads another row than its own needs two cosets at least.
    pub fn accumulate_constraints(
        &self,
        constraints: &[Constraint<'_>],
        table_log_size: u32,
        accumulator: [&mut [u32]; COORDINATES],
        threads: usize,
    ) -> Result<(), String> {
        let rows = accumulator[0].len();
        if !rows.is_power_of_two() || rows < ROWS || accumulator.iter().any(|c| c.len() != rows) {
            return Err(format!(
                "constraints on {rows} rows: a power of two of them, {ROWS} at least, in each \
                 coordinate"
            ));
        }
        let log_rows = rows.ilog2();
        if table_log_size > log_rows {
            return Err(format!(
                "a table of 2^{table_log_size} rows with constraints on 2^{log_rows}: a table \
                 has no more rows than its constraints are evaluated on"
            ));
        }
        let cosets = rows >> table_log_size;
        // A device's kernels, where it has one for every constraint of the
        // table and their launch is of no more rows than these.
        let of_device = |constraint: &Constraint<'_>| {
            self.device_constraints
                .get(constraint.structure)
                .filter(|kernel| kernel.log_rows <= log_rows)
        };
        let on_device =
            !constraints.is_empty() && constraints.iter().all(|c| of_device(c).is_some());
        let mut kernels = Vec::with_capacity(constraints.len());
        for constraint in constraints {
            let name = constraint.structure;
            let found = if on_device {
                of_device(constraint)
            } else {
                self.constraints.get(name)
            };
            let Some(kernel) = found else {
                return Err(format!(
                    "the kernel pack has no kernel for the constraint {name}: write the kernels \
                     again, for this model"
                ));
            };
            if constraint.values.len() != kernel.values
                || constraint.base.len() != kernel.base
                || constraint.secure.len() != COORDINATES * kernel.secure
                || constraint.coefficients.len() != cosets
            {
                return Err(format!(
                    "the constraint {name} is not given what its kernel reads"
                ));
            }
            if constraint.values.iter().any(|v| v.column.len() < rows) {
                return Err(format!(
                    "a column of the constraint {name} is shorter than the {rows} rows"
                ));
            }
            if cosets == 1 && constraint.values.iter().any(|v| v.offset != 0) {
                return Err(format!(
                    "the constraint {name} reads another row than its own, on a single coset"
                ));
            }
            kernels.push(kernel);
        }
        // A pack's kernels for a device are all of one size.
        let log_block = kernels.first().map_or(CONSTRAINT_LOG_ROWS, |k| k.log_rows);
        if kernels.iter().any(|kernel| kernel.log_rows != log_block) {
            return Err("the kernel pack's constraints are of blocks of two sizes".into());
        }
        let block_rows = 1usize << log_block;
        let most = kernels
            .iter()
            .map(|kernel| kernel.values)
            .max()
            .unwrap_or(0);
        let out = Shared(accumulator.map(|column| column.as_mut_ptr()));
        in_runs_of(rows / block_rows, rows >> THREAD_LOG_ROWS, threads, |run| {
            // Two places for the block of the accumulator, written in turn:
            // what a kernel writes is never what it reads.
            let mut sums = [
                vec![0u32; COORDINATES * block_rows],
                vec![0u32; COORDINATES * block_rows],
            ];
            let mut gathered = vec![0u32; (most + COORDINATES) * block_rows];
            for block in run {
                let first = block * block_rows;
                for (c, column) in out.get().into_iter().enumerate() {
                    // SAFETY: the block's place in each coordinate is this
                    // thread's alone, and the columns are borrowed uniquely
                    // for the whole of this call.
                    let held = unsafe { std::slice::from_raw_parts(column.add(first), block_rows) };
                    sums[0][c * block_rows..(c + 1) * block_rows].copy_from_slice(held);
                }
                let mut held = 0;
                let mut chain = Chain::default();
                for (index, (constraint, kernel)) in constraints.iter().zip(&kernels).enumerate() {
                    let mut places = gathered.chunks_exact_mut(block_rows);
                    for (value, into) in constraint.values.iter().zip(&mut places) {
                        if value.offset == 0 {
                            into.copy_from_slice(&value.column[first..first + block_rows]);
                        } else {
                            for (place, row) in into.iter_mut().zip(first..) {
                                *place = value.column[offset_bit_reversed_circle_domain_index(
                                    row,
                                    table_log_size,
                                    log_rows,
                                    value.offset,
                                )];
                            }
                        }
                    }
                    // After its values, the four coordinates of each row's
                    // coefficient: its coset's.
                    for (c, into) in places.take(COORDINATES).enumerate() {
                        for (place, row) in into.iter_mut().zip(first..) {
                            *place = constraint.coefficients[row >> table_log_size][c];
                        }
                    }
                    let (one, other) = sums.split_at_mut(1);
                    let (carry, into) = if held == 0 {
                        (&one[0], &mut other[0])
                    } else {
                        (&other[0], &mut one[0])
                    };
                    // The carry and the values, and then the constants of
                    // each field that the structure has.
                    let mut inputs = [
                        carry.as_ptr(),
                        gathered.as_ptr(),
                        carry.as_ptr(),
                        carry.as_ptr(),
                    ];
                    let mut reads = 2;
                    for constants in [constraint.secure, constraint.base] {
                        if !constants.is_empty() {
                            inputs[reads] = constants.as_ptr();
                            reads += 1;
                        }
                    }
                    // SAFETY: the kernel reads four blocks of the carry, a
                    // block of each of its values and of the coefficient's
                    // coordinates, and its constants, and writes four
                    // blocks, which is what its manifest said and `open`
                    // checked: the buffers were held to those lengths
                    // above, and the two sums are two buffers.
                    unsafe {
                        kernel.kernel.call_in(
                            &mut chain,
                            into.as_mut_ptr(),
                            &inputs[..reads],
                            index + 1 == constraints.len(),
                        );
                    }
                    held = 1 - held;
                }
                // SAFETY: as for the read of the block above.
                unsafe { copy_out(&sums[held], out.get(), first, block_rows) };
            }
        });
        self.constraint_rows
            .fetch_add((rows * constraints.len()) as u64, Ordering::Relaxed);
        self.device_done(on_device, rows * constraints.len())
    }
}
