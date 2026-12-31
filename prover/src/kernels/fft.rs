//! The proof library's `interpolate` and `evaluate`, the circle FFT over
//! M31 in both directions, on the layer kernels tinygrad wrote.
//!
//! A layer combines values `2^i` apart, each pair with a twiddle. A kernel
//! is one layer of a column of one size, and the pack has them for columns
//! of 2^5 to 2^14 values. This file does a column of any size with them,
//! and does no arithmetic of its own: it moves values to where a kernel
//! reads them.
//!
//! **A large column is done in pieces that fit a core's cache.** Its layers
//! are taken a group at a time, in *passes*:
//!
//! - The lowest 14 layers only combine values inside a block of 2^14, so
//!   each block is taken through all of them by the kernels of that size.
//! - The layers above combine values far apart, and their twiddles do not
//!   depend on a value's low bits. Up to ten of them are taken together:
//!   the rows they combine are gathered side by side into a buffer of 2^14
//!   values, the kernels of size 2^14 are run on it, and the values are put
//!   back. So memory is read and written once for each pass, and not once
//!   for each layer.
//!
//! **The values are the SIMD backend's, bit for bit.** That backend holds
//! values in `[0, P]`, where P stands for zero, and its results hold P in
//! places its arithmetic decides. Every butterfly here is the same function
//! of the same values as that backend's, whatever the order they are done
//! in, so the same places hold P. It also keeps the coefficients of a
//! polynomial of more than 2^16 terms in an order of its own, its vectors of
//! 16 transposed; coefficients are read and written in that order here, so
//! that a polynomial is the same bytes on both backends.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::card;
use super::resident::{self, CardColumn, Layout, Place, Placed};
use super::traffic::For;
use super::{ArgumentJson, KernelJson, KernelPack, Shared, Wanted};

/// The smallest column the kernels are for: 2^5 values, which is the
/// smallest the proof library's SIMD backend uses its own FFT for.
pub const MIN_FFT_LOG_SIZE: u32 = 5;
/// The largest column a kernel is for, and the size of the pieces a larger
/// one is done in: 2^14 values, which with the buffer they are written to
/// is 128 kB, inside the cache each core has to itself on the machines this
/// was tried on.
pub const BLOCK_LOG_SIZE: u32 = 14;
const MAX_LOG_SIZE: u32 = 30;
/// The largest column a device's kernel is for: on a device a layer is one
/// launch over a whole column, so a column has kernels of its own size.
const MAX_DEVICE_LOG_SIZE: u32 = 26;

/// The proof library's SIMD backend holds a column in vectors of 2^4.
const VECTOR_LOG: u32 = 4;
const VECTOR: usize = 1 << VECTOR_LOG;
/// Up to this size it holds a polynomial's coefficients in their natural
/// order, and above it with its vectors transposed.
pub(super) const NATURAL_LOG_SIZE: u32 = 16;
/// The most layers a pass above the lowest takes. With ten, the rows it
/// gathers are runs of at least 16 values, a whole vector.
const MAX_UPPER_LAYERS: u32 = BLOCK_LOG_SIZE - VECTOR_LOG;
/// Of the columns a device could take, the CPU's kernels take a few at a
/// time: one for this many of the threads, each on that many threads.
const CARD_SHARE: usize = 4;
/// A column is handed to more than one thread only if each gets at least
/// this many values: starting a thread costs more than a small transform.
const THREAD_LOG_VALUES: u32 = 16;

/// Which way the FFT goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Direction {
    /// From coefficients to evaluations: the proof library's `evaluate`.
    Evaluate,
    /// From evaluations to coefficients: its `interpolate`.
    Interpolate,
}

impl Direction {
    const fn name(self) -> &'static str {
        match self {
            Self::Evaluate => "evaluate",
            Self::Interpolate => "interpolate",
        }
    }
}

/// A layer's kernel, and `scale`'s: the values out, the values in, and the
/// layer's twiddles or the one factor.
pub(super) type Layer = unsafe extern "C" fn(*mut u32, *const u32, *const u32);

/// The largest size a kernel of the manifest that `kernel` is of may be
/// for, as a power of two.
const fn largest(kernel: &KernelJson) -> u32 {
    if kernel.on_device {
        MAX_DEVICE_LOG_SIZE
    } else {
        BLOCK_LOG_SIZE
    }
}

/// What a layer's manifest entry is, if it is one this prover can launch.
pub(super) fn layer_of(
    kernel: &KernelJson,
    direction: Direction,
) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    let Some(layer) = kernel.layer else {
        return Err(format!("{name}: a layer of the FFT, of no layer"));
    };
    let log_size = kernel.log_size;
    if !(MIN_FFT_LOG_SIZE..=largest(kernel)).contains(&log_size) || layer >= log_size {
        return Err(format!("{name}: no layer {layer} of size 2^{log_size}"));
    }
    let n = 1usize << log_size;
    let takes = [
        ArgumentJson::uint32("output", n),
        ArgumentJson::uint32("values", n),
        // Layer 0 is given layer 1's twiddles.
        ArgumentJson::uint32("twiddles", n >> (layer.max(1) + 1)),
    ];
    if kernel.arguments != takes {
        return Err(format!(
            "{name} does not take what layer {layer} of size 2^{log_size} takes"
        ));
    }
    Ok((
        Wanted::Layer(direction, log_size, layer),
        format!("layer {layer} of {} at size 2^{log_size}", direction.name()),
    ))
}

/// What a `scale`'s manifest entry is, if it is one this prover can launch.
pub(super) fn scale_of(kernel: &KernelJson) -> Result<(Wanted, String), String> {
    let name = &kernel.function;
    let log_size = kernel.log_size;
    let most = largest(kernel);
    if !(MIN_FFT_LOG_SIZE..=most).contains(&log_size) || kernel.layer.is_some() {
        return Err(format!(
            "{name}: no scale of size 2^{log_size}; they are of 2^{MIN_FFT_LOG_SIZE} to \
             2^{most}, and have no layer"
        ));
    }
    let n = 1usize << log_size;
    let takes = [
        ArgumentJson::uint32("output", n),
        ArgumentJson::uint32("values", n),
        ArgumentJson::uint32("factor", 1),
    ];
    if kernel.arguments != takes {
        return Err(format!(
            "{name} does not take what a scale of size 2^{log_size} takes"
        ));
    }
    Ok((
        Wanted::Scale(log_size),
        format!("the scale of size 2^{log_size}"),
    ))
}

// ---------------------------------------------------------------------------
// What is asked for
// ---------------------------------------------------------------------------

/// One column to interpolate: the proof library's `interpolate`.
pub struct Interpolation<'a> {
    /// The evaluations on the domain, in bit-reversed order, each in
    /// `[0, P]`: a power of two of them, 2^5 at least. **They are used as
    /// working space**, and hold nothing of use afterwards.
    pub values: &'a mut [u32],
    /// Where the coefficients are written, as many: each below P, in the
    /// order the proof library's SIMD backend keeps them in.
    pub coefficients: &'a mut [u32],
    /// The inverses of the domain's twiddles, a layer to a slice from
    /// layer 1 up, each doubled, as the proof library's
    /// `domain_line_twiddles_from_tree` gives them from its SIMD backend's
    /// tree.
    pub line: Vec<&'a [u32]>,
    /// The inverse of the number of values, as a field element below P.
    pub inverse_size: u32,
}

/// One polynomial to evaluate: the proof library's `evaluate_into`.
pub struct Evaluation<'a> {
    /// The coefficients, each in `[0, P]`, in the order the proof library's
    /// SIMD backend keeps them in: a power of two of them, 2^5 at least.
    pub coefficients: &'a [u32],
    /// Where the evaluations on the domain are written, in bit-reversed
    /// order: as many as the coefficients, or a power of two times as many.
    /// Each is in `[0, P]`, and is P exactly where the SIMD backend's is.
    pub evaluations: &'a mut [u32],
    /// The twiddles of the domain the evaluations are on, as for
    /// [`Interpolation::line`].
    pub line: Vec<&'a [u32]>,
}

/// The twiddles of a domain of `2^log_size` points are a slice for each
/// layer from 1 up, halving.
fn check_line(line: &[&[u32]], log_size: u32) -> Result<(), String> {
    let right = line.len() == log_size as usize - 1
        && line
            .iter()
            .enumerate()
            .all(|(index, layer)| layer.len() == 1 << (log_size as usize - 2 - index));
    if right {
        Ok(())
    } else {
        Err(format!(
            "the twiddles are not those of a domain of 2^{log_size} points"
        ))
    }
}

fn log_size_of(len: usize, what: &str) -> Result<u32, String> {
    let log_size = len.checked_ilog2().unwrap_or(0);
    if !len.is_power_of_two() || !(MIN_FFT_LOG_SIZE..=MAX_LOG_SIZE).contains(&log_size) {
        return Err(format!(
            "{len} {what}: the kernels are for a power of two of them, from \
             2^{MIN_FFT_LOG_SIZE} to 2^{MAX_LOG_SIZE}"
        ));
    }
    Ok(log_size)
}

// ---------------------------------------------------------------------------
// Passes
// ---------------------------------------------------------------------------

/// The layers `first..first + count` of a transform, done together.
#[derive(Clone, Copy, Debug)]
struct Pass {
    first: u32,
    count: u32,
}

/// The passes of a transform of `2^log_size` values, from the lowest
/// layers up.
fn passes(log_size: u32) -> Vec<Pass> {
    let mut passes = vec![Pass {
        first: 0,
        count: log_size.min(BLOCK_LOG_SIZE),
    }];
    let mut done = passes[0].count;
    while done < log_size {
        let count = (log_size - done).min(MAX_UPPER_LAYERS);
        passes.push(Pass { first: done, count });
        done += count;
    }
    passes
}

impl Pass {
    /// The size of the kernels the pass is done with, as a power of two.
    const fn kernel_log(self) -> u32 {
        if self.first == 0 {
            self.count
        } else {
            BLOCK_LOG_SIZE
        }
    }

    /// How many values of each row a piece of the pass takes, as a power of
    /// two: one for the lowest pass, whose pieces are blocks as they lie.
    const fn width_log(self) -> u32 {
        self.kernel_log() - self.count
    }
}

/// The order a buffer's vectors of 16 are in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Natural,
    /// As the proof library's `transpose_vecs` leaves them: with the high
    /// and the low half of each vector's index exchanged.
    Transposed,
}

/// Where vector `index` of `2^bits` is after the proof library's
/// `transpose_vecs`: the index's high half and its low half exchanged, and
/// the middle bit of an odd number of bits left where it is.
const fn transposed(index: usize, bits: u32) -> usize {
    let half = bits / 2;
    let low = index & ((1 << half) - 1);
    let high = index >> (bits - half);
    let middle = index & (((1 << (bits - half)) - 1) ^ ((1 << half) - 1));
    (low << (bits - half)) | middle | high
}

/// One kernel to launch on a piece.
#[derive(Clone, Copy)]
enum Step {
    /// A layer's kernel, of the pass's layer `first + offset`.
    Layer(Layer, u32),
    Scale(Layer),
}

/// One pass over one transform.
#[derive(Clone, Copy)]
struct Round<'a> {
    log_size: u32,
    pass: Pass,
    line: &'a [&'a [u32]],
    /// The kernels to launch on each piece, in turn.
    steps: &'a [Step],
    from: *const u32,
    from_order: Order,
    to: *mut u32,
    to_order: Order,
    /// What `scale` multiplies by.
    factor: *const u32,
}

/// A thread's working space: three buffers of a block each.
struct Scratch {
    gathered: Vec<u32>,
    turn: [Vec<u32>; 2],
}

impl Scratch {
    fn new() -> Self {
        let block = || vec![0u32; 1 << BLOCK_LOG_SIZE];
        Self {
            gathered: block(),
            turn: [block(), block()],
        }
    }
}

impl Round<'_> {
    const fn pieces(&self) -> usize {
        1 << (self.log_size - self.pass.count - self.pass.width_log())
    }

    /// The twiddles the layer `first + offset` has for block `block` of the
    /// pass, which are what the kernel for it takes.
    fn twiddles(&self, offset: u32, block: usize) -> *const u32 {
        let layer = self.pass.first + offset;
        // Layer 0's kernel takes layer 1's twiddles.
        let from = layer.max(1);
        let shift = self.pass.first + self.pass.count - from - 1;
        let slice = self.line[from as usize - 1];
        slice[block << shift..(block + 1) << shift].as_ptr()
    }

    /// The kernels of the pass in turn, from `input`: each reads what the
    /// one before wrote. The last writes `last` if it is given, and the
    /// result is returned where it is.
    ///
    /// # Safety
    ///
    /// `input` is a block of the pass's kernel size that is not the
    /// scratch's. `last` is one too, and is not `input` unless the pass has
    /// two steps or more.
    unsafe fn launch(
        &self,
        block: usize,
        input: *const u32,
        last: Option<*mut u32>,
        turn: &mut [Vec<u32>; 2],
    ) -> *const u32 {
        let mut from = input;
        for (index, step) in self.steps.iter().enumerate() {
            let to = match last {
                Some(last) if index + 1 == self.steps.len() => last,
                _ => turn[index % 2].as_mut_ptr(),
            };
            // A kernel is told that what it writes is none of what it
            // reads. A layer's happens to give the same values written over
            // its own input, so only this says when the promise is broken.
            assert!(!std::ptr::eq(from, to), "a kernel given one buffer twice");
            // SAFETY: `from` and `to` are blocks of the size the kernel was
            // written for, and are two buffers: the scratch's two are
            // written in turn, the input is neither, and the last is only
            // written when what is read is the scratch's. The twiddles are
            // as many as the kernel takes, which `twiddles` slices, and the
            // factor is one value.
            match *step {
                Step::Layer(function, offset) => function(to, from, self.twiddles(offset, block)),
                Step::Scale(function) => function(to, from, self.factor),
            }
            from = to;
        }
        from
    }

    /// Where row `row` of piece `piece` begins in a buffer in natural
    /// order: a run of the pass's width.
    const fn place(&self, piece: usize, row: usize) -> usize {
        let Pass { first, count } = self.pass;
        let chunks_log = first - self.pass.width_log();
        let (block, chunk) = (piece >> chunks_log, piece & ((1 << chunks_log) - 1));
        (block << (first + count)) | (row << first) | (chunk << self.pass.width_log())
    }

    /// One piece of the pass.
    ///
    /// # Safety
    ///
    /// `from` and `to` are buffers of `2^log_size` values, the same one or
    /// two that do not overlap, and no other thread is at this piece.
    unsafe fn piece(&self, piece: usize, scratch: &mut Scratch) {
        let kernel = 1usize << self.pass.kernel_log();
        if self.pass.first == 0 {
            // A block as it lies, and written back where it lies if the pass
            // is done in place: the lowest pass has five layers at least, so
            // the kernel that writes the block is never the one that read
            // it.
            let (input, output) = (self.from.add(piece * kernel), self.to.add(piece * kernel));
            self.launch(piece, input, Some(output), &mut scratch.turn);
            return;
        }
        let width = 1usize << self.pass.width_log();
        let rows = 1usize << self.pass.count;
        let vector_bits = self.log_size - VECTOR_LOG;
        let gathered = scratch.gathered.as_mut_ptr();
        for row in 0..rows {
            let natural = self.place(piece, row);
            match self.from_order {
                Order::Natural => {
                    std::ptr::copy_nonoverlapping(
                        self.from.add(natural),
                        gathered.add(row * width),
                        width,
                    );
                }
                Order::Transposed => {
                    for vector in 0..width / VECTOR {
                        let at = transposed((natural >> VECTOR_LOG) + vector, vector_bits);
                        std::ptr::copy_nonoverlapping(
                            self.from.add(at << VECTOR_LOG),
                            gathered.add(row * width + vector * VECTOR),
                            VECTOR,
                        );
                    }
                }
            }
        }
        let block = piece >> (self.pass.first - self.pass.width_log());
        let made = self.launch(block, gathered, None, &mut scratch.turn);
        for row in 0..rows {
            let natural = self.place(piece, row);
            match self.to_order {
                Order::Natural => {
                    std::ptr::copy_nonoverlapping(
                        made.add(row * width),
                        self.to.add(natural),
                        width,
                    );
                }
                Order::Transposed => {
                    for vector in 0..width / VECTOR {
                        let at = transposed((natural >> VECTOR_LOG) + vector, vector_bits);
                        std::ptr::copy_nonoverlapping(
                            made.add(row * width + vector * VECTOR),
                            self.to.add(at << VECTOR_LOG),
                            VECTOR,
                        );
                    }
                }
            }
        }
    }

    /// Every piece of the pass, on up to `threads` threads.
    ///
    /// # Safety
    ///
    /// As for [`Round::piece`], for every piece: `from` and `to` are
    /// buffers of `2^log_size` values that nothing else reads or writes
    /// until this returns.
    unsafe fn run(&self, threads: usize, scratch: &mut Scratch) {
        let pieces = self.pieces();
        let workers = threads
            .min(pieces)
            .min((1usize << self.log_size) >> THREAD_LOG_VALUES);
        if workers <= 1 {
            for piece in 0..pieces {
                self.piece(piece, scratch);
            }
            return;
        }
        // The pieces of a pass read and write places that are each one
        // piece's, in both orders. Each thread takes a run of pieces that
        // lie next to one another: neighbouring pieces write neighbouring
        // places, and threads that each took one would all be writing the
        // same pages of memory at once.
        let round = Shared(*self);
        std::thread::scope(|scope| {
            for worker in 0..workers {
                scope.spawn(move || {
                    let round = round.get();
                    let mut scratch = Scratch::new();
                    for piece in worker * pieces / workers..(worker + 1) * pieces / workers {
                        round.piece(piece, &mut scratch);
                    }
                });
            }
        });
    }
}

// ---------------------------------------------------------------------------
// The two transforms
// ---------------------------------------------------------------------------

impl KernelPack {
    /// Whether the pack has every layer of both directions, and `scale`, at
    /// every size a column may need.
    pub fn has_fft(&self) -> bool {
        (MIN_FFT_LOG_SIZE..=BLOCK_LOG_SIZE).all(|log_size| {
            self.scales.contains_key(&log_size)
                && [Direction::Evaluate, Direction::Interpolate]
                    .into_iter()
                    .all(|direction| {
                        (0..log_size)
                            .all(|layer| self.layers.contains_key(&(direction, log_size, layer)))
                    })
        })
    }

    /// How many values this pack's kernels have taken through a whole
    /// `evaluate`, and how many through a whole `interpolate`.
    pub fn transformed(&self) -> (u64, u64) {
        (
            self.transformed[0].load(Ordering::Relaxed),
            self.transformed[1].load(Ordering::Relaxed),
        )
    }

    /// The kernels of a pass in the order they are launched in.
    fn steps(&self, direction: Direction, pass: Pass, scaled: bool) -> Result<Vec<Step>, String> {
        let kernel_log = pass.kernel_log();
        let layer = |offset: u32| -> Result<Step, String> {
            // The pass's lowest layer is the kernels' layer of its width.
            let layer = pass.width_log() + offset;
            self.layers
                .get(&(direction, kernel_log, layer))
                .map(|&function| Step::Layer(function, offset))
                .ok_or_else(|| {
                    format!(
                        "the kernel pack has no layer {layer} of {} at size 2^{kernel_log}: \
                         write the kernels again",
                        direction.name()
                    )
                })
        };
        let mut steps: Vec<Step> = match direction {
            Direction::Evaluate => (0..pass.count).rev().map(layer).collect::<Result<_, _>>()?,
            Direction::Interpolate => (0..pass.count).map(layer).collect::<Result<_, _>>()?,
        };
        if scaled {
            let function = self.scales.get(&kernel_log).ok_or_else(|| {
                format!(
                    "the kernel pack has no scale of size 2^{kernel_log}: write the kernels again"
                )
            })?;
            steps.push(Step::Scale(*function));
        }
        Ok(steps)
    }

    fn interpolate_one(
        &self,
        column: &mut Interpolation<'_>,
        threads: usize,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let log_size = log_size_of(column.values.len(), "values to interpolate")?;
        if column.coefficients.len() != column.values.len() {
            return Err(format!(
                "{} places for the coefficients of {} values",
                column.coefficients.len(),
                column.values.len()
            ));
        }
        check_line(&column.line, log_size)?;
        let passes = passes(log_size);
        let last = passes.len() - 1;
        let steps: Vec<Vec<Step>> = passes
            .iter()
            .enumerate()
            .map(|(index, &pass)| self.steps(Direction::Interpolate, pass, index == last))
            .collect::<Result<_, _>>()?;
        let values = column.values.as_mut_ptr();
        let coefficients = column.coefficients.as_mut_ptr();
        // From the lowest layers up. Every pass but the last is done where
        // the values are; the last writes the coefficients, in the order
        // they are kept in.
        for (index, &pass) in passes.iter().enumerate() {
            let ends = index == last;
            let round = Round {
                log_size,
                pass,
                line: &column.line,
                steps: &steps[index],
                from: values,
                from_order: Order::Natural,
                to: if ends { coefficients } else { values },
                to_order: if ends && log_size > NATURAL_LOG_SIZE {
                    Order::Transposed
                } else {
                    Order::Natural
                },
                factor: &column.inverse_size,
            };
            // SAFETY: the two buffers are of `2^log_size` values, borrowed
            // uniquely for the whole of this call, and do not overlap.
            unsafe { round.run(threads, scratch) };
        }
        self.transformed[1].fetch_add(1 << log_size, Ordering::Relaxed);
        Ok(())
    }

    fn evaluate_one(
        &self,
        column: &mut Evaluation<'_>,
        threads: usize,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let log_size = log_size_of(column.coefficients.len(), "coefficients to evaluate")?;
        let domain_log_size = log_size_of(column.evaluations.len(), "evaluations")?;
        if domain_log_size < log_size {
            return Err(format!(
                "2^{log_size} coefficients for a domain of 2^{domain_log_size} points"
            ));
        }
        check_line(&column.line, domain_log_size)?;
        let passes = passes(log_size);
        let last = passes.len() - 1;
        let steps: Vec<Vec<Step>> = passes
            .iter()
            .map(|&pass| self.steps(Direction::Evaluate, pass, false))
            .collect::<Result<_, _>>()?;
        let coefficients = column.coefficients.as_ptr();
        // As the proof library does it: the domain is this many smaller
        // ones, one after another, and the polynomial is evaluated on each
        // with that one's share of each layer's twiddles.
        for subdomain in 0..1usize << (domain_log_size - log_size) {
            let line: Vec<&[u32]> = (0..log_size as usize - 1)
                .map(|index| {
                    let share = 1usize << (log_size as usize - 2 - index);
                    &column.line[index][subdomain * share..(subdomain + 1) * share]
                })
                .collect();
            let evaluations =
                column.evaluations[subdomain << log_size..][..1 << log_size].as_mut_ptr();
            // From the highest layers down. The first pass reads the
            // coefficients, in the order they are kept in, and writes the
            // evaluations' place; the others are done there.
            for (index, &pass) in passes.iter().enumerate().rev() {
                let begins = index == last;
                let round = Round {
                    log_size,
                    pass,
                    line: &line,
                    steps: &steps[index],
                    from: if begins {
                        coefficients
                    } else {
                        evaluations.cast_const()
                    },
                    from_order: if begins && log_size > NATURAL_LOG_SIZE {
                        Order::Transposed
                    } else {
                        Order::Natural
                    },
                    to: evaluations,
                    to_order: Order::Natural,
                    factor: std::ptr::null(),
                };
                // SAFETY: the coefficients and this subdomain's place are
                // each `2^log_size` values and do not overlap: one is
                // borrowed shared and the other uniquely, for the whole of
                // this call.
                unsafe { round.run(threads, scratch) };
            }
        }
        self.transformed[0].fetch_add(1 << domain_log_size, Ordering::Relaxed);
        Ok(())
    }

    /// Whether a device has every kernel that a transform of `2^log_size`
    /// values takes: its layers, and `scale` for an interpolation.
    fn card_transforms(&self, direction: Direction, log_size: u32) -> bool {
        (0..log_size).all(|layer| {
            self.device_layers
                .contains_key(&(direction, log_size, layer))
        }) && (direction == Direction::Evaluate || self.device_scales.contains_key(&log_size))
            && !self.device_layers.is_empty()
    }

    /// Whether a device has every kernel that a transform of `2^log_size`
    /// values takes, and so whether [`KernelPack::interpolate_on_device`]
    /// or [`KernelPack::evaluate_on_device`] does one of that size: the
    /// values interpolated, or the coefficients evaluated.
    pub fn device_transforms(&self, direction: Direction, log_size: u32) -> bool {
        self.card_transforms(direction, log_size)
    }

    /// The proof library's `interpolate` for one column of `2^log_size`
    /// values, on a card: every layer is a launch over all of them, each
    /// reading what the one before wrote. Returns the card's buffer that
    /// the coefficients are in, in their natural order.
    fn device_interpolate(
        &self,
        session: &mut card::Session<'_>,
        sent: &mut Vec<(Key, card::Buffer, Vec<card::Address>)>,
        values: Read<'_>,
        line: &[&[u32]],
        inverse_size: u32,
        log_size: u32,
    ) -> Result<card::Buffer, String> {
        let n = 1usize << log_size;
        let twiddles = twiddles_on(sent, session, line)?;
        // Two buffers written in turn, and the one factor.
        let mut held: Vec<card::Buffer> = Vec::with_capacity(3);
        let done = (|| -> Result<usize, String> {
            for words in [n, n, 1] {
                held.push(session.buffer(words)?);
            }
            let (turn, factor) = (&held[..2], &held[2]);
            session.send(factor, 0, &[inverse_size])?;
            // What the next launch reads, and which of the two it writes.
            let (mut from, mut to) = match values {
                Read::Host(values) => {
                    session.send(&turn[0], 0, values)?;
                    (turn[0].at(0), 1)
                }
                Read::Card(address) => (address, 0),
            };
            for layer in 0..log_size {
                let kernel = &self.device_layers[&(Direction::Interpolate, log_size, layer)];
                // Layer 0's kernel takes layer 1's twiddles.
                let read = twiddles[layer.max(1) as usize - 1];
                session.launch(kernel, &[turn[to].at(0), from, read])?;
                from = turn[to].at(0);
                to = 1 - to;
            }
            let kernel = &self.device_scales[&log_size];
            session.launch(kernel, &[turn[to].at(0), from, factor.at(0)])?;
            Ok(to)
        })();
        match done {
            Ok(made) => {
                let factor = held.pop().expect("three were taken");
                let other = held.remove(1 - made);
                session.release(factor);
                session.release(other);
                Ok(held.pop().expect("three were taken"))
            }
            Err(why) => {
                for buffer in held {
                    session.release(buffer);
                }
                Err(why)
            }
        }
    }

    /// The proof library's `evaluate_into` for one polynomial of
    /// `2^log_size` coefficients, on a card: each of the smaller domains
    /// that the domain is made of is every layer launched, the last of them
    /// writing that domain's place. `coefficients` are in their natural
    /// order. Returns the card's buffer that the evaluations are in: one
    /// for a column, if they are to be `kept` as one
    /// ([`resident::column_buffer`]).
    #[allow(clippy::too_many_arguments)]
    fn device_evaluate(
        &self,
        session: &mut card::Session<'_>,
        sent: &mut Vec<(Key, card::Buffer, Vec<card::Address>)>,
        coefficients: Read<'_>,
        line: &[&[u32]],
        log_size: u32,
        domain_log_size: u32,
        kept: bool,
    ) -> Result<card::Buffer, String> {
        let n = 1usize << log_size;
        let twiddles = twiddles_on(sent, session, line)?;
        // The evaluations, and then what is given back: two buffers written
        // in turn, and the coefficients if they were sent.
        let mut held: Vec<card::Buffer> = Vec::with_capacity(4);
        let done = (|| -> Result<(), String> {
            held.push(if kept {
                resident::column_buffer(session, 1 << domain_log_size, 0)?
            } else {
                session.buffer(1 << domain_log_size)?
            });
            for words in [n, n] {
                held.push(session.buffer(words)?);
            }
            let read = match coefficients {
                Read::Host(natural) => {
                    let buffer = session.buffer(n)?;
                    held.push(buffer);
                    session.send(&held[3], 0, natural)?;
                    held[3].at(0)
                }
                Read::Card(address) => address,
            };
            let (evaluations, turn) = (&held[0], &held[1..3]);
            for subdomain in 0..1usize << (domain_log_size - log_size) {
                let mut from = read;
                let mut to = 0;
                for layer in (0..log_size).rev() {
                    let kernel = &self.device_layers[&(Direction::Evaluate, log_size, layer)];
                    // The subdomain's share of the layer's twiddles: layer
                    // 0's kernel takes layer 1's.
                    let of = layer.max(1);
                    let share = 1usize << (log_size - 1 - of);
                    let read = twiddles[of as usize - 1].further(share * subdomain);
                    // The last layer writes the subdomain's place.
                    let target = if layer == 0 {
                        evaluations.at(subdomain << log_size)
                    } else {
                        turn[to].at(0)
                    };
                    session.launch(kernel, &[target, from, read])?;
                    from = target;
                    to = 1 - to;
                }
            }
            Ok(())
        })();
        let mut held = held.into_iter();
        let evaluations = held.next();
        for buffer in held {
            session.release(buffer);
        }
        match (done, evaluations) {
            (Ok(()), Some(evaluations)) => Ok(evaluations),
            (done, evaluations) => {
                if let Some(buffer) = evaluations {
                    session.release(buffer);
                }
                Err(done.err().unwrap_or_else(|| "no buffer was taken".into()))
            }
        }
    }

    /// The proof library's `interpolate` for one column, on a card: the
    /// values are sent, every layer is a launch over all of them, and the
    /// coefficients are fetched.
    fn card_interpolate(
        &self,
        column: &mut Interpolation<'_>,
        card: &mut Card,
        threads: usize,
    ) -> Result<(), String> {
        let log_size = log_size_of(column.values.len(), "values to interpolate")?;
        if column.coefficients.len() != column.values.len() {
            return Err(format!(
                "{} places for the coefficients of {} values",
                column.coefficients.len(),
                column.values.len()
            ));
        }
        check_line(&column.line, log_size)?;
        if log_size <= NATURAL_LOG_SIZE {
            touch(column.coefficients, threads);
        }
        let session = &mut card::device()?.session_for(For::Transform)?;
        let made = self.device_interpolate(
            session,
            &mut card.sent,
            Read::Host(column.values),
            &column.line,
            column.inverse_size,
            log_size,
        )?;
        // The coefficients are kept with their vectors transposed: those of
        // a large column are fetched where the values were, which are
        // working space, and moved from there.
        let fetched = if log_size > NATURAL_LOG_SIZE {
            session.fetch(&made, 0, column.values)
        } else {
            session.fetch(&made, 0, column.coefficients)
        };
        session.release(made);
        fetched?;
        if log_size > NATURAL_LOG_SIZE {
            transpose(column.values, column.coefficients, log_size, threads);
        }
        self.transformed[1].fetch_add(1 << log_size, Ordering::Relaxed);
        self.device_work.fetch_add(1 << log_size, Ordering::Relaxed);
        Ok(())
    }

    /// The proof library's `evaluate_into` for one polynomial, on a card:
    /// the coefficients are sent, each of the smaller domains that the
    /// domain is made of is every layer launched, and the evaluations are
    /// fetched.
    fn card_evaluate(
        &self,
        column: &mut Evaluation<'_>,
        card: &mut Card,
        threads: usize,
    ) -> Result<(), String> {
        let log_size = log_size_of(column.coefficients.len(), "coefficients to evaluate")?;
        let domain_log_size = log_size_of(column.evaluations.len(), "evaluations")?;
        if domain_log_size < log_size {
            return Err(format!(
                "2^{log_size} coefficients for a domain of 2^{domain_log_size} points"
            ));
        }
        check_line(&column.line, domain_log_size)?;
        touch(column.evaluations, threads);
        let Card { sent, natural } = card;
        let natural = in_natural_order(column.coefficients, natural, log_size, threads);
        let session = &mut card::device()?.session_for(For::Transform)?;
        let made = self.device_evaluate(
            session,
            sent,
            Read::Host(natural),
            &column.line,
            log_size,
            domain_log_size,
            false,
        )?;
        let fetched = session.fetch(&made, 0, column.evaluations);
        session.release(made);
        fetched?;
        self.transformed[0].fetch_add(1 << domain_log_size, Ordering::Relaxed);
        self.device_work
            .fetch_add(1 << domain_log_size, Ordering::Relaxed);
        Ok(())
    }

    /// The proof library's `interpolate` for each of `columns`, on the
    /// device, one after another: each read where it is, and its
    /// coefficients left on the device as a column that stays there, in
    /// their natural order. Nothing is fetched.
    ///
    /// Every column must be of a size [`KernelPack::device_transforms`]
    /// says the device interpolates.
    pub fn interpolate_on_device(
        &self,
        columns: &[DeviceInterpolation<'_>],
    ) -> Result<Vec<CardColumn>, String> {
        let card = card::device()?;
        let mut shared = Card {
            sent: Vec::new(),
            natural: Vec::new(),
        };
        let mut made = Vec::with_capacity(columns.len());
        let done = columns.iter().try_for_each(|column| -> Result<(), String> {
            let n = column.values.rows();
            let log_size = log_size_of(n, "values to interpolate")?;
            if !self.card_transforms(Direction::Interpolate, log_size) {
                return Err(format!(
                    "the device has no kernels to interpolate 2^{log_size} values"
                ));
            }
            check_line(&column.line, log_size)?;
            // Asked where it is now, and held there until its kernels are
            // launched: a column of the call that was done before may have
            // been moved out for this one.
            let place = column.values.place(Layout::Held);
            let values = match &place {
                Place::Host(values) => Read::Host(values),
                Place::Card(pinned) => {
                    assert!(pinned.layout().is(Layout::Held, n));
                    Read::Card(pinned.address())
                }
            };
            let session = &mut card.session_for(For::Transform)?;
            resident::make_room(session, 4 * n)?;
            let buffer = self.device_interpolate(
                session,
                &mut shared.sent,
                values,
                &column.line,
                column.inverse_size,
                log_size,
            )?;
            made.push(CardColumn::keep(session, buffer, Layout::Natural));
            self.transformed[1].fetch_add(1 << log_size, Ordering::Relaxed);
            self.device_work.fetch_add(1 << log_size, Ordering::Relaxed);
            Ok(())
        });
        shared.release();
        done?;
        resident::settle(&mut card.session_for(For::Transform)?)?;
        card.failure()?;
        Ok(made)
    }

    /// The proof library's `evaluate_into` for each of `columns`, on the
    /// device, one after another: the coefficients read where they are,
    /// and the evaluations left on the device as a column that stays
    /// there. Nothing is fetched.
    ///
    /// Every polynomial must be of a size [`KernelPack::device_transforms`]
    /// says the device evaluates. One that is on the device is read there
    /// if it is in its natural order, as
    /// [`KernelPack::interpolate_on_device`] leaves one.
    pub fn evaluate_on_device(
        &self,
        columns: &[DeviceEvaluation<'_>],
        threads: usize,
    ) -> Result<Vec<CardColumn>, String> {
        let card = card::device()?;
        let mut shared = Card {
            sent: Vec::new(),
            natural: Vec::new(),
        };
        let mut made = Vec::with_capacity(columns.len());
        let done = columns.iter().try_for_each(|column| -> Result<(), String> {
            let n = column.coefficients.rows();
            let log_size = log_size_of(n, "coefficients to evaluate")?;
            let domain_log_size = column.domain_log_size;
            if !(log_size..=MAX_LOG_SIZE).contains(&domain_log_size) {
                return Err(format!(
                    "2^{log_size} coefficients for a domain of 2^{domain_log_size} points"
                ));
            }
            if !self.card_transforms(Direction::Evaluate, log_size) {
                return Err(format!(
                    "the device has no kernels to evaluate 2^{log_size} coefficients"
                ));
            }
            check_line(&column.line, domain_log_size)?;
            let Card { sent, natural } = &mut shared;
            // As for a column to interpolate: asked where it is now.
            let place = column.coefficients.place(Layout::Natural);
            let coefficients = match &place {
                Place::Host(held) => Read::Host(in_natural_order(held, natural, log_size, threads)),
                Place::Card(pinned) => {
                    assert!(pinned.layout().is(Layout::Natural, n));
                    Read::Card(pinned.address())
                }
            };
            let session = &mut card.session_for(For::Transform)?;
            let buffer = self.device_evaluate(
                session,
                sent,
                coefficients,
                &column.line,
                log_size,
                domain_log_size,
                true,
            )?;
            made.push(CardColumn::keep(session, buffer, Layout::Held));
            self.transformed[0].fetch_add(1 << domain_log_size, Ordering::Relaxed);
            self.device_work
                .fetch_add(1 << domain_log_size, Ordering::Relaxed);
            Ok(())
        });
        shared.release();
        done?;
        resident::settle(&mut card.session_for(For::Transform)?)?;
        card.failure()?;
        Ok(made)
    }

    /// Each column through a transform, by the device and the CPU's kernels
    /// at once.
    ///
    /// The columns a device has the kernels for are taken by the device one
    /// after another, the largest first, through `on_card`. The CPU's
    /// threads take columns from the other end, the smallest first, through
    /// `one`, and go on into the device's until the two meet, a few of
    /// those at a time: a device is one more worker, and a column waits for
    /// neither. `sizes` gives the
    /// size of a column's transform, and how many values the column is
    /// worth when threads are handed out.
    fn both<Column: Send>(
        &self,
        columns: &mut [Column],
        direction: Direction,
        sizes: impl Fn(&Column) -> (usize, usize) + Sync,
        threads: usize,
        on_card: impl Fn(&mut Column, &mut Card) -> Result<(), String> + Sync,
        one: impl Fn(&mut Column, usize, &mut Scratch) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        let fits = |column: &Column| {
            let size = sizes(column).0;
            size.is_power_of_two() && self.card_transforms(direction, size.ilog2())
        };
        if self.device_layers.is_empty() || !columns.iter().any(&fits) {
            return self.each(columns, |column| sizes(column).1, threads, one);
        }
        // The device's columns first, and of each kind the largest first.
        let mut order: Vec<usize> = (0..columns.len()).collect();
        order.sort_by_key(|&index| {
            let column = &columns[index];
            (!fits(column), std::cmp::Reverse(sizes(column).1))
        });
        let for_card = order.iter().filter(|&&index| fits(&columns[index])).count();
        let total: usize = columns.iter().map(|column| sizes(column).1).sum();
        let workers = threads
            .clamp(1, (total >> THREAD_LOG_VALUES).max(1))
            .min(columns.len());
        let within = (threads / workers).max(1);
        // Of the device's columns the CPU takes a few at a time, each on
        // several threads: were every thread to take one at once, the
        // device would be left the one it began with.
        let few = (threads / CARD_SHARE).clamp(1, workers);
        let within_the_cards = (threads / few).max(1);
        // The columns not yet taken: `order[ends.0..ends.1]`.
        let ends = std::sync::Mutex::new((0usize, order.len()));
        // The next column from one end, with whether it is one of the
        // device's. A thread of the CPU's that may not take the device's
        // columns is done when only those are left.
        let take = |from_the_front: bool, the_cards_too: bool| -> Option<(usize, bool)> {
            let mut ends = ends.lock().unwrap_or_else(|held| held.into_inner());
            if ends.0 >= ends.1 || (from_the_front && ends.0 >= for_card) {
                return None;
            }
            if from_the_front {
                ends.0 += 1;
                return Some((order[ends.0 - 1], true));
            }
            let the_cards = ends.1 - 1 < for_card;
            if the_cards && !the_cards_too {
                return None;
            }
            ends.1 -= 1;
            Some((order[ends.1], the_cards))
        };
        let shared = Shared(columns.as_mut_ptr());
        // SAFETY, for both uses: an index is below the number of columns
        // and is handed out once, from one end or the other: no two threads
        // hold the same column.
        let column_at = |index: usize| unsafe { &mut *shared.get().add(index) };
        // The device has its first column before a thread of the CPU's is
        // begun: the largest there is.
        let mut next = take(true, true);
        std::thread::scope(|scope| {
            let (take, column_at, one) = (&take, &column_at, &one);
            let cpu: Vec<_> = (0..workers)
                .map(|worker| {
                    scope.spawn(move || -> Result<(), String> {
                        let mut scratch = Scratch::new();
                        while let Some((index, the_cards)) = take(false, worker < few) {
                            let threads = if the_cards { within_the_cards } else { within };
                            one(column_at(index), threads, &mut scratch)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            // The card's columns on the thread that was called, which is
            // the same from one call to the next: a thread's first use of a
            // card costs a millisecond or two.
            let mut card = Card {
                sent: Vec::new(),
                natural: Vec::new(),
            };
            let mut done = Ok(());
            while let Some((index, _)) = next {
                done = on_card(column_at(index), &mut card);
                if done.is_err() {
                    break;
                }
                next = take(true, true);
            }
            card.release();
            for handle in cpu {
                done = done.and(handle.join().expect("a kernel's thread panicked"));
            }
            done
        })
    }

    /// Each column through `one`, as many at once as there are threads. With
    /// fewer columns than threads, each column's passes are shared between
    /// the threads that are left over.
    fn each<Column: Send>(
        &self,
        columns: &mut [Column],
        values: impl Fn(&Column) -> usize,
        threads: usize,
        one: impl Fn(&mut Column, usize, &mut Scratch) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        let total: usize = columns.iter().map(&values).sum();
        let threads = threads.clamp(1, (total >> THREAD_LOG_VALUES).max(1));
        let at_once = threads.min(columns.len());
        if at_once <= 1 {
            let mut scratch = Scratch::new();
            return columns
                .iter_mut()
                .try_for_each(|column| one(column, threads, &mut scratch));
        }
        let within = threads / at_once;
        // The largest first, so that the threads end near one another.
        let mut order: Vec<usize> = (0..columns.len()).collect();
        order.sort_by_key(|&index| std::cmp::Reverse(values(&columns[index])));
        let next = AtomicUsize::new(0);
        let shared = Shared(columns.as_mut_ptr());
        let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..at_once)
                .map(|_| {
                    let (next, order, one) = (&next, &order, &one);
                    scope.spawn(move || {
                        let columns = shared.get();
                        let mut scratch = Scratch::new();
                        loop {
                            let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed))
                            else {
                                return Ok(());
                            };
                            // SAFETY: `index` is below the number of
                            // columns, and each is handed out once: no two
                            // threads hold the same column.
                            let column = unsafe { &mut *columns.add(index) };
                            one(column, within, &mut scratch)?;
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a kernel's thread panicked"))
                .collect()
        });
        results.into_iter().collect()
    }

    /// The proof library's `interpolate` for each of `columns`, on up to
    /// `threads` threads.
    pub fn interpolate_columns(
        &self,
        columns: &mut [Interpolation<'_>],
        threads: usize,
    ) -> Result<(), String> {
        self.both(
            columns,
            Direction::Interpolate,
            |column| (column.values.len(), column.values.len()),
            threads,
            |column, card| self.card_interpolate(column, card, threads),
            |column, threads, scratch| self.interpolate_one(column, threads, scratch),
        )
    }

    /// The proof library's `evaluate_into` for each of `columns`, on up to
    /// `threads` threads.
    pub fn evaluate_columns(
        &self,
        columns: &mut [Evaluation<'_>],
        threads: usize,
    ) -> Result<(), String> {
        self.both(
            columns,
            Direction::Evaluate,
            |column| (column.coefficients.len(), column.evaluations.len()),
            threads,
            |column, card| self.card_evaluate(column, card, threads),
            |column, threads, scratch| self.evaluate_one(column, threads, scratch),
        )
    }
}

/// One column to interpolate on a device, where it is.
pub struct DeviceInterpolation<'a> {
    /// The evaluations on the domain, as [`Interpolation::values`]. They
    /// are read, and are left as they were.
    pub values: &'a dyn Placed,
    /// As [`Interpolation::line`].
    pub line: Vec<&'a [u32]>,
    /// As [`Interpolation::inverse_size`].
    pub inverse_size: u32,
}

/// One polynomial to evaluate on a device, where it is.
pub struct DeviceEvaluation<'a> {
    /// The coefficients: in the prover's memory in the order the proof
    /// library's SIMD backend keeps them in, or on the device in their
    /// natural order.
    pub coefficients: &'a dyn Placed,
    /// The size of the domain the evaluations are on, as a power of two:
    /// the size of the polynomial, or more.
    pub domain_log_size: u32,
    /// As [`Evaluation::line`].
    pub line: Vec<&'a [u32]>,
}

/// What a transform on a card reads: values that are sent to it, or values
/// that are there.
enum Read<'a> {
    Host(&'a [u32]),
    Card(card::Address),
}

/// A polynomial's coefficients in their natural order, which is how a
/// kernel reads them: as they are held, or moved into `natural` if they are
/// held with their vectors transposed.
fn in_natural_order<'a>(
    held: &'a [u32],
    natural: &'a mut Vec<u32>,
    log_size: u32,
    threads: usize,
) -> &'a [u32] {
    if log_size <= NATURAL_LOG_SIZE {
        return held;
    }
    natural.resize(held.len(), 0);
    transpose(held, natural, log_size, threads);
    natural
}

/// What the columns of one call share on a card. The card itself is this
/// thread's while a column is on it, and any thread's between two.
struct Card {
    /// The twiddles sent so far, by where the first of their slices is in
    /// the prover's memory and how many slices there are: columns of one
    /// domain are given the same slices, which are borrowed for the whole
    /// call. With each, where each layer's are on the card.
    sent: Vec<(Key, card::Buffer, Vec<card::Address>)>,
    /// A polynomial's coefficients in their natural order.
    natural: Vec<u32>,
}

/// Where a line's first slice is in the prover's memory, and how many
/// slices it has.
type Key = (*const u32, usize);

/// Where each layer's twiddles of `line` are on the card, from layer 1 up:
/// sent now, one slice after another, unless they were.
///
/// A kernel reads a layer's twiddles a few at a time, from places that are
/// whole numbers of them apart. Each slice begins at a multiple of its own
/// length, and so does a smaller domain's share of it: what is read
/// together lies together.
fn twiddles_on(
    sent: &mut Vec<(Key, card::Buffer, Vec<card::Address>)>,
    session: &mut card::Session<'_>,
    line: &[&[u32]],
) -> Result<Vec<card::Address>, String> {
    let key = (line[0].as_ptr(), line.len());
    if let Some((_, _, places)) = sent.iter().find(|(was, ..)| *was == key) {
        return Ok(places.clone());
    }
    let total: usize = line.iter().map(|slice| slice.len()).sum();
    let buffer = session.buffer(total)?;
    let mut places = Vec::with_capacity(line.len());
    let mut at = 0;
    for slice in line {
        assert_eq!(at % slice.len(), 0);
        session.send(&buffer, at, slice)?;
        places.push(buffer.at(at));
        at += slice.len();
    }
    sent.push((key, buffer, places.clone()));
    Ok(places)
}

impl Card {
    fn release(self) {
        if self.sent.is_empty() {
            return;
        }
        if let Ok(mut session) = card::device().and_then(card::Device::session) {
            for (_, buffer, _) in self.sent {
                session.release(buffer);
            }
        }
    }
}

/// Writes to every page of `values`, which are about to be fetched from a
/// card, on up to `threads` threads.
///
/// Memory that has only been asked for is given a page at a time as it is
/// first written. A copy from a card would be those first writes, one page
/// after another inside the driver, and for a large column that took longer
/// than the copy. Here they are many threads' at once.
pub(super) fn touch(values: &mut [u32], threads: usize) {
    // SAFETY: a slice borrowed uniquely is good for writing all of itself.
    unsafe { touch_unwritten(values.as_mut_ptr(), values.len(), threads) }
}

/// [`touch`] for memory that nothing has been written to yet.
///
/// # Safety
///
/// `values` is good for writing `len` words, which nothing else reads or
/// writes during the call.
pub(super) unsafe fn touch_unwritten(values: *mut u32, len: usize, threads: usize) {
    const PAGE: usize = 1 << 10;
    if len < PAGE << 6 {
        return;
    }
    let each = len.div_ceil(threads.clamp(1, 16)).next_multiple_of(PAGE);
    let values = Shared(values);
    std::thread::scope(|scope| {
        for from in (0..len).step_by(each) {
            scope.spawn(move || {
                let values = values.get();
                for page in (from..(from + each).min(len)).step_by(PAGE) {
                    // SAFETY: the caller's: a place inside the `len` words,
                    // and each thread has its own run of them.
                    unsafe { values.add(page).write(0) };
                }
            });
        }
    });
}

/// `from`'s vectors of 16 in `to`, each where the proof library's
/// `transpose_vecs` puts it: the same move takes coefficients from the order
/// they are kept in to their natural order, and back.
pub(super) fn transpose(from: &[u32], to: &mut [u32], log_size: u32, threads: usize) {
    let bits = log_size - VECTOR_LOG;
    let each = (to.len() / threads.clamp(1, 16)).next_multiple_of(1 << 12);
    std::thread::scope(|scope| {
        for (group, into) in to.chunks_mut(each).enumerate() {
            scope.spawn(move || {
                let first = group * each / VECTOR;
                for (index, vector) in into.chunks_exact_mut(VECTOR).enumerate() {
                    let at = transposed(first + index, bits) << VECTOR_LOG;
                    vector.copy_from_slice(&from[at..at + VECTOR]);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Twiddles are sent to a card once for the columns that share them,
    /// by where they are in the prover's memory. Two domains of one size
    /// share none: each column has its own domain's.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says. Without
    /// one there is no card to send them to.
    #[test]
    fn a_cards_twiddles_are_those_of_a_columns_own_domain() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        let mut seed = 77u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as u32) % ((1 << 31) - 1)
        };
        // A size from each side of where coefficients are kept transposed.
        for log_size in [9u32, 18] {
            let both = [Direction::Interpolate, Direction::Evaluate]
                .into_iter()
                .all(|direction| pack.card_transforms(direction, log_size));
            if !both {
                eprintln!("no device has the transforms of 2^{log_size} values: not run");
                continue;
            }
            let n = 1usize << log_size;
            let mut column = |len: usize| -> Vec<u32> { (0..len).map(|_| next()).collect() };
            let lines: Vec<Vec<Vec<u32>>> = (0..3)
                .map(|_| {
                    (0..log_size as usize - 1)
                        .map(|index| {
                            column(1 << (log_size as usize - 2 - index))
                                .iter()
                                .map(|t| 2 * t)
                                .collect()
                        })
                        .collect()
                })
                .collect();
            let values: Vec<Vec<u32>> = (0..3).map(|_| column(n)).collect();
            fn of(line: &[Vec<u32>]) -> Vec<&[u32]> {
                line.iter().map(Vec::as_slice).collect()
            }
            // Each column on the CPU's kernels, and all three on the card
            // with what they are sent shared between them.
            let mut card = Card {
                sent: Vec::new(),
                natural: Vec::new(),
            };
            let mut scratch = Scratch::new();
            let mut on_card = Vec::new();
            for (values, line) in values.iter().zip(&lines) {
                let (mut work, mut theirs) = (values.clone(), vec![0u32; n]);
                let mut column = Interpolation {
                    values: &mut work,
                    coefficients: &mut theirs,
                    line: of(line),
                    inverse_size: 3,
                };
                pack.interpolate_one(&mut column, 1, &mut scratch).unwrap();
                let (mut work, mut ours) = (values.clone(), vec![0u32; n]);
                let mut column = Interpolation {
                    values: &mut work,
                    coefficients: &mut ours,
                    line: of(line),
                    inverse_size: 3,
                };
                pack.card_interpolate(&mut column, &mut card, 1).unwrap();
                assert!(ours == theirs, "interpolating 2^{log_size} values");
                on_card.push(ours);
            }
            // One buffer of twiddles for each domain, and none sent twice.
            assert_eq!(card.sent.len(), 3);
            for (coefficients, line) in on_card.iter().zip(&lines).chain(on_card.iter().zip(&lines))
            {
                let mut theirs = vec![0u32; n];
                let mut column = Evaluation {
                    coefficients,
                    evaluations: &mut theirs,
                    line: of(line),
                };
                pack.evaluate_one(&mut column, 1, &mut scratch).unwrap();
                let mut ours = vec![0u32; n];
                let mut column = Evaluation {
                    coefficients,
                    evaluations: &mut ours,
                    line: of(line),
                };
                pack.card_evaluate(&mut column, &mut card, 1).unwrap();
                assert!(ours == theirs, "evaluating 2^{log_size} coefficients");
            }
            assert_eq!(card.sent.len(), 3);
            card.release();
        }
    }

    #[test]
    fn the_passes_of_a_transform_are_its_layers_once() {
        for log_size in MIN_FFT_LOG_SIZE..=MAX_LOG_SIZE {
            let passes = passes(log_size);
            let mut next = 0;
            for (index, pass) in passes.iter().enumerate() {
                assert_eq!(pass.first, next);
                assert!(pass.count >= 1);
                if index == 0 {
                    assert_eq!(pass.width_log(), 0);
                } else {
                    assert!(pass.width_log() >= VECTOR_LOG);
                    assert!(pass.first >= pass.width_log());
                }
                next += pass.count;
            }
            assert_eq!(next, log_size);
        }
    }

    #[test]
    fn transposing_twice_is_nothing_and_is_the_proof_librarys() {
        for bits in 1..=12u32 {
            let half = bits / 2;
            for index in 0..1usize << bits {
                let there = transposed(index, bits);
                assert_eq!(transposed(there, bits), index);
                // As `transpose_vecs` writes it: a, b and c from the top,
                // with a and c of `half` bits.
                let a = index >> (bits - half);
                let b = (index >> half) & ((1 << (bits & 1)) - 1);
                let c = index & ((1 << half) - 1);
                assert_eq!(there, (c << (bits - half)) | (b << half) | a);
            }
        }
    }
}
