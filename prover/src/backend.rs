//! Which of the proof library's backends a proof is made on.
//!
//! Stwo does its heavy arithmetic through a backend: a type that says how
//! columns are held and how each operation on them is done. This prover used
//! its SIMD backend alone. [`ProverBackend`] is what the prover asks of a
//! backend, so that it can be handed another.
//!
//! [`TinygradBackend`], behind the `tinygrad-backend` feature, is the other:
//! the backend of `docs/TINYGRAD_BACKEND.md`, whose operations are to be
//! kernels that tinygrad writes. It began as a **pass-through** that hands
//! every operation to the SIMD backend, holding its columns as that backend
//! does. Operations are replaced one at a time, by the kernels of a kernel
//! pack ([`crate::kernels`]). So far: the hashing of Merkle trees,
//! the FFT in both directions, the evaluation of a column at a point
//! outside its domain, FRI's quotients and folds, the lookup argument's
//! columns, and the constraints of a table whose pack has their kernels. A
//! proof made on it is byte for byte the SIMD backend's, which a test holds
//! it to.
//!
//! The kernels run on the CPU, or on the device the environment names: a
//! CUDA card, where the pack has a card's kernels beside the CPU's. The
//! backend is the same either way. It asks the pack for an operation, and
//! the pack does it where it has the kernels for it.
//!
//! Its columns of the base field are a type of its own, [`DeviceColumn`]:
//! in host memory, on the device, or both. A commitment's columns are
//! interpolated, extended and hashed on a device and left there, and what
//! comes back is the hashes. What follows a commitment reads them there
//! too: a column at a point, by weights the device makes and keeps, FRI's
//! quotient, and FRI's folds, each left on the device in its turn. A
//! table's constraints are evaluated there from its columns, and its
//! lookup columns are made there, all but the last one's running sum
//! (`docs/DEVICE_COLUMNS.md`). A column of a size the device has no
//! kernels for is in host memory, and is the CPU's kernels' as before.

use stwo::core::air::accumulation::PointEvaluationAccumulator;
use stwo::core::air::Component;
use stwo::core::circle::CirclePoint;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo::core::pcs::TreeVec;
use stwo::core::vcs_lifted::blake2_merkle::Blake2sMerkleChannel;
use stwo::core::ColumnVec;
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{BackendForChannel, Col};
use stwo::prover::poly::circle::{CircleEvaluation, PolyOps};
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::{ComponentProver, DomainEvaluationAccumulator, Trace};
use stwo_constraint_framework::{FrameworkComponent, FrameworkEval};

use crate::air::Bus;
use crate::prove::{logup_in_pairs, Entry};
use crate::util::trace::Evaluation;

/// A backend this prover can make a proof on.
///
/// The prover builds its columns once, as it always has: in host memory, as
/// the SIMD backend holds a column. It hands each to whichever backend is
/// asked for, which takes it as a column of its own. A backend's twiddles
/// are the SIMD backend's.
pub trait ProverBackend:
    BackendForChannel<Blake2sMerkleChannel> + PolyOps<Twiddles = Vec<u32>>
{
    /// The name the backend is chosen by.
    const NAME: &'static str;

    /// A column the prover built, as a column of this backend's. The column
    /// is moved, and nothing is copied.
    fn column(values: BaseColumn) -> Col<Self, BaseField>;

    /// An evaluation the prover built, as this backend holds one.
    fn evaluation(eval: Evaluation) -> CircleEvaluation<Self, BaseField, BitReversedOrder> {
        CircleEvaluation::new(eval.domain, Self::column(eval.values))
    }

    /// A table's component, with the table's claimed sum, as something this
    /// backend can evaluate the constraints of.
    fn component_prover<'a, E: FrameworkEval + Sync>(
        table: Table<'a, E>,
    ) -> Box<dyn ComponentProver<Self> + 'a>;

    /// The lookup argument's columns for a table of `2^log_size` rows, and
    /// the table's claimed sum: the entries batched two to a column in the
    /// order given, as the constraints' `finalize_logup_in_pairs` has them.
    /// `threads` is how many the backend may use for this table.
    ///
    /// The columns are the backend's own: it makes them, and they are
    /// committed as it holds them.
    fn lookup_columns(
        log_size: u32,
        entries: &[Entry],
        relation: &Bus,
        threads: usize,
    ) -> (
        ColumnVec<CircleEvaluation<Self, BaseField, BitReversedOrder>>,
        SecureField,
    ) {
        let _ = threads;
        let (columns, sum) = logup_in_pairs(log_size, entries, relation);
        (columns.into_iter().map(Self::evaluation).collect(), sum)
    }
}

impl ProverBackend for SimdBackend {
    const NAME: &'static str = "simd";

    fn column(values: BaseColumn) -> BaseColumn {
        values
    }

    fn component_prover<'a, E: FrameworkEval + Sync>(
        table: Table<'a, E>,
    ) -> Box<dyn ComponentProver<Self> + 'a> {
        Box::new(table)
    }
}

/// A table's component with the table's claimed sum beside it.
///
/// The constraint framework keeps a component's claimed sum to itself, and
/// a backend that evaluates the constraints by its own means has to be told
/// it. As a component this is the one it holds, in everything.
pub struct Table<'a, E: FrameworkEval> {
    pub component: &'a FrameworkComponent<E>,
    pub claimed_sum: SecureField,
}

impl<E: FrameworkEval> Component for Table<'_, E> {
    fn n_constraints(&self) -> usize {
        self.component.n_constraints()
    }

    fn max_constraint_log_degree_bound(&self) -> u32 {
        Component::max_constraint_log_degree_bound(self.component)
    }

    fn trace_log_degree_bounds(&self) -> TreeVec<ColumnVec<u32>> {
        self.component.trace_log_degree_bounds()
    }

    fn mask_points(
        &self,
        point: CirclePoint<SecureField>,
        max_log_degree_bound: u32,
    ) -> TreeVec<ColumnVec<Vec<CirclePoint<SecureField>>>> {
        self.component.mask_points(point, max_log_degree_bound)
    }

    fn preprocessed_column_indices(&self) -> ColumnVec<usize> {
        Component::preprocessed_column_indices(self.component)
    }

    fn evaluate_constraint_quotients_at_point(
        &self,
        point: CirclePoint<SecureField>,
        mask: &TreeVec<ColumnVec<Vec<SecureField>>>,
        evaluation_accumulator: &mut PointEvaluationAccumulator,
        max_log_degree_bound: u32,
    ) {
        self.component.evaluate_constraint_quotients_at_point(
            point,
            mask,
            evaluation_accumulator,
            max_log_degree_bound,
        );
    }
}

impl<E: FrameworkEval + Sync> ComponentProver<SimdBackend> for Table<'_, E> {
    fn evaluate_constraint_quotients_on_domain(
        &self,
        trace: &Trace<'_, SimdBackend>,
        evaluation_accumulator: &mut DomainEvaluationAccumulator<SimdBackend>,
    ) {
        self.component
            .evaluate_constraint_quotients_on_domain(trace, evaluation_accumulator);
    }
}

/// Which backend a model is prepared and proved on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    /// The proof library's SIMD backend: what this prover has always used.
    Simd,
    /// The tinygrad backend. See [`TinygradBackend`].
    #[cfg(feature = "tinygrad-backend")]
    Tinygrad,
}

/// The environment variable that chooses the backend: `simd`, which is what
/// it is when unset, or `tinygrad`.
pub const BACKEND_VARIABLE: &str = "TINYSTARK_BACKEND";

impl BackendChoice {
    /// The backend named, if this prover was built with it.
    pub fn named(name: &str) -> Result<Self, String> {
        match name {
            "simd" => Ok(Self::Simd),
            #[cfg(feature = "tinygrad-backend")]
            "tinygrad" => Ok(Self::Tinygrad),
            #[cfg(not(feature = "tinygrad-backend"))]
            "tinygrad" => Err(
                "this prover was built without the tinygrad backend (the Cargo feature \
                 `tinygrad-backend`)"
                    .into(),
            ),
            other => Err(format!(
                "unknown backend {other:?}: the backends are \"simd\" and \"tinygrad\""
            )),
        }
    }

    /// The backend the environment asks for: [`BACKEND_VARIABLE`], or the
    /// SIMD backend where it is not set.
    pub fn from_environment() -> Result<Self, String> {
        match std::env::var(BACKEND_VARIABLE) {
            Ok(name) => Self::named(&name).map_err(|why| format!("{BACKEND_VARIABLE}: {why}")),
            Err(std::env::VarError::NotPresent) => Ok(Self::Simd),
            Err(std::env::VarError::NotUnicode(_)) => {
                Err(format!("{BACKEND_VARIABLE} is not a backend's name"))
            }
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Simd => <SimdBackend as ProverBackend>::NAME,
            #[cfg(feature = "tinygrad-backend")]
            Self::Tinygrad => <TinygradBackend as ProverBackend>::NAME,
        }
    }
}

#[cfg(feature = "tinygrad-backend")]
mod column;

#[cfg(feature = "tinygrad-backend")]
pub use column::{DeviceColumn, HashColumn, WeightColumn};
#[cfg(feature = "tinygrad-backend")]
pub use tinygrad::{calls, TinygradBackend, KERNEL_PACK_VARIABLE};

#[cfg(feature = "tinygrad-backend")]
mod tinygrad {
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, RwLock, Weak};

    use serde::{Deserialize, Serialize};
    use stwo::core::air::Component;
    use stwo::core::channel::Blake2sChannel;
    use stwo::core::circle::{CirclePoint, CirclePointIndex, Coset};
    use stwo::core::constraints::{coset_vanishing, coset_vanishing_derivative};
    use stwo::core::fields::m31::BaseField;
    use stwo::core::fields::qm31::{SecureField, SECURE_EXTENSION_DEGREE};
    use stwo::core::pcs::quotients::{quotient_constants, ColumnSampleBatch};
    use stwo::core::pcs::TreeVec;
    use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
    use stwo::core::poly::line::LineDomain;
    use stwo::core::poly::utils::domain_line_twiddles_from_tree;
    use stwo::core::proof_of_work::GrindOps;
    use stwo::core::utils::bit_reverse;
    use stwo::core::vcs::blake2_hash::Blake2sHash;
    use stwo::core::vcs_lifted::blake2_merkle::{Blake2sMerkleChannel, Blake2sMerkleHasher};
    use stwo::core::vcs_lifted::verifier::PACKED_LEAF_SIZE;
    use stwo::core::ColumnVec;
    use stwo::prover::backend::simd::column::{BaseColumn, SecureColumn};
    use stwo::prover::backend::simd::domain::CircleDomainBitRevIterator;
    use stwo::prover::backend::simd::qm31::PackedSecureField;
    use stwo::prover::backend::simd::SimdBackend;
    use stwo::prover::backend::{Backend, BackendForChannel, Col, Column, ColumnOps};
    use stwo::prover::fri::FriOps;
    use stwo::prover::line::LineEvaluation;
    use stwo::prover::lookups::gkr_prover::{GkrMultivariatePolyOracle, GkrOps, Layer};
    use stwo::prover::lookups::mle::{Mle, MleOps};
    use stwo::prover::lookups::utils::UnivariatePoly;
    use stwo::prover::mempool::BaseColumnPool;
    use stwo::prover::pcs::quotient_ops::AccumulatedNumerators;
    use stwo::prover::poly::circle::{
        CircleCoefficients, CircleEvaluation, PolyOps, SecureEvaluation,
    };
    use stwo::prover::poly::twiddles::{TwiddleBuffer, TwiddleTree};
    use stwo::prover::poly::BitReversedOrder;
    use stwo::prover::secure_column::SecureColumnByCoords;
    use stwo::prover::vcs_lifted::ops::{MerkleOpsLifted, PackLeavesOps};
    use stwo::prover::EvaluationMode;
    use stwo::prover::{
        AccumulationOps, ComponentProver, DomainEvaluationAccumulator, Poly, QuotientOps, Trace,
    };
    use stwo_constraint_framework::{FrameworkComponent, FrameworkEval, PREPROCESSED_TRACE_IDX};

    use super::column::{DeviceColumn, DomainPoints, HashColumn, Lent, WeightColumn};
    use super::{logup_in_pairs, Bus, Entry, ProverBackend, Table};
    use crate::kernels::{words_of, Constraint, ConstraintValue, CONSTRAINT_LOG_ROWS};
    use crate::kernels::{CardColumn, DeviceQuotientTerm, WEIGHT_CONSTANTS};
    use crate::kernels::{DeviceConstraint, DeviceConstraintValue};
    use crate::kernels::{DeviceEvaluation, DeviceInterpolation, Direction, Placed};
    use crate::kernels::{Evaluation as KernelEvaluation, Interpolation, KernelPack};
    use crate::kernels::{Fold, QuotientTerm, MIN_SECURE_LOG_ROWS};
    use crate::kernels::{LookupEntry, LookupValue, Multiplicity, LOOKUP_ELEMENTS};
    use crate::kernels::{MIN_FFT_LOG_SIZE, MIN_INNER_PRODUCT_LOG_ROWS};
    use crate::prove::{Num, Val};
    use crate::symbols::Mask;
    use crate::util::threads::worker_threads;

    /// The tinygrad backend. By the kernels it was given: its Merkle trees
    /// are hashed, its columns are interpolated and evaluated, a column is
    /// evaluated at a point outside its domain, FRI's quotients are made
    /// and its layers folded, a table's lookup columns are made, and its
    /// constraints are evaluated where the pack has their kernels. Every
    /// other operation is still the SIMD backend's, on the column in host
    /// memory. A column of the base field is a [`DeviceColumn`], a layer of
    /// a tree's hashes a [`HashColumn`], and a point's weights, which are
    /// the one column of the extension field the proof library asks for, a
    /// [`WeightColumn`].
    #[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
    pub struct TinygradBackend;

    // -----------------------------------------------------------------------
    // The kernels the backend computes with
    // -----------------------------------------------------------------------

    /// The environment variable that names a kernel pack's directory, for a
    /// process that was not given its kernels another way. The pack's
    /// library is built into `build` inside it.
    pub const KERNEL_PACK_VARIABLE: &str = "TINYSTARK_KERNEL_PACK";

    // The proof library asks a backend for an operation by its type alone,
    // with nothing of the caller's to carry a pack in: the kernels are the
    // process's.
    static KERNELS: RwLock<Option<Arc<KernelPack>>> = RwLock::new(None);

    impl TinygradBackend {
        /// Gives the backend the kernels it computes with from here on, in
        /// place of any it had. Refuses a pack that lacks an operation the
        /// backend does with kernels.
        pub fn use_kernels(pack: KernelPack) -> Result<(), String> {
            Self::fit(&pack)?;
            *KERNELS.write().unwrap_or_else(|held| held.into_inner()) = Some(Arc::new(pack));
            Ok(())
        }

        /// Gives the backend `pack` unless it has kernels already. Of two
        /// threads that both opened a pack, the first's is the backend's
        /// from then on, for both: one's kernels never take the place of
        /// the other's in the middle of its work.
        fn use_kernels_if_none(pack: KernelPack) -> Result<(), String> {
            Self::fit(&pack)?;
            KERNELS
                .write()
                .unwrap_or_else(|held| held.into_inner())
                .get_or_insert_with(|| Arc::new(pack));
            Ok(())
        }

        /// Whether a pack has every operation the backend does with
        /// kernels.
        fn fit(pack: &KernelPack) -> Result<(), String> {
            let lacks = if !pack.has_blake2s() {
                "no BLAKE2s compression of a single row, which the tinygrad backend hashes with"
            } else if !pack.has_fft() {
                "not every layer of the FFT, which the tinygrad backend interpolates and \
                 evaluates with"
            } else if !pack.has_inner_product() {
                "not every inner product, which the tinygrad backend evaluates a column at a \
                 point with"
            } else if !pack.has_secure() {
                "not every kernel of FRI's quotients and folds, which the tinygrad backend \
                 makes them with"
            } else if !pack.has_lookup() {
                "not every kernel of the lookup argument's columns, which the tinygrad \
                 backend makes them with"
            } else {
                ""
            };
            if !lacks.is_empty() {
                return Err(format!(
                    "the kernel pack has {lacks}: write the kernels again"
                ));
            }
            Ok(())
        }

        /// The kernels the backend has, if it was given any.
        pub fn kernels() -> Option<Arc<KernelPack>> {
            KERNELS
                .read()
                .unwrap_or_else(|held| held.into_inner())
                .clone()
        }

        /// Sees that the backend has its kernels before a proof needs them:
        /// those it was given, or else the pack that
        /// [`KERNEL_PACK_VARIABLE`] names, opened now. With neither it says
        /// so. It does not go on with the SIMD backend's code in their
        /// place.
        pub fn ready() -> Result<(), String> {
            if Self::kernels().is_some() {
                return Ok(());
            }
            let named = match std::env::var(KERNEL_PACK_VARIABLE) {
                Ok(dir) if !dir.trim().is_empty() => dir,
                _ => {
                    return Err(format!(
                        "the tinygrad backend has no kernels. {KERNEL_PACK_VARIABLE} names the \
                         directory of a kernel pack: `python -m tinystark kernels <directory>` \
                         writes one, and so does setting a model up with backend=\"tinygrad\""
                    ))
                }
            };
            let dir = Path::new(&named);
            // With the kernels of the device the environment names, if it
            // names one.
            let pack = KernelPack::open_for_environment(dir, &dir.join("build"))
                .map_err(|why| format!("{KERNEL_PACK_VARIABLE}: {why}"))?;
            // Two threads may both have opened it: the first's is kept.
            Self::use_kernels_if_none(pack).map_err(|why| format!("{KERNEL_PACK_VARIABLE}: {why}"))
        }

        /// For this crate's own tests: the pack kept in the repository,
        /// unless the backend has kernels already.
        #[cfg(test)]
        pub(crate) fn use_test_kernels() {
            if Self::kernels().is_some() {
                return;
            }
            let here = Path::new(env!("CARGO_MANIFEST_DIR"));
            // On the device the environment names, if it names one: these
            // tests then hold that device's kernels to the SIMD backend's
            // proofs.
            let pack = KernelPack::open_for_environment(
                &here.join("tests/data/kernels"),
                &here.join("target/tmp/kernels-build"),
            )
            .unwrap();
            Self::use_kernels_if_none(pack).unwrap();
        }

        /// The kernels, for an operation that is done with them.
        fn kernels_for(operation: &str) -> Arc<KernelPack> {
            Self::kernels().unwrap_or_else(|| {
                panic!(
                    "{operation} on the tinygrad backend, which has no kernels: \
                     TinygradBackend::ready gives them before a proof is begun"
                )
            })
        }
    }

    /// A column of the extension field as the words the SIMD backend holds
    /// it in: for each 16 rows, their first coordinates, then their second,
    /// their third and their fourth.
    fn secure_words(column: &SecureColumn) -> &[u32] {
        const WORDS: usize = SECURE_EXTENSION_DEGREE << MIN_INNER_PRODUCT_LOG_ROWS;
        const {
            assert!(std::mem::size_of::<PackedSecureField>() == WORDS * std::mem::size_of::<u32>());
            assert!(std::mem::align_of::<PackedSecureField>() >= std::mem::align_of::<u32>());
        }
        // SAFETY: a packed value of the extension field is four vectors of
        // 16 `u32`, one for each coordinate, and nothing else: the size is
        // checked above, and a test of the kernels holds the order of the
        // coordinates to the SIMD backend's own sum.
        unsafe {
            std::slice::from_raw_parts(
                column.data.as_ptr().cast::<u32>(),
                column.data.len() * WORDS,
            )
        }
    }

    /// A new column of `len` values for the kernels to fill, as the SIMD
    /// backend makes one for its own FFT to fill: not written to here, so
    /// that the threads that fill it are the first to touch its memory.
    ///
    /// # Safety
    ///
    /// Every value must be written before any is read. The FFT's driver
    /// writes every place of what it is given, which its tests hold it to
    /// with buffers that are full of other values beforehand.
    unsafe fn unwritten(len: usize) -> DeviceColumn {
        // SAFETY: the caller's.
        unsafe { <DeviceColumn as Column<BaseField>>::uninitialized(len) }
    }

    /// The four coordinates of a column of the extension field, each as
    /// the words the SIMD backend holds it in.
    fn four(column: &SecureColumnByCoords<TinygradBackend>) -> [&[u32]; SECURE_EXTENSION_DEGREE] {
        column.columns.each_ref().map(DeviceColumn::words)
    }

    /// The same for a column that is written.
    fn four_mut(
        column: &mut SecureColumnByCoords<TinygradBackend>,
    ) -> [&mut [u32]; SECURE_EXTENSION_DEGREE] {
        column.columns.each_mut().map(DeviceColumn::words_mut)
    }

    /// The four coordinates of a column of the extension field, each where
    /// it is: for a driver that reads a column on a device.
    fn placed(
        column: &SecureColumnByCoords<TinygradBackend>,
    ) -> [&dyn Placed; SECURE_EXTENSION_DEGREE] {
        column.columns.each_ref().map(|one| one as &dyn Placed)
    }

    /// Four coordinates a driver left on a device, as a column of the
    /// extension field.
    fn left_on_device(
        made: [CardColumn; SECURE_EXTENSION_DEGREE],
    ) -> SecureColumnByCoords<TinygradBackend> {
        SecureColumnByCoords {
            columns: made.map(DeviceColumn::on_device),
        }
    }

    /// The coordinates of the points of the canonic domain of
    /// `2^log_size` points, in its bit-reversed order, by the SIMD
    /// backend's own walk of them: made once and shared by everything that
    /// is made from them, for as long as any of it is kept. With a device
    /// they are sent to it once, and kept there too, or lent to one whose
    /// memory is the host's.
    fn domain_points(log_size: u32, kernels: &KernelPack) -> Arc<DomainPoints> {
        static KNOWN: Mutex<BTreeMap<u32, Weak<DomainPoints>>> = Mutex::new(BTreeMap::new());
        // Held while they are made: a second point's weights for the same
        // domain wait for them here.
        let mut known = KNOWN.lock().unwrap_or_else(|held| held.into_inner());
        if let Some(points) = known.get(&log_size).and_then(Weak::upgrade) {
            return points;
        }
        let domain = CanonicCoset::new(log_size).circle_domain();
        // SAFETY: every vector of both is written below, before either is
        // read.
        let (mut x, mut y) = unsafe {
            (
                BaseColumn::uninitialized(domain.size()),
                BaseColumn::uninitialized(domain.size()),
            )
        };
        let walk = CircleDomainBitRevIterator::new(domain);
        let each = x.data.len().div_ceil(worker_threads().max(1)).max(1 << 10);
        std::thread::scope(|scope| {
            let runs = x.data.chunks_mut(each).zip(y.data.chunks_mut(each));
            for (run, (xs, ys)) in runs.enumerate() {
                let from = walk.start_at(run * each);
                scope.spawn(move || {
                    for ((x, y), point) in xs.iter_mut().zip(ys).zip(from) {
                        (*x, *y) = (point.x, point.y);
                    }
                });
            }
        });
        // Lent where the device's memory is the host's, and else sent.
        let kept = |host: BaseColumn| match kernels.device() {
            Some(_) => DeviceColumn::for_device(host, |words| {
                kernels
                    .keep_on_device(words)
                    .unwrap_or_else(|why| panic!("sending a domain's points to the device: {why}"))
            }),
            None => host.into(),
        };
        let points = Arc::new(DomainPoints {
            x: kept(x),
            y: kept(y),
        });
        known.retain(|_, points| points.strong_count() > 0);
        known.insert(log_size, Arc::downgrade(&points));
        points
    }

    /// A new column of the extension field for the kernels to fill.
    ///
    /// # Safety
    ///
    /// As [`unwritten`]: every value must be written before any is read.
    /// The drivers of FRI's kernels write every row of what they are given,
    /// which their tests hold them to with columns that are full of other
    /// values beforehand.
    unsafe fn unwritten_secure(len: usize) -> SecureColumnByCoords<TinygradBackend> {
        SecureColumnByCoords {
            // SAFETY: the caller's.
            columns: std::array::from_fn(|_| unsafe { unwritten(len) }),
        }
    }

    /// A value of the extension field as its four coordinates, each below
    /// P.
    fn coordinates(value: SecureField) -> [u32; SECURE_EXTENSION_DEGREE] {
        value.to_m31_array().map(|coordinate| coordinate.0)
    }

    type Simd = SimdBackend;
    type Evaluation<B> = CircleEvaluation<B, BaseField, BitReversedOrder>;

    // -----------------------------------------------------------------------
    // How often each operation is asked of the backend
    // -----------------------------------------------------------------------

    /// How often each operation has been asked of the tinygrad backend in
    /// this process. A test that two backends give the same proof says
    /// nothing if the second was never reached: these say that it was.
    pub mod calls {
        use super::{AtomicU64, Ordering};

        macro_rules! counters {
            ($($name:ident),* $(,)?) => {
                $(pub(in super::super) static $name: AtomicU64 = AtomicU64::new(0);)*

                /// Every operation by name, with how often it was called.
                pub fn snapshot() -> Vec<(&'static str, u64)> {
                    vec![$((stringify!($name), $name.load(Ordering::Relaxed))),*]
                }
            };
        }

        counters!(
            INTERPOLATE,
            INTERPOLATE_COLUMNS,
            EVAL_AT_POINT,
            BARYCENTRIC_WEIGHTS,
            BARYCENTRIC_EVAL_AT_POINT,
            EVAL_AT_POINT_BY_FOLDING,
            EXTEND,
            EVALUATE,
            EVALUATE_INTO,
            EVALUATE_POLYNOMIALS,
            PRECOMPUTE_TWIDDLES,
            SPLIT_AT_MID,
            ACCUMULATE_NUMERATORS,
            COMPUTE_QUOTIENTS_AND_COMBINE,
            FOLD_LINE,
            FOLD_CIRCLE_INTO_LINE,
            DECOMPOSE,
            ACCUMULATE,
            GENERATE_SECURE_POWERS,
            LIFT_AND_ACCUMULATE,
            BUILD_LEAVES,
            BUILD_NEXT_LAYER,
            PACK_LEAVES_INPUT,
            GRIND,
            BIT_REVERSE,
            CONSTRAINTS,
            // Not an operation: how many of the tables above had their
            // constraints left to the SIMD backend.
            CONSTRAINTS_BY_SIMD,
        );

        /// How often the operation of this name was called.
        pub fn of(name: &str) -> u64 {
            snapshot()
                .into_iter()
                .find(|(known, _)| *known == name)
                .map_or_else(|| panic!("no operation {name:?}"), |(_, count)| count)
        }
    }

    fn count(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    thread_local! {
        /// How many tables had their constraints evaluated on this thread
        /// by the kernels, and how many were left to the SIMD backend. The
        /// proof library asks for a proof's tables one after another on the
        /// thread that makes the proof, so a test reads its own proof's.
        static CONSTRAINT_TABLES: std::cell::Cell<(u64, u64)> =
            const { std::cell::Cell::new((0, 0)) };
    }

    impl TinygradBackend {
        /// How many tables' constraints this thread has had evaluated by
        /// the kernels, and how many it has left to the SIMD backend.
        pub fn constraint_tables() -> (u64, u64) {
            CONSTRAINT_TABLES.get()
        }
    }

    // -----------------------------------------------------------------------
    // The backend's values as the SIMD backend's
    // -----------------------------------------------------------------------
    //
    // An operation left to the SIMD backend is handed that backend's types.
    // A value that is owned is taken apart and put together again around
    // the column in host memory, which is moved. One that is borrowed is
    // lent: see [`Lent`]. One that is written has its columns taken out,
    // and put back when the SIMD backend is done.

    /// The twiddles as the SIMD backend's type of the same fields.
    ///
    /// Stwo's twiddle tree carries the backend as a parameter, and uses it
    /// only to name the type of the twiddles, which is `Vec<u32>` for both
    /// backends: the two are one generic type whose fields have identical
    /// types.
    fn twiddles_as_simd(twiddles: &TwiddleTree<TinygradBackend>) -> &TwiddleTree<Simd> {
        const {
            type Ours = TwiddleTree<TinygradBackend>;
            type Theirs = TwiddleTree<Simd>;
            assert!(std::mem::size_of::<Ours>() == std::mem::size_of::<Theirs>());
            assert!(std::mem::align_of::<Ours>() == std::mem::align_of::<Theirs>());
            assert!(
                std::mem::offset_of!(Ours, root_coset) == std::mem::offset_of!(Theirs, root_coset)
            );
            assert!(std::mem::offset_of!(Ours, twiddles) == std::mem::offset_of!(Theirs, twiddles));
            assert!(
                std::mem::offset_of!(Ours, itwiddles) == std::mem::offset_of!(Theirs, itwiddles)
            );
        }
        // SAFETY: one generic type instantiated twice, with fields of
        // identical types at the same places, which the lines above check
        // at compile time. The borrow is the same borrow. Rust does not
        // promise two such instantiations one layout; the compiler lays a
        // struct out from its fields' types alone, and a layout that
        // differed would fail the checks above.
        unsafe { &*std::ptr::from_ref(twiddles).cast::<TwiddleTree<Simd>>() }
    }

    fn lend_evaluation(eval: &Evaluation<TinygradBackend>) -> Lent<'_, Evaluation<Simd>> {
        // SAFETY: the column taken is moved into the evaluation returned.
        unsafe { Lent::of(|take| CircleEvaluation::new(eval.domain, take(eval.values.host()))) }
    }

    fn lend_coefficients(
        poly: &CircleCoefficients<TinygradBackend>,
    ) -> Lent<'_, CircleCoefficients<Simd>> {
        // SAFETY: the column taken is moved into the polynomial returned.
        unsafe { Lent::of(|take| CircleCoefficients::new(take(poly.coeffs.host()))) }
    }

    fn lend_secure(
        column: &SecureColumnByCoords<TinygradBackend>,
    ) -> Lent<'_, SecureColumnByCoords<Simd>> {
        // SAFETY: the four columns taken are moved into the one returned.
        unsafe {
            Lent::of(|take| SecureColumnByCoords {
                columns: column.columns.each_ref().map(|one| take(one.host())),
            })
        }
    }

    fn lend_secure_evaluation(
        eval: &SecureEvaluation<TinygradBackend, BitReversedOrder>,
    ) -> Lent<'_, SecureEvaluation<Simd, BitReversedOrder>> {
        // SAFETY: the four columns taken are moved into the evaluation
        // returned.
        unsafe {
            Lent::of(|take| {
                let columns = eval.values.columns.each_ref().map(|one| take(one.host()));
                SecureEvaluation::new(eval.domain, SecureColumnByCoords { columns })
            })
        }
    }

    fn lend_line(eval: &LineEvaluation<TinygradBackend>) -> Lent<'_, LineEvaluation<Simd>> {
        // SAFETY: the four columns taken are moved into the line returned.
        unsafe {
            Lent::of(|take| {
                let columns = eval.values.columns.each_ref().map(|one| take(one.host()));
                LineEvaluation::new(eval.domain(), SecureColumnByCoords { columns })
            })
        }
    }

    fn lend_poly(poly: &Poly<TinygradBackend>) -> Lent<'_, Poly<Simd>> {
        // SAFETY: the columns taken are moved into the polynomial returned.
        unsafe {
            Lent::of(|take| {
                Poly::new(
                    poly.coeffs
                        .as_ref()
                        .map(|kept| CircleCoefficients::new(take(kept.coeffs.host()))),
                    CircleEvaluation::new(poly.evals.domain, take(poly.evals.values.host())),
                )
            })
        }
    }

    /// `with` on a column of the extension field as the SIMD backend's, to
    /// be written: its four columns are taken out for it and put back
    /// after, whether `with` returns or not.
    fn with_simd_mut<R>(
        column: &mut SecureColumnByCoords<TinygradBackend>,
        with: impl FnOnce(&mut SecureColumnByCoords<Simd>) -> R,
    ) -> R {
        struct PutBack<'a> {
            ours: &'a mut SecureColumnByCoords<TinygradBackend>,
            theirs: SecureColumnByCoords<Simd>,
        }
        impl Drop for PutBack<'_> {
            fn drop(&mut self) {
                for (ours, theirs) in self.ours.columns.iter_mut().zip(&mut self.theirs.columns) {
                    std::mem::swap(ours.host_mut(), theirs);
                }
            }
        }
        let none = || BaseColumn {
            data: Vec::new(),
            length: 0,
        };
        let theirs = SecureColumnByCoords {
            columns: column
                .columns
                .each_mut()
                .map(|one| std::mem::replace(one.host_mut(), none())),
        };
        let mut taken = PutBack {
            ours: column,
            theirs,
        };
        with(&mut taken.theirs)
    }

    fn evaluation_to_simd(eval: Evaluation<TinygradBackend>) -> Evaluation<Simd> {
        CircleEvaluation::new(eval.domain, eval.values.into_host())
    }

    fn evaluation_from_simd(eval: Evaluation<Simd>) -> Evaluation<TinygradBackend> {
        CircleEvaluation::new(eval.domain, eval.values.into())
    }

    fn coefficients_to_simd(poly: CircleCoefficients<TinygradBackend>) -> CircleCoefficients<Simd> {
        CircleCoefficients::new(poly.coeffs.into_host())
    }

    fn coefficients_from_simd(
        poly: CircleCoefficients<Simd>,
    ) -> CircleCoefficients<TinygradBackend> {
        CircleCoefficients::new(poly.coeffs.into())
    }

    fn secure_to_simd(column: SecureColumnByCoords<TinygradBackend>) -> SecureColumnByCoords<Simd> {
        SecureColumnByCoords {
            columns: column.columns.map(DeviceColumn::into_host),
        }
    }

    fn secure_from_simd(
        column: SecureColumnByCoords<Simd>,
    ) -> SecureColumnByCoords<TinygradBackend> {
        SecureColumnByCoords {
            columns: column.columns.map(DeviceColumn::from),
        }
    }

    fn secure_evaluation_from_simd(
        eval: SecureEvaluation<Simd, BitReversedOrder>,
    ) -> SecureEvaluation<TinygradBackend, BitReversedOrder> {
        SecureEvaluation::new(eval.domain, secure_from_simd(eval.values))
    }

    fn line_from_simd(eval: LineEvaluation<Simd>) -> LineEvaluation<TinygradBackend> {
        LineEvaluation::new(eval.domain(), secure_from_simd(eval.values))
    }

    // -----------------------------------------------------------------------
    // Columns
    // -----------------------------------------------------------------------

    impl ColumnOps<BaseField> for TinygradBackend {
        type Column = DeviceColumn;

        fn bit_reverse_column(column: &mut Self::Column) {
            count(&calls::BIT_REVERSE);
            <Simd as ColumnOps<BaseField>>::bit_reverse_column(column.host_mut());
        }
    }

    impl ColumnOps<SecureField> for TinygradBackend {
        type Column = WeightColumn;

        fn bit_reverse_column(column: &mut Self::Column) {
            count(&calls::BIT_REVERSE);
            <Simd as ColumnOps<SecureField>>::bit_reverse_column(column.host_mut());
        }
    }

    impl ColumnOps<Blake2sHash> for TinygradBackend {
        type Column = HashColumn;

        fn bit_reverse_column(column: &mut Self::Column) {
            count(&calls::BIT_REVERSE);
            <Simd as ColumnOps<Blake2sHash>>::bit_reverse_column(column.hashes_mut());
        }
    }

    // -----------------------------------------------------------------------
    // Polynomials
    // -----------------------------------------------------------------------

    /// The FFT in both directions and the evaluation at a point from a
    /// column's values are by the pack's kernels: see [`crate::kernels`].
    /// A column of fewer than 2^5 values the SIMD backend does a value at a
    /// time, with no FFT of its own, and those are left to it.
    impl PolyOps for TinygradBackend {
        type Twiddles = Vec<u32>;

        fn interpolate(
            eval: Evaluation<Self>,
            itwiddles: &TwiddleTree<Self>,
        ) -> CircleCoefficients<Self> {
            count(&calls::INTERPOLATE);
            interpolate_with_kernels(vec![eval], itwiddles)
                .pop()
                .expect("one column in, one out")
        }

        fn interpolate_columns(
            columns: Vec<Evaluation<Self>>,
            twiddles: &TwiddleTree<Self>,
        ) -> Vec<CircleCoefficients<Self>> {
            count(&calls::INTERPOLATE_COLUMNS);
            interpolate_with_kernels(columns, twiddles)
        }

        fn eval_at_point(
            poly: &CircleCoefficients<Self>,
            point: CirclePoint<SecureField>,
        ) -> SecureField {
            count(&calls::EVAL_AT_POINT);
            Simd::eval_at_point(&lend_coefficients(poly), point)
        }

        /// A point's weights for a domain. Where the device has the
        /// kernels they are made there, from the domain's points, and left
        /// there for the columns that are summed with them. Otherwise they
        /// are the SIMD backend's, in host memory.
        fn barycentric_weights(
            coset: CanonicCoset,
            p: CirclePoint<SecureField>,
        ) -> Col<Self, SecureField> {
            count(&calls::BARYCENTRIC_WEIGHTS);
            let log_size = coset.log_size();
            let rows = 1usize << log_size;
            // A domain of one of the SIMD backend's vectors has its weights
            // made another way by that backend, a point at a time.
            let on_device = log_size > MIN_INNER_PRODUCT_LOG_ROWS
                && Self::kernels().is_some_and(|kernels| kernels.device_weights(rows));
            if !on_device {
                return Simd::barycentric_weights(coset, p).into();
            }
            let kernels = Self::kernels_for("making a point's weights");
            let points = domain_points(log_size, &kernels);
            // What every weight of the domain is a multiple of, as the SIMD
            // backend makes it: the domain's vanishing polynomial at the
            // point, over its derivative's part at the domain's first point.
            let first = coset.circle_domain().at(0).into_ef::<SecureField>();
            let derivative = coset_vanishing_derivative(
                Coset::new(CirclePointIndex::generator(), log_size),
                first,
            );
            let scale = coset_vanishing(coset.coset, p) / (-(first.y + first.y) * derivative);
            let mut constants = [0u32; WEIGHT_CONSTANTS];
            for (into, value) in constants
                .chunks_exact_mut(SECURE_EXTENSION_DEGREE)
                .zip([p.x, p.y, scale])
            {
                into.copy_from_slice(&coordinates(value));
            }
            let (weights, log_block) = kernels
                .weights_on_device(&points.x, &points.y, constants, rows)
                .unwrap_or_else(|why| panic!("making a point's weights: {why}"));
            WeightColumn::on_device(weights, log_block, points)
        }

        /// The sum of the column's values times the weights, as the SIMD
        /// backend has it: over whole vectors of 16, a column of fewer
        /// values with what its vector is filled out with.
        fn barycentric_eval_at_point(
            evals: &Evaluation<Self>,
            weights: &Col<Self, SecureField>,
        ) -> SecureField {
            count(&calls::BARYCENTRIC_EVAL_AT_POINT);
            // Weights a device made are on the device, and the column is
            // summed with them there, where it is. Weights the device had
            // no room to keep are summed with as the SIMD backend's are,
            // below: they are not sent back for every column.
            let there = weights
                .device()
                .filter(|on_device| on_device.weights.is_on_device());
            if let Some(on_device) = there {
                let rows = evals.domain.size();
                assert!(
                    rows <= evals.values.len() && rows == weights.len(),
                    "evaluating at a point: fewer values or weights than the domain has points"
                );
                let sum = Self::kernels_for("evaluating at a point")
                    .inner_product_on_device(
                        &evals.values,
                        &on_device.weights,
                        on_device.log_block,
                        rows,
                    )
                    .unwrap_or_else(|why| panic!("evaluating at a point: {why}"));
                // The kernel's four values are below P: a field element each.
                return SecureField::from_m31_array(sum.map(BaseField::from_u32_unchecked));
            }
            let weights = weights.host();
            let vectors = evals
                .domain
                .size()
                .div_ceil(1 << MIN_INNER_PRODUCT_LOG_ROWS);
            let held = &evals.values.host().data;
            assert!(
                vectors <= held.len() && vectors <= weights.data.len(),
                "evaluating at a point: fewer values or weights than the domain has points"
            );
            let values: &[u32] = {
                let held = &held[..vectors];
                const {
                    assert!(
                        std::mem::size_of::<stwo::prover::backend::simd::m31::PackedBaseField>()
                            == std::mem::size_of::<u32>() << MIN_INNER_PRODUCT_LOG_ROWS
                    );
                }
                // SAFETY: a packed value is one vector of 16 `u32` and
                // nothing else, so as many of them are 16 times as many
                // words, for the same borrow.
                unsafe {
                    std::slice::from_raw_parts(
                        held.as_ptr().cast::<u32>(),
                        vectors << MIN_INNER_PRODUCT_LOG_ROWS,
                    )
                }
            };
            let weights = &secure_words(weights)[..values.len() * SECURE_EXTENSION_DEGREE];
            let sum = Self::kernels_for("evaluating at a point")
                .inner_product(values, weights)
                .unwrap_or_else(|why| panic!("evaluating at a point: {why}"));
            // The kernel's four values are below P: a field element each.
            SecureField::from_m31_array(sum.map(BaseField::from_u32_unchecked))
        }

        fn eval_at_point_by_folding(
            evals: &Evaluation<Self>,
            point: CirclePoint<SecureField>,
            twiddles: &TwiddleTree<Self>,
        ) -> SecureField {
            count(&calls::EVAL_AT_POINT_BY_FOLDING);
            Simd::eval_at_point_by_folding(
                &lend_evaluation(evals),
                point,
                twiddles_as_simd(twiddles),
            )
        }

        fn extend(poly: &CircleCoefficients<Self>, log_size: u32) -> CircleCoefficients<Self> {
            count(&calls::EXTEND);
            coefficients_from_simd(Simd::extend(&lend_coefficients(poly), log_size))
        }

        fn evaluate(
            poly: &CircleCoefficients<Self>,
            domain: CircleDomain,
            twiddles: &TwiddleTree<Self>,
        ) -> Evaluation<Self> {
            count(&calls::EVALUATE);
            // SAFETY: the kernels write all of the buffer, and so does the
            // SIMD backend for a polynomial it is left.
            let buffer = unsafe { unwritten(domain.size()) };
            evaluate_with_kernels(vec![(poly, domain, buffer)], twiddles)
                .pop()
                .expect("one polynomial in, one evaluation out")
        }

        fn evaluate_into(
            poly: &CircleCoefficients<Self>,
            domain: CircleDomain,
            twiddles: &TwiddleTree<Self>,
            buffer: Col<Self, BaseField>,
        ) -> Evaluation<Self> {
            count(&calls::EVALUATE_INTO);
            evaluate_with_kernels(vec![(poly, domain, buffer)], twiddles)
                .pop()
                .expect("one polynomial in, one evaluation out")
        }

        /// Every polynomial on its domain, `2^log_blowup_factor` times its
        /// size, as one batch for the kernels. The buffers are taken from
        /// the pool, as the proof library's own version takes them.
        fn evaluate_polynomials(
            polynomials: ColumnVec<CircleCoefficients<Self>>,
            log_blowup_factor: u32,
            twiddles: &TwiddleTree<Self>,
            store_polynomials_coefficients: bool,
            pool: &BaseColumnPool<Self>,
        ) -> Vec<Poly<Self>>
        where
            Self: Backend,
        {
            count(&calls::EVALUATE_POLYNOMIALS);
            let asked = polynomials
                .iter()
                .map(|poly| {
                    let log_size = poly.log_size() + log_blowup_factor;
                    let domain = CanonicCoset::new(log_size).circle_domain();
                    (poly, domain, pool.take_or_alloc(log_size))
                })
                .collect();
            let evaluations = evaluate_with_kernels(asked, twiddles);
            polynomials
                .into_iter()
                .zip(evaluations)
                .map(|(poly, evals)| {
                    Poly::new(store_polynomials_coefficients.then_some(poly), evals)
                })
                .collect()
        }

        fn precompute_twiddles(coset: Coset) -> TwiddleTree<Self> {
            count(&calls::PRECOMPUTE_TWIDDLES);
            let simd = Simd::precompute_twiddles(coset);
            TwiddleTree {
                root_coset: simd.root_coset,
                twiddles: simd.twiddles,
                itwiddles: simd.itwiddles,
            }
        }

        fn split_at_mid(
            poly: CircleCoefficients<Self>,
        ) -> (CircleCoefficients<Self>, CircleCoefficients<Self>) {
            count(&calls::SPLIT_AT_MID);
            let (left, right) = Simd::split_at_mid(coefficients_to_simd(poly));
            (coefficients_from_simd(left), coefficients_from_simd(right))
        }
    }

    /// Each column interpolated: the proof library's `interpolate`, for many
    /// at once. One of fewer than 2^5 values is the SIMD backend's to do.
    ///
    /// A column of a size the device interpolates is interpolated there,
    /// read where it is, and its coefficients are left there. The others
    /// are the CPU's kernels', at the same time.
    fn interpolate_with_kernels(
        columns: Vec<Evaluation<TinygradBackend>>,
        twiddles: &TwiddleTree<TinygradBackend>,
    ) -> Vec<CircleCoefficients<TinygradBackend>> {
        let kernels = TinygradBackend::kernels_for("interpolating");
        // Each column with where its coefficients go: a new column for the
        // CPU's kernels to fill, or nowhere yet, for the device's and for
        // the SIMD backend's.
        let mut columns: Vec<(Evaluation<TinygradBackend>, Option<DeviceColumn>)> = columns
            .into_iter()
            .map(|eval| {
                let log_size = eval.domain.log_size();
                let by_the_cpus = log_size >= MIN_FFT_LOG_SIZE
                    && !kernels.device_transforms(Direction::Interpolate, log_size);
                // SAFETY: the kernels write all of it below, or stop the
                // process with what went wrong.
                let made = by_the_cpus.then(|| unsafe { unwritten(eval.values.len()) });
                (eval, made)
            })
            .collect();
        let mut asked: Vec<Interpolation<'_>> = Vec::new();
        let mut of_the_device: Vec<DeviceInterpolation<'_>> = Vec::new();
        for (eval, made) in &mut columns {
            let domain = eval.domain;
            if domain.log_size() < MIN_FFT_LOG_SIZE {
                continue;
            }
            let line = domain_line_twiddles_from_tree(domain, &twiddles.itwiddles);
            let inverse_size = BaseField::from(domain.size()).inverse().0;
            match made {
                Some(made) => asked.push(Interpolation {
                    values: eval.values.words_mut(),
                    coefficients: made.words_mut(),
                    line,
                    inverse_size,
                }),
                None => of_the_device.push(DeviceInterpolation {
                    values: &eval.values,
                    line,
                    inverse_size,
                }),
            }
        }
        // The device's columns on the thread that was called, and the
        // CPU's on its own threads meanwhile.
        let (by_the_cpus, on_the_device) = std::thread::scope(|scope| {
            let (kernels, asked) = (&kernels, &mut asked);
            let cpus = (!asked.is_empty())
                .then(|| scope.spawn(move || kernels.interpolate_columns(asked, worker_threads())));
            let on_the_device = if of_the_device.is_empty() {
                Ok(Vec::new())
            } else {
                kernels.interpolate_on_device(&of_the_device)
            };
            let by_the_cpus = cpus.map_or(Ok(()), |cpus| {
                cpus.join().expect("a kernel's thread panicked")
            });
            (by_the_cpus, on_the_device)
        });
        by_the_cpus.unwrap_or_else(|why| panic!("interpolating: {why}"));
        let mut on_the_device = on_the_device
            .unwrap_or_else(|why| panic!("interpolating: {why}"))
            .into_iter();
        drop((asked, of_the_device));
        columns
            .into_iter()
            .map(|(eval, made)| match made {
                Some(made) => CircleCoefficients::new(made),
                None if eval.domain.log_size() < MIN_FFT_LOG_SIZE => coefficients_from_simd(
                    Simd::interpolate(evaluation_to_simd(eval), twiddles_as_simd(twiddles)),
                ),
                None => CircleCoefficients::new(DeviceColumn::on_device(
                    on_the_device.next().expect("a column for each asked for"),
                )),
            })
            .collect()
    }

    /// Each polynomial evaluated on its domain into its buffer: the proof
    /// library's `evaluate_into`, for many at once. One of fewer than 2^5
    /// coefficients is the SIMD backend's to do.
    ///
    /// A polynomial of a size the device evaluates is evaluated there, read
    /// where it is, and its evaluations are left there: its buffer is not
    /// written. The others are the CPU's kernels', at the same time.
    fn evaluate_with_kernels(
        mut asked: Vec<(
            &CircleCoefficients<TinygradBackend>,
            CircleDomain,
            DeviceColumn,
        )>,
        twiddles: &TwiddleTree<TinygradBackend>,
    ) -> Vec<Evaluation<TinygradBackend>> {
        let kernels = TinygradBackend::kernels_for("evaluating");
        let on_device = |poly: &CircleCoefficients<TinygradBackend>| {
            poly.log_size() >= MIN_FFT_LOG_SIZE
                && kernels.device_transforms(Direction::Evaluate, poly.log_size())
        };
        let mut columns: Vec<KernelEvaluation<'_>> = Vec::new();
        let mut of_the_device: Vec<DeviceEvaluation<'_>> = Vec::new();
        for (poly, domain, buffer) in &mut asked {
            // What the SIMD backend asks of them.
            assert!(
                domain.log_size() >= poly.log_size(),
                "Can only evaluate on larger domains"
            );
            assert_eq!(buffer.len(), domain.size());
            if poly.log_size() < MIN_FFT_LOG_SIZE {
                continue;
            }
            let line = domain_line_twiddles_from_tree(*domain, &twiddles.twiddles);
            if on_device(poly) {
                of_the_device.push(DeviceEvaluation {
                    coefficients: &poly.coeffs,
                    domain_log_size: domain.log_size(),
                    line,
                });
            } else {
                columns.push(KernelEvaluation {
                    coefficients: poly.coeffs.words(),
                    evaluations: buffer.words_mut(),
                    line,
                });
            }
        }
        let (by_the_cpus, on_the_device) = std::thread::scope(|scope| {
            let (kernels, columns) = (&kernels, &mut columns);
            let cpus = (!columns.is_empty())
                .then(|| scope.spawn(move || kernels.evaluate_columns(columns, worker_threads())));
            let on_the_device = if of_the_device.is_empty() {
                Ok(Vec::new())
            } else {
                kernels.evaluate_on_device(&of_the_device, worker_threads())
            };
            let by_the_cpus = cpus.map_or(Ok(()), |cpus| {
                cpus.join().expect("a kernel's thread panicked")
            });
            (by_the_cpus, on_the_device)
        });
        by_the_cpus.unwrap_or_else(|why| panic!("evaluating: {why}"));
        let mut on_the_device = on_the_device
            .unwrap_or_else(|why| panic!("evaluating: {why}"))
            .into_iter();
        drop((columns, of_the_device));
        asked
            .into_iter()
            .map(|(poly, domain, buffer)| {
                if poly.log_size() < MIN_FFT_LOG_SIZE {
                    evaluation_from_simd(Simd::evaluate_into(
                        &lend_coefficients(poly),
                        domain,
                        twiddles_as_simd(twiddles),
                        buffer.into_host(),
                    ))
                } else if on_device(poly) {
                    let made = on_the_device.next().expect("a column for each asked for");
                    CircleEvaluation::new(domain, DeviceColumn::on_device(made))
                } else {
                    CircleEvaluation::new(domain, buffer)
                }
            })
            .collect()
    }

    // -----------------------------------------------------------------------
    // Quotients, FRI and accumulation
    // -----------------------------------------------------------------------

    impl QuotientOps for TinygradBackend {
        /// For each sample point, its columns each times a value of the
        /// extension field, summed by the kernels over the rows of the
        /// columns' first coset: `sum of (c value - b)`, as the proof
        /// library makes it. The line's coefficients are the proof
        /// library's own. A domain of fewer than 2^4 rows is the SIMD
        /// backend's to do, which hands it on in turn. Where a device has
        /// the kernels, each column is read where it is and the sums are
        /// left on the device.
        fn accumulate_numerators(
            columns: &[&Evaluation<Self>],
            sample_batches: &[ColumnSampleBatch],
            accumulated_numerators_vec: &mut Vec<AccumulatedNumerators<Self>>,
            log_blowup_factor: u32,
        ) {
            count(&calls::ACCUMULATE_NUMERATORS);
            let (subdomain, _) = columns[0].domain.split(log_blowup_factor);
            if subdomain.log_size() < MIN_SECURE_LOG_ROWS {
                // The SIMD backend adds to the end of the list it is given
                // and reads none of it: it is given an empty one, whose
                // entries are then moved over.
                let mut made = Vec::new();
                let lent: Vec<_> = columns.iter().map(|one| lend_evaluation(one)).collect();
                let lent: Vec<&Evaluation<Simd>> = lent.iter().map(|one| &**one).collect();
                Simd::accumulate_numerators(&lent, sample_batches, &mut made, log_blowup_factor);
                accumulated_numerators_vec.extend(made.into_iter().map(|acc| {
                    AccumulatedNumerators {
                        sample_point: acc.sample_point,
                        partial_numerators_acc: secure_from_simd(acc.partial_numerators_acc),
                        first_linear_term_acc: acc.first_linear_term_acc,
                    }
                }));
                return;
            }
            let kernels = TinygradBackend::kernels_for("accumulating numerators");
            let constants = quotient_constants(sample_batches);
            // On the device where it has the kernels: each column read
            // where it is, and the sums left there.
            let on_device = kernels.device_numerators(subdomain.size());
            for (batch, lines) in sample_batches.iter().zip(constants.line_coeffs) {
                assert_eq!(batch.cols_vals_randpows.len(), lines.len());
                let of_the_batch = batch
                    .cols_vals_randpows
                    .iter()
                    .map(|sample| &columns[sample.column_index].values);
                let by: Vec<_> = lines.iter().map(|(_, _, c)| coordinates(*c)).collect();
                // Every column's `- b` at once: what the sum starts from.
                let start = coordinates(-lines.iter().map(|(_, b, _)| b).sum::<SecureField>());
                let sums = if on_device {
                    let taken: Vec<&dyn Placed> =
                        of_the_batch.map(|column| column as &dyn Placed).collect();
                    left_on_device(
                        kernels
                            .accumulate_numerators_on_device(&taken, &by, start, subdomain.size())
                            .unwrap_or_else(|why| panic!("accumulating numerators: {why}")),
                    )
                } else {
                    let taken: Vec<&[u32]> = of_the_batch.map(DeviceColumn::words).collect();
                    // SAFETY: the kernels write every row of it, or stop the
                    // process with what went wrong.
                    let mut sums = unsafe { unwritten_secure(subdomain.size()) };
                    kernels
                        .accumulate_numerators(
                            &taken,
                            &by,
                            start,
                            four_mut(&mut sums),
                            worker_threads(),
                        )
                        .unwrap_or_else(|why| panic!("accumulating numerators: {why}"));
                    sums
                };
                accumulated_numerators_vec.push(AccumulatedNumerators {
                    sample_point: batch.point,
                    partial_numerators_acc: sums,
                    first_linear_term_acc: lines.iter().map(|(a, ..)| a).sum(),
                });
            }
        }

        /// FRI's quotient on the lifting domain: on its first coset, each
        /// sample point's numerators over its denominator, summed by the
        /// kernels; then each coordinate interpolated there and evaluated
        /// on the whole domain, by the FFT's kernels. The first coset's
        /// points are the SIMD backend's own. A first coset of fewer than
        /// 2^5 rows is that backend's to do. Where a device has the
        /// kernels, the numerators are read where they are, and the
        /// quotient is made and left there.
        fn compute_quotients_and_combine(
            accs: Vec<AccumulatedNumerators<Self>>,
            lifting_log_size: u32,
            log_blowup_factor: u32,
            twiddles: &TwiddleTree<Self>,
        ) -> SecureEvaluation<Self, BitReversedOrder> {
            count(&calls::COMPUTE_QUOTIENTS_AND_COMBINE);
            let domain = CanonicCoset::new(lifting_log_size).circle_domain();
            let (subdomain, _) = domain.split(log_blowup_factor);
            if subdomain.log_size() < MIN_FFT_LOG_SIZE.max(MIN_SECURE_LOG_ROWS) {
                let accs = accs
                    .into_iter()
                    .map(|acc| AccumulatedNumerators {
                        sample_point: acc.sample_point,
                        partial_numerators_acc: secure_to_simd(acc.partial_numerators_acc),
                        first_linear_term_acc: acc.first_linear_term_acc,
                    })
                    .collect();
                return secure_evaluation_from_simd(Simd::compute_quotients_and_combine(
                    accs,
                    lifting_log_size,
                    log_blowup_factor,
                    twiddles_as_simd(twiddles),
                ));
            }
            let kernels = TinygradBackend::kernels_for("computing quotients");
            let rows = subdomain.size();
            // What a kernel takes of a sample point.
            let constants_of = |acc: &AccumulatedNumerators<Self>| {
                // The point is `(px, py)`, each `real + imaginary u`.
                let (px, py) = (acc.sample_point.x, acc.sample_point.y);
                let rest = px.0 * py.1 - py.0 * px.1;
                let first = coordinates(acc.first_linear_term_acc);
                [
                    first[0], first[1], first[2], first[3], px.1 .0 .0, px.1 .1 .0, py.1 .0 .0,
                    py.1 .1 .0, rest.0 .0, rest.1 .0,
                ]
            };
            let quotients = if kernels.device_quotients(rows) {
                // On the device: the numerators read where they are, and
                // the domain's points, of which the first coset's are the
                // first, kept there.
                let points = domain_points(lifting_log_size, &kernels);
                let terms: Vec<DeviceQuotientTerm<'_>> = accs
                    .iter()
                    .map(|acc| DeviceQuotientTerm {
                        numerators: placed(&acc.partial_numerators_acc),
                        constants: constants_of(acc),
                    })
                    .collect();
                left_on_device(
                    kernels
                        .combine_quotients_on_device(&terms, &points.x, &points.y, rows)
                        .unwrap_or_else(|why| panic!("computing quotients: {why}")),
                )
            } else {
                let (mut x, mut y) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
                for point in CircleDomainBitRevIterator::new(subdomain) {
                    x.extend(point.x.to_array().map(|value| value.0));
                    y.extend(point.y.to_array().map(|value| value.0));
                }
                let terms: Vec<QuotientTerm<'_>> = accs
                    .iter()
                    .map(|acc| QuotientTerm {
                        numerators: four(&acc.partial_numerators_acc),
                        constants: constants_of(acc),
                    })
                    .collect();
                // SAFETY: the kernels write every row of it, or stop the
                // process with what went wrong.
                let mut quotients = unsafe { unwritten_secure(rows) };
                kernels
                    .combine_quotients(&terms, &x, &y, four_mut(&mut quotients), worker_threads())
                    .unwrap_or_else(|why| panic!("computing quotients: {why}"));
                quotients
            };
            drop(accs);

            // In bit-reversed order the first coset is the domain's first
            // rows, and its twiddles the first of each layer's.
            let subdomain_twiddles = TwiddleTree::<Self> {
                root_coset: subdomain.half_coset,
                twiddles: TwiddleBuffer::empty(),
                itwiddles: twiddles
                    .itwiddles
                    .extract_subdomain_twiddles(domain.log_size(), subdomain.log_size()),
            };
            let on_subdomain = quotients
                .columns
                .into_iter()
                .map(|values| CircleEvaluation::new(subdomain, values))
                .collect();
            let polys = interpolate_with_kernels(on_subdomain, &subdomain_twiddles);
            let asked = polys
                .iter()
                // SAFETY: the kernels write all of the buffer.
                .map(|poly| (poly, domain, unsafe { unwritten(domain.size()) }))
                .collect();
            let mut columns = evaluate_with_kernels(asked, twiddles)
                .into_iter()
                .map(|evaluation| evaluation.values);
            let columns = std::array::from_fn(|_| columns.next().expect("four coordinates"));
            SecureEvaluation::new(domain, SecureColumnByCoords { columns })
        }
    }

    impl FriOps for TinygradBackend {
        /// A line of FRI folded `fold_step` times by the kernels, each time
        /// with the square of the challenge before. A line too short for
        /// the SIMD backend's own vectors is that backend's to do. A fold a
        /// device has the kernel for is of the line where it is, and what
        /// it folds into is left on the device.
        fn fold_line(
            eval: &LineEvaluation<Self>,
            alpha: SecureField,
            twiddles: &TwiddleTree<Self>,
            fold_step: u32,
        ) -> LineEvaluation<Self> {
            count(&calls::FOLD_LINE);
            assert!(fold_step >= 1, "fold_step must be positive.");
            let log_size = eval.len().ilog2();
            if log_size < MIN_SECURE_LOG_ROWS + fold_step {
                return line_from_simd(Simd::fold_line(
                    &lend_line(eval),
                    alpha,
                    twiddles_as_simd(twiddles),
                    fold_step,
                ));
            }
            let kernels = TinygradBackend::kernels_for("folding a line");
            let domain = eval.domain();
            let line = domain_line_twiddles_from_tree(domain, &twiddles.itwiddles);
            let mut challenge = alpha;
            let mut folded: Option<SecureColumnByCoords<Self>> = None;
            for layer in line.iter().take(fold_step as usize) {
                let from = folded.as_ref().unwrap_or(&eval.values);
                let into = if kernels.device_folds(Fold::Line, from.len() / 2) {
                    // On the device: the line read where it is, and the
                    // one it folds into left there.
                    left_on_device(
                        kernels
                            .fold_on_device(Fold::Line, placed(from), layer, coordinates(challenge))
                            .unwrap_or_else(|why| panic!("folding a line: {why}")),
                    )
                } else {
                    // SAFETY: the kernels write every row of it, or stop
                    // the process with what went wrong.
                    let mut into = unsafe { unwritten_secure(from.len() / 2) };
                    kernels
                        .fold(
                            Fold::Line,
                            four(from),
                            layer,
                            coordinates(challenge),
                            four_mut(&mut into),
                            worker_threads(),
                        )
                        .unwrap_or_else(|why| panic!("folding a line: {why}"));
                    into
                };
                folded = Some(into);
                challenge = challenge * challenge;
            }
            let folded = folded.expect("a fold of one step at least");
            LineEvaluation::new(domain.repeated_double(fold_step), folded)
        }

        /// A circle domain's evaluations folded into FRI's first line by
        /// the kernels. One too short for the SIMD backend's own vectors is
        /// that backend's to do. On a device with the kernel for it, the
        /// evaluations are read where they are and the line is left there.
        fn fold_circle_into_line(
            src: &SecureEvaluation<Self, BitReversedOrder>,
            alpha: SecureField,
            twiddles: &TwiddleTree<Self>,
        ) -> LineEvaluation<Self> {
            count(&calls::FOLD_CIRCLE_INTO_LINE);
            let log_size = src.len().ilog2();
            if log_size <= MIN_SECURE_LOG_ROWS {
                return line_from_simd(Simd::fold_circle_into_line(
                    &lend_secure_evaluation(src),
                    alpha,
                    twiddles_as_simd(twiddles),
                ));
            }
            let kernels = TinygradBackend::kernels_for("folding a circle into a line");
            let line_log_size = src.domain.log_size() - 1;
            let line = domain_line_twiddles_from_tree(src.domain, &twiddles.itwiddles);
            let into = if kernels.device_folds(Fold::CircleIntoLine, 1 << line_log_size) {
                // On the device: the evaluations read where they are, and
                // the line left there.
                left_on_device(
                    kernels
                        .fold_on_device(
                            Fold::CircleIntoLine,
                            placed(&src.values),
                            line[0],
                            coordinates(alpha),
                        )
                        .unwrap_or_else(|why| panic!("folding a circle into a line: {why}")),
                )
            } else {
                // SAFETY: the kernels write every row of it, or stop the
                // process with what went wrong.
                let mut into = unsafe { unwritten_secure(1 << line_log_size) };
                kernels
                    .fold(
                        Fold::CircleIntoLine,
                        four(&src.values),
                        line[0],
                        coordinates(alpha),
                        four_mut(&mut into),
                        worker_threads(),
                    )
                    .unwrap_or_else(|why| panic!("folding a circle into a line: {why}"));
                into
            };
            LineEvaluation::new(LineDomain::new(Coset::half_odds(line_log_size)), into)
        }

        fn decompose(
            eval: &SecureEvaluation<Self, BitReversedOrder>,
        ) -> (SecureEvaluation<Self, BitReversedOrder>, SecureField) {
            count(&calls::DECOMPOSE);
            let (eval, lambda) = Simd::decompose(&lend_secure_evaluation(eval));
            (secure_evaluation_from_simd(eval), lambda)
        }
    }

    impl AccumulationOps for TinygradBackend {
        fn accumulate(column: &mut SecureColumnByCoords<Self>, other: &SecureColumnByCoords<Self>) {
            count(&calls::ACCUMULATE);
            with_simd_mut(column, |column| {
                Simd::accumulate(column, &lend_secure(other))
            });
        }

        fn generate_secure_powers(felt: SecureField, n_powers: usize) -> Vec<SecureField> {
            count(&calls::GENERATE_SECURE_POWERS);
            Simd::generate_secure_powers(felt, n_powers)
        }

        fn lift_and_accumulate(
            cols: Vec<SecureColumnByCoords<Self>>,
        ) -> Option<SecureColumnByCoords<Self>> {
            count(&calls::LIFT_AND_ACCUMULATE);
            let kernels = Self::kernels();
            // A column of rows the device sums numerators over is added to
            // there, where it is.
            let on_device = |rows: usize| {
                kernels
                    .as_ref()
                    .is_some_and(|kernels| kernels.device_numerators(rows))
            };
            if !cols.iter().any(|col| on_device(col.len())) {
                return Simd::lift_and_accumulate(cols.into_iter().map(secure_to_simd).collect())
                    .map(secure_from_simd);
            }
            // As the SIMD backend does it: each column added to the sum of
            // those before it, which are smaller, lifted to its rows.
            let mut cols = cols.into_iter();
            let mut sum = cols.next()?;
            assert!(!sum.is_empty(), "Columns should be non-empty");
            for col in cols {
                sum = match &kernels {
                    Some(kernels) if on_device(col.len()) && sum.len() >= 2 => left_on_device(
                        kernels
                            .lift_and_accumulate_on_device(placed(&sum), placed(&col))
                            .unwrap_or_else(|why| panic!("lifting and accumulating: {why}")),
                    ),
                    _ => Simd::lift_and_accumulate(vec![secure_to_simd(sum), secure_to_simd(col)])
                        .map(secure_from_simd)
                        .expect("the sum of two columns"),
                };
            }
            Some(sum)
        }
    }

    // -----------------------------------------------------------------------
    // Merkle trees and the proof of work
    // -----------------------------------------------------------------------

    /// By the pack's BLAKE2s kernels, and not by the SIMD backend: see
    /// [`crate::kernels`]. The hashes are the SIMD backend's, which the
    /// tests of the kernels and of whole proofs hold them to.
    impl MerkleOpsLifted<Blake2sMerkleHasher> for TinygradBackend {
        fn build_leaves(
            columns: &[&Col<Self, BaseField>],
            lifting_log_size: u32,
        ) -> Col<Self, Blake2sHash> {
            count(&calls::BUILD_LEAVES);
            // Each column where it is: one that is on the device is hashed
            // there, with nothing sent.
            let columns: Vec<&dyn Placed> = columns.iter().map(|column| *column as _).collect();
            let (hashes, on_device) = Self::kernels_for("hashing leaves")
                .blake2s_leaves_of(&columns, lifting_log_size, worker_threads())
                .unwrap_or_else(|why| panic!("hashing leaves: {why}"));
            HashColumn::new(hashes, on_device)
        }

        fn build_next_layer(prev_layer: &Col<Self, Blake2sHash>) -> Col<Self, Blake2sHash> {
            count(&calls::BUILD_NEXT_LAYER);
            // The layer below is read on the device if it was left there,
            // by this call alone: nothing else is made from it.
            let below = prev_layer.take_device();
            let (hashes, on_device) = Self::kernels_for("hashing a layer")
                .blake2s_next_layer_of(prev_layer.hashes(), below.as_ref(), worker_threads())
                .unwrap_or_else(|why| panic!("hashing a layer: {why}"));
            HashColumn::new(hashes, on_device)
        }
    }

    impl PackLeavesOps for TinygradBackend {
        fn pack_leaves_input(
            values: &[&Col<Self, BaseField>; SECURE_EXTENSION_DEGREE],
        ) -> [Col<Self, BaseField>; SECURE_EXTENSION_DEGREE * PACKED_LEAF_SIZE] {
            count(&calls::PACK_LEAVES_INPUT);
            <Simd as PackLeavesOps>::pack_leaves_input(&values.map(DeviceColumn::host))
                .map(DeviceColumn::from)
        }
    }

    impl GrindOps<Blake2sChannel> for TinygradBackend {
        /// The SIMD backend's own search, and so its nonce: another order of
        /// search can find another nonce, and the proof would differ by it.
        fn grind(channel: &Blake2sChannel, pow_bits: u32) -> u64 {
            count(&calls::GRIND);
            <Simd as GrindOps<Blake2sChannel>>::grind(channel, pow_bits)
        }
    }

    // -----------------------------------------------------------------------
    // The other lookup argument, which no proof of ours uses
    // -----------------------------------------------------------------------

    const NO_GKR: &str = "this prover's lookup argument is LogUp over one bus; nothing in a proof \
                          of ours reaches the GKR operations";

    impl MleOps<BaseField> for TinygradBackend {
        fn fix_first_variable(
            _mle: Mle<Self, BaseField>,
            _assignment: SecureField,
        ) -> Mle<Self, SecureField>
        where
            Self: MleOps<SecureField>,
        {
            unimplemented!("{NO_GKR}")
        }
    }

    impl MleOps<SecureField> for TinygradBackend {
        fn fix_first_variable(
            _mle: Mle<Self, SecureField>,
            _assignment: SecureField,
        ) -> Mle<Self, SecureField>
        where
            Self: MleOps<SecureField>,
        {
            unimplemented!("{NO_GKR}")
        }
    }

    impl GkrOps for TinygradBackend {
        fn gen_eq_evals(_y: &[SecureField], _v: SecureField) -> Mle<Self, SecureField> {
            unimplemented!("{NO_GKR}")
        }

        fn next_layer(_layer: &Layer<Self>) -> Layer<Self> {
            unimplemented!("{NO_GKR}")
        }

        fn sum_as_poly_in_first_variable(
            _h: &GkrMultivariatePolyOracle<'_, Self>,
            _claim: SecureField,
        ) -> UnivariatePoly<SecureField> {
            unimplemented!("{NO_GKR}")
        }
    }

    // -----------------------------------------------------------------------
    // The backend, and the constraints
    // -----------------------------------------------------------------------

    impl Backend for TinygradBackend {}
    impl BackendForChannel<Blake2sMerkleChannel> for TinygradBackend {}

    /// The coefficient `c` and a count `k` such that an accumulator made
    /// for `k` constraints and these, with `c`, gives these powers out
    /// first: `powers` are `c^k`, `c^(k+1)` and so on.
    ///
    /// An accumulator keeps its powers to itself, and gives a table its
    /// own. They are powers of one coefficient, one after another, which is
    /// enough to find the two again.
    fn coefficient_of(powers: &[SecureField]) -> (SecureField, usize) {
        use num_traits::{One, Zero};

        // More constraints than any proof of ours has before a table's.
        const MOST: usize = 1 << 24;
        let first = powers[0];
        if first.is_zero() {
            // A coefficient of zero, and a power of it that is not its
            // first: every one is zero, as every power of zero after its
            // first is.
            return (SecureField::zero(), 1);
        }
        let Some(&second) = powers.get(1) else {
            // One power alone is the second power of itself.
            return (first, 1);
        };
        let coefficient = second / first;
        let mut power = SecureField::one();
        for before in 0..MOST {
            if power == first {
                return (coefficient, before);
            }
            power *= coefficient;
        }
        panic!("a table's powers of the random coefficient are not powers of one value");
    }

    /// A table's constraints by the constraint framework's own code for the
    /// SIMD backend, added to this backend's accumulator.
    ///
    /// That code takes an accumulator of the SIMD backend's. It is handed a
    /// new one, made so that the powers it gives out are those this
    /// backend's gave for the table, and holding the column this backend's
    /// holds for the table's domain, of `2^log_size` rows: the column is
    /// moved there and back, and the framework's code adds to it in
    /// between as it adds to its own. The table's columns it reads are
    /// lent.
    fn constraints_by_simd<E: FrameworkEval + Sync>(
        component: &FrameworkComponent<E>,
        trace: &Trace<'_, TinygradBackend>,
        evaluation_accumulator: &mut DomainEvaluationAccumulator<TinygradBackend>,
        log_size: u32,
    ) {
        let constraints = component.n_constraints();
        let mode = evaluation_accumulator.evaluation_mode();
        let largest = evaluation_accumulator.log_size();
        let [ours] = evaluation_accumulator.columns([(log_size, constraints)]);
        let (coefficient, before) = coefficient_of(&ours.random_coeff_powers);
        // What the new accumulator will give out, held to what ours gave.
        let theirs = Simd::generate_secure_powers(coefficient, before + constraints);
        assert!(
            theirs[before..] == ours.random_coeff_powers,
            "the SIMD backend's accumulator would not give a table the powers of the random \
             coefficient that the tinygrad backend's gave it"
        );
        let mut theirs = DomainEvaluationAccumulator::<Simd>::new(
            coefficient,
            largest,
            before + constraints,
            mode,
        );
        // The column for the table's domain changes places with the new
        // accumulator's, which takes none of its powers for it.
        let exchange = |theirs: &mut DomainEvaluationAccumulator<Simd>,
                        ours: &mut SecureColumnByCoords<TinygradBackend>| {
            let [held] = theirs.columns([(log_size, 0)]);
            for (ours, theirs) in ours.columns.iter_mut().zip(&mut held.col.columns) {
                std::mem::swap(ours.host_mut(), theirs);
            }
        };
        exchange(&mut theirs, ours.col);
        let lent: Vec<Vec<Lent<'_, Poly<Simd>>>> = trace
            .polys
            .iter()
            .map(|tree| tree.iter().map(|poly| lend_poly(poly)).collect())
            .collect();
        let lent = Trace {
            polys: TreeVec(
                lent.iter()
                    .map(|tree| tree.iter().map(|poly| &**poly).collect())
                    .collect(),
            ),
        };
        <FrameworkComponent<E> as ComponentProver<Simd>>::evaluate_constraint_quotients_on_domain(
            component,
            &lent,
            &mut theirs,
        );
        exchange(&mut theirs, ours.col);
    }

    impl<E: FrameworkEval + Sync> ComponentProver<TinygradBackend> for Table<'_, E> {
        /// The table's constraints at every row of its evaluation domain,
        /// each times its power of the random coefficient, over the
        /// table's vanishing polynomial, added to the accumulator: by the
        /// kernels of the constraints' structures, where the pack has one
        /// for each of them.
        ///
        /// Around the kernels this is the constraint framework's own code
        /// for its SIMD backend, which is private there: which columns the
        /// table reads and on which domain, the inverses of the vanishing
        /// polynomial, and the accumulator's column and powers. A table of
        /// fewer than 2^5 rows, or one whose constraints the pack has no
        /// kernels for, is the SIMD backend's to do.
        fn evaluate_constraint_quotients_on_domain(
            &self,
            trace: &Trace<'_, TinygradBackend>,
            evaluation_accumulator: &mut DomainEvaluationAccumulator<TinygradBackend>,
        ) {
            count(&calls::CONSTRAINTS);
            let component = self.component;
            if component.n_constraints() == 0 {
                return;
            }
            if component.is_disabled() {
                evaluation_accumulator.skip_coeffs(component.n_constraints());
                return;
            }
            // The domain the constraints are evaluated on: the first coset
            // of the domain the table's columns are committed on, where
            // their evaluations are read as they are; or the domain of the
            // constraints' degree, onto which the columns are evaluated.
            let table_log_size = component.log_size();
            let bound = Component::max_constraint_log_degree_bound(component);
            let mode = evaluation_accumulator.evaluation_mode();
            let domain = match mode {
                EvaluationMode::SubDomain { log_expansion } => {
                    let committed = CanonicCoset::new(bound + log_expansion).circle_domain();
                    committed.split(log_expansion).0
                }
                EvaluationMode::ExtendToEvalDomain => CanonicCoset::new(bound).circle_domain(),
            };
            let kernels = TinygradBackend::kernels_for("evaluating constraints");
            // A kernel does 32 rows, and one that reads a neighbouring row
            // finds it on a domain larger than the table's own.
            let recorded = if domain.log_size() >= CONSTRAINT_LOG_ROWS.max(table_log_size + 1) {
                crate::symbols::record(&**component, self.claimed_sum)
            } else {
                Vec::new()
            };
            let by_kernels = recorded.len() == component.n_constraints()
                && recorded.iter().all(|one| {
                    kernels.has_constraint(
                        &one.hash,
                        one.values.len(),
                        one.base.len(),
                        one.secure.len(),
                    )
                });
            let (by, left) = CONSTRAINT_TABLES.get();
            CONSTRAINT_TABLES.set((by + u64::from(by_kernels), left + u64::from(!by_kernels)));
            if !by_kernels {
                count(&calls::CONSTRAINTS_BY_SIMD);
                return constraints_by_simd(
                    component,
                    trace,
                    evaluation_accumulator,
                    domain.log_size(),
                );
            }

            // The table's columns of each tree.
            let table_domain = CanonicCoset::new(table_log_size);
            let mut polys = trace.polys.sub_tree(component.trace_locations());
            polys[PREPROCESSED_TRACE_IDX] = component
                .preprocessed_column_indices()
                .iter()
                .map(|index| &trace.polys[PREPROCESSED_TRACE_IDX][*index])
                .collect();
            let extended: TreeVec<Vec<Evaluation<TinygradBackend>>> = match mode {
                EvaluationMode::SubDomain { .. } => TreeVec(Vec::new()),
                EvaluationMode::ExtendToEvalDomain => {
                    let twiddles = TinygradBackend::precompute_twiddles(domain.half_coset);
                    polys
                        .as_cols_ref()
                        .map_cols(|poly| poly.get_evaluation_on_domain(domain, &twiddles))
                }
            };
            let column = |mask: &Mask| -> &DeviceColumn {
                match mode {
                    EvaluationMode::SubDomain { .. } => {
                        &polys[mask.interaction][mask.column].evals.values
                    }
                    EvaluationMode::ExtendToEvalDomain => {
                        &extended[mask.interaction][mask.column].values
                    }
                }
            };

            // The inverse of the table's vanishing polynomial is one value
            // on each coset of the table's domain.
            let log_expand = domain.log_size() - table_log_size;
            let mut inverses: Vec<BaseField> = (0..1 << log_expand)
                .map(|coset| coset_vanishing(table_domain.coset(), domain.at(coset)).inverse())
                .collect();
            bit_reverse(&mut inverses);

            let [mut accumulated] =
                evaluation_accumulator.columns([(domain.log_size(), component.n_constraints())]);
            accumulated.random_coeff_powers.reverse();

            // A constraint's coefficient on each coset: its power of the
            // random coefficient over the vanishing polynomial there.
            let coefficients = |power: SecureField| -> Vec<[u32; SECURE_EXTENSION_DEGREE]> {
                let on_each = inverses.iter();
                on_each
                    .map(|&inverse| coordinates(power * inverse))
                    .collect()
            };
            // On the device, where it has a kernel for each constraint and
            // for each neighbouring row they read: the columns are read
            // where they are, and the accumulator's are left there.
            let on_device = kernels.device_constraints(
                recorded.iter().map(|one| {
                    (
                        one.hash.as_str(),
                        one.values.len(),
                        one.base.len(),
                        one.secure.len(),
                    )
                }),
                recorded
                    .iter()
                    .flat_map(|one| one.values.iter().map(|mask| mask.offset)),
                table_log_size,
                domain.log_size(),
            );
            if on_device {
                let constraints: Vec<DeviceConstraint<'_>> = recorded
                    .iter()
                    .zip(&accumulated.random_coeff_powers)
                    .map(|(one, &power)| DeviceConstraint {
                        structure: &one.hash,
                        values: one
                            .values
                            .iter()
                            .map(|mask| DeviceConstraintValue {
                                column: column(mask),
                                offset: mask.offset,
                            })
                            .collect(),
                        base: &one.base,
                        secure: one.secure.as_flattened(),
                        coefficients: coefficients(power),
                    })
                    .collect();
                let made = kernels
                    .accumulate_constraints_on_device(
                        &constraints,
                        table_log_size,
                        placed(accumulated.col),
                    )
                    .unwrap_or_else(|why| panic!("evaluating constraints: {why}"));
                *accumulated.col = left_on_device(made);
                return;
            }
            let constraints: Vec<Constraint<'_>> = recorded
                .iter()
                .zip(&accumulated.random_coeff_powers)
                .map(|(one, &power)| Constraint {
                    structure: &one.hash,
                    values: one
                        .values
                        .iter()
                        .map(|mask| ConstraintValue {
                            column: column(mask).words(),
                            offset: mask.offset,
                        })
                        .collect(),
                    base: &one.base,
                    secure: one.secure.as_flattened(),
                    coefficients: coefficients(power),
                })
                .collect();
            kernels
                .accumulate_constraints(
                    &constraints,
                    table_log_size,
                    four_mut(accumulated.col),
                    worker_threads(),
                )
                .unwrap_or_else(|why| panic!("evaluating constraints: {why}"));
        }
    }

    impl ProverBackend for TinygradBackend {
        const NAME: &'static str = "tinygrad";

        fn column(values: BaseColumn) -> DeviceColumn {
            values.into()
        }

        fn component_prover<'a, E: FrameworkEval + Sync>(
            table: Table<'a, E>,
        ) -> Box<dyn ComponentProver<Self> + 'a> {
            Box::new(table)
        }

        /// The lookup argument's columns, by the kernels: each column the
        /// fractions of two entries, or of one, added to the column before;
        /// and the last column summed over its rows, which is the table's
        /// claimed sum, and then made its own running sum down the rows,
        /// each row less the claimed sum over the number of rows. A table
        /// of fewer than 2^4 rows is the SIMD backend's to do.
        fn lookup_columns(
            log_size: u32,
            entries: &[Entry],
            relation: &Bus,
            threads: usize,
        ) -> (ColumnVec<Evaluation<Self>>, SecureField) {
            if log_size < MIN_SECURE_LOG_ROWS || entries.is_empty() {
                let (columns, sum) = logup_in_pairs(log_size, entries, relation);
                return (columns.into_iter().map(evaluation_from_simd).collect(), sum);
            }
            let kernels = TinygradBackend::kernels_for("making the lookup columns");
            let (powers, z) = relation.elements();
            let mut elements = [0u32; LOOKUP_ELEMENTS];
            let of_elements = powers.into_iter().chain([z]).flat_map(coordinates);
            for (into, word) in elements.iter_mut().zip(of_elements) {
                *into = word;
            }
            fn given(entry: &Entry) -> LookupEntry<'_> {
                LookupEntry {
                    multiplicity: match &entry.num {
                        Num::One => Multiplicity::One,
                        Num::Col(of) => Multiplicity::Column(words_of(of)),
                        Num::NegCol(of) => Multiplicity::Negated(words_of(of)),
                    },
                    values: entry
                        .values
                        .iter()
                        .map(|value| match value {
                            Val::Const(value) => LookupValue::Constant(value.0),
                            Val::Col(of) => LookupValue::Column(words_of(of)),
                        })
                        .collect(),
                }
            }
            let pairs: Vec<Vec<LookupEntry<'_>>> = entries
                .chunks(2)
                .map(|pair| pair.iter().map(given).collect())
                .collect();
            let mut columns: Vec<SecureColumnByCoords<Self>> = Vec::new();
            if kernels.device_fractions(1 << log_size) {
                // On the device: every column of the table in one call, the
                // entries' columns sent once, and the fractions left there
                // for the commitment that follows.
                let pairs: Vec<&[LookupEntry<'_>]> = pairs.iter().map(Vec::as_slice).collect();
                let made = kernels
                    .lookup_columns_on_device(&pairs, &elements, 1 << log_size)
                    .unwrap_or_else(|why| panic!("making the lookup columns: {why}"));
                columns.extend(made.into_iter().map(left_on_device));
            } else {
                for pair in &pairs {
                    // SAFETY: the kernels write every row of it, or stop
                    // the process with what went wrong.
                    let mut column = unsafe { unwritten_secure(1 << log_size) };
                    kernels
                        .lookup_fractions(
                            pair,
                            &elements,
                            columns.last().map(four),
                            four_mut(&mut column),
                            threads,
                        )
                        .unwrap_or_else(|why| panic!("making the lookup columns: {why}"));
                    columns.push(column);
                }
            }
            // The last column is summed, and made its own running sum, by
            // the CPU's kernels: one made on the device is fetched for it.
            let last = columns.last_mut().expect("a column for the entries");
            let sums = kernels
                .sum_rows(four(last))
                .unwrap_or_else(|why| panic!("summing a lookup column: {why}"));
            let claimed_sum = SecureField::from_m31_array(sums.map(BaseField::from_u32_unchecked));
            let shift = claimed_sum / BaseField::from_u32_unchecked(1 << log_size);
            kernels
                .prefix_sum(four_mut(last), coordinates(shift), threads)
                .unwrap_or_else(|why| panic!("summing a lookup column down its rows: {why}"));
            let domain = CanonicCoset::new(log_size).circle_domain();
            let trace = columns
                .into_iter()
                .flat_map(|column| column.columns)
                .map(|coordinate| CircleEvaluation::new(domain, coordinate))
                .collect();
            (trace, claimed_sum)
        }
    }

    #[cfg(test)]
    mod tests {
        use stwo::core::channel::Channel;
        use stwo_constraint_framework::{
            EvalAtRow, RelationEntry, TraceLocationAllocator, ORIGINAL_TRACE_IDX,
        };

        use super::*;
        use crate::symbols::tests::EveryOperation;

        /// A table whose constraints no pack has kernels for, of a size and
        /// a number of constraints that are its own: `more` of them and the
        /// lookup argument's one. It reads a neighbouring row.
        struct Unknown {
            log_size: u32,
            more: usize,
            relation: Bus,
        }

        impl FrameworkEval for Unknown {
            fn log_size(&self) -> u32 {
                self.log_size
            }

            fn max_constraint_log_degree_bound(&self) -> u32 {
                self.log_size + 1
            }

            fn evaluate<E: EvalAtRow>(&self, mut eval: E) -> E {
                let [a, a_next] = eval.next_interaction_mask(ORIGINAL_TRACE_IDX, [0, 1]);
                let b = eval.next_trace_mask();
                for k in 0..self.more {
                    let by = E::F::from(BaseField::from(40_961 + 2 * k as u32));
                    eval.add_constraint(a.clone() * b.clone() - a_next.clone() * by + b.clone());
                }
                eval.add_to_relation(RelationEntry::new(&self.relation, E::EF::from(b), &[a]));
                eval.finalize_logup();
                eval
            }
        }

        /// The tables' constraints accumulated on the backend `B`, one
        /// table after another into one accumulator, from columns that are
        /// random polynomials: the composition polynomial's coefficients,
        /// as words.
        fn accumulated<B: ProverBackend>(
            tables: &[Box<dyn ComponentProver<B> + '_>],
            mode: EvaluationMode,
            seed: u32,
        ) -> [Vec<u32>; SECURE_EXTENSION_DEGREE] {
            // The domain a table's columns are committed on: the
            // constraints' own, or one a few times larger that it is the
            // first coset of.
            let committed = |table: &dyn ComponentProver<B>| match mode {
                EvaluationMode::SubDomain { log_expansion } => {
                    table.max_constraint_log_degree_bound() + log_expansion
                }
                EvaluationMode::ExtendToEvalDomain => table.max_constraint_log_degree_bound(),
            };
            let bound = tables
                .iter()
                .map(|table| table.max_constraint_log_degree_bound())
                .max()
                .unwrap();
            let largest = tables
                .iter()
                .map(|table| committed(&**table))
                .max()
                .unwrap();
            let twiddles = B::precompute_twiddles(CanonicCoset::new(largest).half_coset());
            let channel = &mut Blake2sChannel::default();
            channel.mix_u32s(&[seed]);
            let mut column = |log_size: u32, committed: u32| {
                let coefficients: Vec<BaseField> = (0..1 << log_size)
                    .map(|_| channel.draw_secure_felt().to_m31_array()[0])
                    .collect();
                let coefficients =
                    CircleCoefficients::<B>::new(B::column(BaseColumn::from_cpu(&coefficients)));
                let domain = CanonicCoset::new(committed).circle_domain();
                let evaluations = B::evaluate(&coefficients, domain, &twiddles);
                Poly::new(Some(coefficients), evaluations)
            };
            // Each tree's columns: the tables' own, one table after
            // another, which is where the tables were told theirs are.
            let mut polys: Vec<Vec<Poly<B>>> = Vec::new();
            for table in tables {
                let on = committed(&**table);
                for (tree, sizes) in table.trace_log_degree_bounds().iter().enumerate() {
                    if polys.len() <= tree {
                        polys.resize_with(tree + 1, Vec::new);
                    }
                    for &log_size in sizes {
                        let made = column(log_size, on);
                        polys[tree].push(made);
                    }
                }
            }
            let trace = Trace {
                polys: TreeVec(polys.iter().map(|tree| tree.iter().collect()).collect()),
            };
            let coefficient = channel.draw_secure_felt();
            let constraints = tables.iter().map(|table| table.n_constraints()).sum();
            let mut accumulator =
                DomainEvaluationAccumulator::<B>::new(coefficient, bound, constraints, mode);
            for table in tables {
                table.evaluate_constraint_quotients_on_domain(&trace, &mut accumulator);
            }
            let composition = accumulator.finalize(&twiddles);
            composition.0.map(|coordinate| {
                coordinate
                    .coeffs
                    .to_cpu()
                    .iter()
                    .map(|value| value.0)
                    .collect()
            })
        }

        const MODES: [EvaluationMode; 4] = [
            EvaluationMode::SubDomain { log_expansion: 0 },
            EvaluationMode::SubDomain { log_expansion: 1 },
            EvaluationMode::SubDomain { log_expansion: 2 },
            EvaluationMode::ExtendToEvalDomain,
        ];

        #[test]
        fn a_tables_constraints_are_the_simd_backends_on_every_domain() {
            // The models' tables are all evaluated one way: on the first
            // coset of the domain they are committed on, which is two
            // cosets of their own. A table of 2^6 rows whose constraints
            // are of four times its degree is evaluated on four, and here
            // also on the first coset of a domain twice and four times as
            // large, and on a domain its columns are first evaluated on. It
            // uses every operation, reads a neighbouring row and a
            // preprocessed column, and ends its lookup argument each way.
            TinygradBackend::use_test_kernels();
            let channel = &mut Blake2sChannel::default();
            for (seed, mode) in MODES.into_iter().enumerate() {
                let table = EveryOperation {
                    relation: crate::air::Bus::draw(channel),
                    ending: seed as u8 % 3,
                };
                let claimed_sum = channel.draw_secure_felt();
                let component = FrameworkComponent::new(
                    &mut TraceLocationAllocator::default(),
                    table,
                    claimed_sum,
                );
                let table = || Table {
                    component: &component,
                    claimed_sum,
                };
                let want = accumulated(&[Simd::component_prover(table())], mode, seed as u32);
                let before = TinygradBackend::constraint_tables();
                let made = accumulated(
                    &[TinygradBackend::component_prover(table())],
                    mode,
                    seed as u32,
                );
                let after = TinygradBackend::constraint_tables();
                assert_eq!((after.0 - before.0, after.1 - before.1), (1, 0), "{mode:?}");
                assert!(made == want, "{mode:?}");
                assert!(made.iter().flatten().any(|&word| word != 0));
            }
        }

        #[test]
        fn tables_left_to_the_simd_backend_are_added_as_that_backend_adds_them() {
            // Tables with no kernels among one that has them, in one
            // accumulator. Each is handed the powers of the random
            // coefficient after those of the tables before it, and the
            // column of its domain as the tables before left it: the first
            // and the last share theirs with the table the kernels do.
            // One is too small for the SIMD backend's vectors, and one has
            // one constraint alone.
            TinygradBackend::use_test_kernels();
            let channel = &mut Blake2sChannel::default();
            for (seed, mode) in MODES.into_iter().enumerate() {
                let allocator = &mut TraceLocationAllocator::default();
                fn unknown(
                    allocator: &mut TraceLocationAllocator,
                    channel: &mut Blake2sChannel,
                    log_size: u32,
                    more: usize,
                ) -> (FrameworkComponent<Unknown>, SecureField) {
                    let table = Unknown {
                        log_size,
                        more,
                        relation: crate::air::Bus::draw(channel),
                    };
                    let claimed_sum = channel.draw_secure_felt();
                    (
                        FrameworkComponent::new(allocator, table, claimed_sum),
                        claimed_sum,
                    )
                }
                // In the order they are evaluated in, which is the order
                // their columns are laid out in.
                let first = unknown(allocator, channel, 7, 3);
                let known = {
                    let table = EveryOperation {
                        relation: crate::air::Bus::draw(channel),
                        ending: seed as u8 % 3,
                    };
                    let claimed_sum = channel.draw_secure_felt();
                    (
                        FrameworkComponent::new(allocator, table, claimed_sum),
                        claimed_sum,
                    )
                };
                let small = unknown(allocator, channel, 3, 2);
                let one = unknown(allocator, channel, 5, 0);
                let last = unknown(allocator, channel, 7, 1);
                assert_eq!(one.0.n_constraints(), 1);
                fn tables<'a, B: ProverBackend>(
                    unknown: [&'a (FrameworkComponent<Unknown>, SecureField); 4],
                    known: &'a (FrameworkComponent<EveryOperation>, SecureField),
                ) -> Vec<Box<dyn ComponentProver<B> + 'a>> {
                    let [first, small, one, last] = unknown.map(|(component, claimed_sum)| {
                        B::component_prover(Table {
                            component,
                            claimed_sum: *claimed_sum,
                        })
                    });
                    let known = B::component_prover(Table {
                        component: &known.0,
                        claimed_sum: known.1,
                    });
                    vec![first, known, small, one, last]
                }
                let unknowns = [&first, &small, &one, &last];
                let want = accumulated(&tables::<Simd>(unknowns, &known), mode, 50 + seed as u32);
                let before = TinygradBackend::constraint_tables();
                let made = accumulated(
                    &tables::<TinygradBackend>(unknowns, &known),
                    mode,
                    50 + seed as u32,
                );
                let after = TinygradBackend::constraint_tables();
                assert_eq!((after.0 - before.0, after.1 - before.1), (1, 4), "{mode:?}");
                assert!(made == want, "{mode:?}");
                assert!(made.iter().flatten().any(|&word| word != 0));
            }
        }

        #[test]
        fn a_tables_powers_give_their_coefficient_and_how_many_came_before() {
            // Whatever the coefficient and however many powers came before
            // a table's, an accumulator made from what is found gives the
            // table the powers it was given.
            use num_traits::{One, Zero};

            let channel = &mut Blake2sChannel::default();
            let drawn = channel.draw_secure_felt();
            let coefficients = [
                drawn,
                SecureField::zero(),
                SecureField::one(),
                -SecureField::one(),
                SecureField::from(BaseField::from(2)),
            ];
            for coefficient in coefficients {
                for before in [0usize, 1, 2, 15, 16, 17, 100] {
                    for constraints in [1usize, 2, 3, 16, 33] {
                        let all = Simd::generate_secure_powers(coefficient, before + constraints);
                        let given = &all[before..];
                        let (found, skipped) = coefficient_of(given);
                        let made = Simd::generate_secure_powers(found, skipped + constraints);
                        assert!(
                            made[skipped..] == *given,
                            "{coefficient:?}, {constraints} powers after {before}"
                        );
                    }
                }
            }
            // The usual case is found as it is: the coefficient, and the
            // number before.
            let all = Simd::generate_secure_powers(drawn, 60);
            assert_eq!(coefficient_of(&all[37..]), (drawn, 37));
            assert_eq!(coefficient_of(&all[..5]), (drawn, 0));
        }

        /// A domain's points are the proof library's own, in the order a
        /// column's values are in, and the first of them are the points of
        /// the domain's first coset: what a point's weights and FRI's
        /// quotient are made from on a device.
        #[test]
        fn a_domains_points_are_the_proof_librarys_and_its_first_cosets_come_first() {
            use stwo::core::utils::bit_reverse_index;

            TinygradBackend::use_test_kernels();
            let kernels = TinygradBackend::kernels().unwrap();
            let below_p = |value: BaseField| value.0 % ((1 << 31) - 1);
            for log_size in [4u32, 5, 9, 14, 17] {
                let points = domain_points(log_size, &kernels);
                let domain = CanonicCoset::new(log_size).circle_domain();
                let (x, y) = (points.x.to_cpu(), points.y.to_cpu());
                assert_eq!((x.len(), y.len()), (domain.size(), domain.size()));
                for index in 0..domain.size() {
                    let at = domain.at(bit_reverse_index(index, log_size));
                    assert_eq!(
                        (below_p(x[index]), below_p(y[index])),
                        (at.x.0, at.y.0),
                        "2^{log_size}, point {index}"
                    );
                }
                for log_blowup in 1..=2 {
                    if log_size < log_blowup + 4 {
                        continue;
                    }
                    let (subdomain, _) = domain.split(log_blowup);
                    let walk = CircleDomainBitRevIterator::new(subdomain);
                    for (vector, point) in walk.enumerate() {
                        let (xs, ys) = (point.x.to_array(), point.y.to_array());
                        for lane in 0..16 {
                            let index = 16 * vector + lane;
                            assert_eq!(
                                (below_p(x[index]), below_p(y[index])),
                                (below_p(xs[lane]), below_p(ys[lane])),
                                "2^{log_size}, blowup 2^{log_blowup}, point {index}"
                            );
                        }
                    }
                }
                // Asked for again while they are held, they are the same
                // ones: made once.
                assert!(Arc::ptr_eq(&points, &domain_points(log_size, &kernels)));
            }
        }

        #[test]
        fn a_column_handed_over_to_be_written_is_put_back() {
            let values = |from: u32| -> SecureColumnByCoords<TinygradBackend> {
                SecureColumnByCoords {
                    columns: std::array::from_fn(|c| {
                        (0..48u32)
                            .map(|i| BaseField::from_u32_unchecked(from + 100 * c as u32 + i))
                            .collect()
                    }),
                }
            };
            let read = |column: &SecureColumnByCoords<TinygradBackend>| {
                column.columns.each_ref().map(|one| one.to_cpu())
            };
            let mut column = values(1);
            let places = column
                .columns
                .each_ref()
                .map(|one| one.host().data.as_ptr());
            let seen = with_simd_mut(&mut column, |theirs| {
                // What is handed over is the columns themselves.
                assert_eq!(
                    theirs.columns.each_ref().map(|one| one.data.as_ptr()),
                    places
                );
                theirs.set(5, SecureField::from_u32_unchecked(9, 8, 7, 6));
                theirs.at(4)
            });
            assert_eq!(seen, values(1).at(4));
            assert_eq!(
                column
                    .columns
                    .each_ref()
                    .map(|one| one.host().data.as_ptr()),
                places
            );
            let mut want = values(1);
            want.set(5, SecureField::from_u32_unchecked(9, 8, 7, 6));
            assert_eq!(read(&column), read(&want));

            // And when what it was handed to does not return.
            let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_simd_mut(&mut column, |theirs| {
                    theirs.set(6, SecureField::from_u32_unchecked(1, 2, 3, 4));
                    panic!("stopped on purpose");
                })
            }));
            assert!(stopped.is_err());
            want.set(6, SecureField::from_u32_unchecked(1, 2, 3, 4));
            assert_eq!(column.len(), 48);
            assert_eq!(read(&column), read(&want));
        }

        #[test]
        fn what_is_lent_to_the_simd_backend_is_the_backends_own_memory() {
            let column = |from: u32, len: u32| -> DeviceColumn {
                (0..len)
                    .map(|i| BaseField::from_u32_unchecked(from + i))
                    .collect()
            };
            let domain = CanonicCoset::new(6).circle_domain();
            let eval = Evaluation::<TinygradBackend>::new(domain, column(3, 64));
            let poly = CircleCoefficients::<TinygradBackend>::new(column(500, 32));
            let secure = SecureColumnByCoords::<TinygradBackend> {
                columns: std::array::from_fn(|c| column(1000 * c as u32, 64)),
            };
            let secure_eval =
                SecureEvaluation::<TinygradBackend, BitReversedOrder>::new(domain, secure.clone());
            let line_domain = LineDomain::new(Coset::half_odds(6));
            let line = LineEvaluation::<TinygradBackend>::new(line_domain, secure.clone());
            let kept = Poly::<TinygradBackend>::new(
                Some(CircleCoefficients::new(column(70, 32))),
                Evaluation::<TinygradBackend>::new(domain, column(9, 64)),
            );
            let dropped = Poly::<TinygradBackend>::new(None, eval.clone());
            {
                let lent = lend_evaluation(&eval);
                assert_eq!(lent.domain, eval.domain);
                assert_eq!(lent.values.data.as_ptr(), eval.values.host().data.as_ptr());
                assert_eq!(lent.values.len(), 64);

                let lent = lend_coefficients(&poly);
                assert_eq!(lent.log_size(), 5);
                assert_eq!(lent.coeffs.data.as_ptr(), poly.coeffs.host().data.as_ptr());

                let same =
                    |theirs: &SecureColumnByCoords<Simd>,
                     ours: &SecureColumnByCoords<TinygradBackend>| {
                        for (theirs, ours) in theirs.columns.iter().zip(&ours.columns) {
                            assert_eq!(theirs.data.as_ptr(), ours.host().data.as_ptr());
                            assert_eq!(theirs.len(), ours.len());
                        }
                    };
                same(&lend_secure(&secure), &secure);
                let lent = lend_secure_evaluation(&secure_eval);
                assert_eq!(lent.domain, domain);
                same(&lent.values, &secure_eval.values);
                let lent = lend_line(&line);
                assert_eq!(lent.domain().coset(), line_domain.coset());
                same(&lent.values, &line.values);

                let lent = lend_poly(&kept);
                let coefficients = lent.coeffs.as_ref().unwrap();
                let ours = kept.coeffs.as_ref().unwrap();
                assert_eq!(
                    coefficients.coeffs.data.as_ptr(),
                    ours.coeffs.host().data.as_ptr()
                );
                assert_eq!(
                    lent.evals.values.data.as_ptr(),
                    kept.evals.values.host().data.as_ptr()
                );
                assert_eq!(lent.evals.domain, domain);
                let lent = lend_poly(&dropped);
                assert!(lent.coeffs.is_none());
                assert_eq!(
                    lent.evals.values.data.as_ptr(),
                    dropped.evals.values.host().data.as_ptr()
                );
            }
            // What was lent is whole, and its owner's to free.
            assert_eq!(eval.values.at(63).0, 66);
            assert_eq!(poly.coeffs.at(31).0, 531);
            assert_eq!(secure.columns[3].at(1).0, 3001);
            assert_eq!(kept.evals.values.at(0).0, 9);
        }

        #[test]
        fn kernels_given_if_none_never_take_the_place_of_those_held() {
            // Two threads that each find the backend without kernels each
            // open a pack. The second to give its pack must leave the
            // first's where it is: the first may be in the middle of a
            // proof, counting what its kernels do.
            TinygradBackend::use_test_kernels();
            let held = TinygradBackend::kernels().unwrap();
            let here = Path::new(env!("CARGO_MANIFEST_DIR"));
            let again = KernelPack::open(
                &here.join("tests/data/kernels"),
                &here.join("target/tmp/kernels-build"),
            )
            .unwrap();
            TinygradBackend::use_kernels_if_none(again).unwrap();
            assert!(Arc::ptr_eq(&held, &TinygradBackend::kernels().unwrap()));
            TinygradBackend::use_test_kernels();
            assert!(Arc::ptr_eq(&held, &TinygradBackend::kernels().unwrap()));
        }
    }
}
