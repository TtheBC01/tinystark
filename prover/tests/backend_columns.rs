//! The tinygrad backend's own column, against the SIMD backend's.
//!
//! The backend's columns of the base field are a type of its own. The
//! operations it does with kernels are held to the SIMD backend's results by
//! the other tests of the backend. These hold the ones it still leaves to
//! the SIMD backend, most of which no proof of ours reaches: each is handed
//! the backend's columns as the SIMD backend's, borrowed, written or moved,
//! and must give that backend's result and leave what it was lent as it was.
//!
//! None of them needs a kernel.

#![cfg(feature = "tinygrad-backend")]

mod common;

use common::Lcg;

use stwo::core::circle::{CirclePoint, SECURE_FIELD_CIRCLE_GEN};
use stwo::core::fields::m31::{BaseField, P};
use stwo::core::fields::qm31::SecureField;
use stwo::core::poly::circle::{CanonicCoset, CircleDomain};
use stwo::prover::backend::simd::column::BaseColumn;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::backend::{Col, Column, ColumnOps};
use stwo::prover::fri::FriOps;
use stwo::prover::poly::circle::{CircleCoefficients, CircleEvaluation, PolyOps, SecureEvaluation};
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::secure_column::SecureColumnByCoords;
use stwo::prover::vcs_lifted::ops::PackLeavesOps;
use stwo::prover::AccumulationOps;
use tinystark_prover::backend::{calls, DeviceColumn, ProverBackend, TinygradBackend};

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

/// A column's values as the words they are held in, with nothing reduced,
/// whichever backend's column it is.
fn words(column: &impl Column<BaseField>) -> Vec<u32> {
    column.to_cpu().iter().map(|value| value.0).collect()
}

/// Values below P, some of them zero and, if `with_p`, some zeros held as P.
fn column(rng: &mut Lcg, len: usize, with_p: bool) -> Vec<u32> {
    (0..len)
        .map(|i| match (rng.element(), i % 7) {
            (_, 3) if with_p => P,
            (_, 5) => 0,
            (value, _) => value,
        })
        .collect()
}

type Four = [Vec<u32>; 4];

fn four(rng: &mut Lcg, len: usize, with_p: bool) -> Four {
    std::array::from_fn(|_| column(rng, len, with_p))
}

fn secure<B: ProverBackend>(coordinates: &Four) -> SecureColumnByCoords<B> {
    SecureColumnByCoords {
        columns: std::array::from_fn(|c| B::column(held(&coordinates[c]))),
    }
}

fn four_of<B: ProverBackend>(column: &SecureColumnByCoords<B>) -> Four {
    std::array::from_fn(|c| words(&column.columns[c]))
}

fn point(index: u128) -> CirclePoint<SecureField> {
    SECURE_FIELD_CIRCLE_GEN.mul(index)
}

/// Sizes below, at and above the SIMD backend's vector of 16, and one that
/// is many vectors.
const LOG_SIZES: [u32; 6] = [1, 3, 4, 5, 8, 12];

#[test]
fn a_column_added_to_another_is_the_simd_backends_sum() {
    let mut rng = Lcg(1201);
    let asked = calls::of("ACCUMULATE");
    for log_size in LOG_SIZES {
        for with_p in [false, true] {
            let (into, other) = (
                four(&mut rng, 1 << log_size, with_p),
                four(&mut rng, 1 << log_size, with_p),
            );
            let mut want = secure::<SimdBackend>(&into);
            SimdBackend::accumulate(&mut want, &secure(&other));
            let mut made = secure::<TinygradBackend>(&into);
            let lent = secure::<TinygradBackend>(&other);
            TinygradBackend::accumulate(&mut made, &lent);
            assert!(four_of(&made) == four_of(&want), "2^{log_size}");
            assert!(four_of(&made) != into, "2^{log_size}");
            // The column that was written is whole, and the one that was
            // read is as it was and its owner's still.
            assert_eq!(made.len(), 1 << log_size);
            assert!(four_of(&lent) == other, "2^{log_size}");
            // Once more into the same column: it was put back where the
            // backend finds it.
            SimdBackend::accumulate(&mut want, &secure(&other));
            TinygradBackend::accumulate(&mut made, &lent);
            assert!(four_of(&made) == four_of(&want), "2^{log_size}, twice");
        }
    }
    assert_eq!(calls::of("ACCUMULATE") - asked, 4 * LOG_SIZES.len() as u64);
}

#[test]
fn columns_lifted_and_added_are_the_simd_backends_sum() {
    let mut rng = Lcg(1202);
    for sizes in [vec![4u32], vec![4, 5], vec![5, 6, 9], vec![4, 8, 10, 12]] {
        let columns: Vec<Four> = sizes
            .iter()
            .enumerate()
            .map(|(index, log_size)| four(&mut rng, 1 << log_size, index % 2 == 1))
            .collect();
        let want = SimdBackend::lift_and_accumulate(columns.iter().map(secure).collect()).unwrap();
        let made =
            TinygradBackend::lift_and_accumulate(columns.iter().map(secure).collect()).unwrap();
        assert_eq!(made.len(), 1 << sizes.last().unwrap());
        assert!(four_of(&made) == four_of(&want), "{sizes:?}");
    }
    assert!(TinygradBackend::lift_and_accumulate(Vec::new()).is_none());
}

#[test]
fn an_evaluation_is_decomposed_as_the_simd_backend_does() {
    let mut rng = Lcg(1203);
    for log_size in [4u32, 5, 8, 12] {
        let values = four(&mut rng, 1 << log_size, log_size % 2 == 0);
        let (want, want_lambda) =
            SimdBackend::decompose(&SecureEvaluation::new(domain(log_size), secure(&values)));
        let lent = SecureEvaluation::<TinygradBackend, _>::new(domain(log_size), secure(&values));
        let (made, lambda) = TinygradBackend::decompose(&lent);
        assert_eq!(lambda, want_lambda, "2^{log_size}");
        assert_eq!(made.domain, want.domain, "2^{log_size}");
        assert!(
            four_of(&made.values) == four_of(&want.values),
            "2^{log_size}"
        );
        assert!(four_of(&lent.values) == values, "2^{log_size}");
    }
}

#[test]
fn a_polynomial_is_evaluated_extended_and_split_as_the_simd_backend_does() {
    let mut rng = Lcg(1204);
    let simd_tree = SimdBackend::precompute_twiddles(domain(13).half_coset);
    let tree = TinygradBackend::precompute_twiddles(domain(13).half_coset);
    for log_size in LOG_SIZES {
        for with_p in [false, true] {
            let values = column(&mut rng, 1 << log_size, with_p);
            let at = point(77 + u128::from(log_size));
            let what = format!("2^{log_size}");

            // From its coefficients, at a point.
            let simd = CircleCoefficients::<SimdBackend>::new(held(&values));
            let ours = CircleCoefficients::<TinygradBackend>::new(held(&values).into());
            assert_eq!(
                TinygradBackend::eval_at_point(&ours, at),
                SimdBackend::eval_at_point(&simd, at),
                "{what}"
            );
            assert!(words(&ours.coeffs) == values, "{what}");

            // From its values, at a point, by folding.
            let simd_eval = CircleEvaluation::<SimdBackend, BaseField, BitReversedOrder>::new(
                domain(log_size),
                held(&values),
            );
            let our_eval = CircleEvaluation::<TinygradBackend, BaseField, BitReversedOrder>::new(
                domain(log_size),
                held(&values).into(),
            );
            assert_eq!(
                TinygradBackend::eval_at_point_by_folding(&our_eval, at, &tree),
                SimdBackend::eval_at_point_by_folding(&simd_eval, at, &simd_tree),
                "{what}"
            );
            assert!(words(&our_eval.values) == values, "{what}");

            // To more coefficients.
            let want = SimdBackend::extend(&simd, log_size + 1);
            let made = TinygradBackend::extend(&ours, log_size + 1);
            assert_eq!(made.coeffs.len(), 2 << log_size, "{what}");
            assert!(words(&made.coeffs) == words(&want.coeffs), "{what}");
            assert!(words(&ours.coeffs) == values, "{what}");

            // Into its two halves.
            let (want_left, want_right) = SimdBackend::split_at_mid(simd);
            let (left, right) = TinygradBackend::split_at_mid(ours);
            assert!(words(&left.coeffs) == words(&want_left.coeffs), "{what}");
            assert!(words(&right.coeffs) == words(&want_right.coeffs), "{what}");
        }
    }
}

#[test]
fn a_column_is_bit_reversed_as_the_simd_backend_does() {
    let mut rng = Lcg(1205);
    let asked = calls::of("BIT_REVERSE");
    for log_size in LOG_SIZES {
        let values = column(&mut rng, 1 << log_size, true);
        let mut want = held(&values);
        <SimdBackend as ColumnOps<BaseField>>::bit_reverse_column(&mut want);
        let mut made: DeviceColumn = held(&values).into();
        <TinygradBackend as ColumnOps<BaseField>>::bit_reverse_column(&mut made);
        assert!(words(&made) == words(&want), "2^{log_size}");
        if log_size > 1 {
            assert!(words(&made) != values, "2^{log_size}");
        }
    }
    assert!(calls::of("BIT_REVERSE") - asked >= LOG_SIZES.len() as u64);
}

#[test]
fn leaves_are_packed_as_the_simd_backend_packs_them() {
    let mut rng = Lcg(1206);
    for log_size in [4u32, 5, 9] {
        let values = four(&mut rng, 1 << log_size, true);
        let simd: [BaseColumn; 4] = std::array::from_fn(|c| held(&values[c]));
        let ours: [Col<TinygradBackend, BaseField>; 4] =
            std::array::from_fn(|c| held(&values[c]).into());
        let want = <SimdBackend as PackLeavesOps>::pack_leaves_input(&simd.each_ref());
        let made = <TinygradBackend as PackLeavesOps>::pack_leaves_input(&ours.each_ref());
        assert_eq!(made.len(), want.len());
        for (index, (made, want)) in made.iter().zip(&want).enumerate() {
            assert_eq!(made.len(), want.len(), "2^{log_size}, column {index}");
            assert!(words(made) == words(want), "2^{log_size}, column {index}");
        }
        for (ours, values) in ours.iter().zip(&values) {
            assert!(words(ours) == *values, "2^{log_size}");
        }
    }
}

#[test]
fn a_column_the_prover_built_is_the_backends_without_a_copy() {
    let mut rng = Lcg(1207);
    let values = column(&mut rng, 1 << 9, true);
    let built = held(&values);
    let place = built.data.as_ptr();
    let ours = TinygradBackend::column(built);
    assert_eq!(ours.host().data.as_ptr(), place);
    assert!(words(&ours) == values);
    // The SIMD backend takes the column as it is.
    let built = held(&values);
    let place = built.data.as_ptr();
    assert_eq!(SimdBackend::column(built).data.as_ptr(), place);
}
