//! What a device's memory was sent and what it gave back, by what for.
//!
//! A device's loader counts the bytes it copies to the device and from it.
//! Here they are counted again by purpose: what the thread that held the
//! device was doing. The purpose is the session's, said when the device is
//! taken, so the counts cost two additions a copy and nothing is guessed.
//!
//! This is for seeing where a proof's copies come from
//! (`docs/METAL_ONE_MEMORY.md`, step 5.2). Nothing reads the counts but a
//! report and the tests.

use std::sync::atomic::{AtomicU64, Ordering};

/// What a thread holds a device for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum For {
    /// Nothing that is counted apart: giving memory back, asking a count.
    /// A copy counted here is one that no purpose was said for.
    Other,
    /// Hashing a tree: columns sent to be hashed, and hashes fetched.
    Hashing,
    /// The FFT, either way.
    Transform,
    /// A column of the host's sent to stay on the device.
    Kept,
    /// A point's weights for a domain.
    Weights,
    /// The sum of a column times a point's weights.
    Sums,
    /// FRI's quotients: the numerators and their combination.
    Quotients,
    /// FRI's folds.
    Folds,
    /// A table's constraints.
    Constraints,
    /// The lookup argument's columns.
    Lookup,
    /// A column's values at a few rows, read for the host.
    Rows,
    /// A whole column fetched because the host read it.
    ToHost,
    /// A whole column fetched because the device had no room for it.
    MovedOut,
    /// One kernel with its values sent and its result fetched: what a
    /// column too small to stay on the device is done with.
    Launch,
}

/// Every purpose, in the order a report gives them.
const ALL: [For; 14] = [
    For::Hashing,
    For::Transform,
    For::Kept,
    For::Weights,
    For::Sums,
    For::Quotients,
    For::Folds,
    For::Constraints,
    For::Lookup,
    For::Rows,
    For::ToHost,
    For::MovedOut,
    For::Launch,
    For::Other,
];

impl For {
    /// The purpose in a report's words.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Other => "no purpose said",
            Self::Hashing => "hashing a tree",
            Self::Transform => "the FFT",
            Self::Kept => "a host's column sent to stay",
            Self::Weights => "a point's weights",
            Self::Sums => "a column times weights",
            Self::Quotients => "FRI's quotients",
            Self::Folds => "FRI's folds",
            Self::Constraints => "a table's constraints",
            Self::Lookup => "the lookup columns",
            Self::Rows => "rows read for the host",
            Self::ToHost => "a column the host read",
            Self::MovedOut => "a column moved out for room",
            Self::Launch => "a kernel with its values sent",
        }
    }
}

static SENT: [AtomicU64; ALL.len()] = [const { AtomicU64::new(0) }; ALL.len()];
static FETCHED: [AtomicU64; ALL.len()] = [const { AtomicU64::new(0) }; ALL.len()];

/// Counts `bytes` copied to the device for `purpose`.
pub(super) fn sent(purpose: For, bytes: u64) {
    SENT[purpose as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// Counts `bytes` copied from the device for `purpose`.
pub(super) fn fetched(purpose: For, bytes: u64) {
    FETCHED[purpose as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// The bytes this process has sent to a device and fetched from it for
/// each purpose, by its name: every purpose, those of nothing too.
pub(super) fn by_purpose() -> Vec<(&'static str, u64, u64)> {
    ALL.iter()
        .map(|&purpose| {
            (
                purpose.name(),
                SENT[purpose as usize].load(Ordering::Relaxed),
                FETCHED[purpose as usize].load(Ordering::Relaxed),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{by_purpose, For, ALL};

    #[test]
    fn every_purpose_is_reported_once_by_a_name_of_its_own() {
        let names: Vec<&str> = ALL.iter().map(|purpose| purpose.name()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len());
        // Each has a count of its own: a purpose is its place in them.
        let mut places: Vec<usize> = ALL.iter().map(|&purpose| purpose as usize).collect();
        places.sort_unstable();
        assert_eq!(places, (0..ALL.len()).collect::<Vec<_>>());
        assert_eq!(For::Other as usize, 0);
        let rows = by_purpose();
        assert_eq!(rows.len(), ALL.len());
        assert_eq!(rows.last().unwrap().0, "no purpose said");
        assert_eq!(rows[0].0, "hashing a tree");
    }
}
