//! The tinygrad backend's kernels: a pack read, compiled, loaded and launched.
//!
//! A **kernel pack** is written by tinygrad, in Python, by
//! `python -m tinystark kernels` (`python/tinystark/kernels.py`). It holds
//! each kernel as a C function, as tinygrad rendered it for the CPU, and a
//! manifest that says what each computes and what it takes. This module is
//! everything the prover needs to run one, and it needs no Python:
//!
//! 1. read the manifest and hold the source to the hash in it;
//! 2. compile the source into a shared library with the system's C compiler,
//!    once, and keep the library;
//! 3. open the library and find each kernel's function;
//! 4. launch: hand a function its buffers.
//!
//! **A pack is code.** Opening one compiles and runs what is in it, with the
//! prover's own rights. A pack and its build directory belong where the
//! prover's binary does, writable by no one who may not replace the prover.
//! The hash in the manifest is against two kernels passing for one, and
//! against a file cut short. It is no defence against whoever wrote the pack.
//!
//! The operations, each a driver over a few kernels. A driver moves values
//! to where a kernel reads them and hands pieces of the work to threads. It
//! does no arithmetic: every sum, product and hash is a kernel's.
//!
//! - `kernels/blake2s.rs`: BLAKE2s's compression function on many rows at
//!   once, and on it the hashing of a Merkle tree's leaves and layers.
//! - `kernels/fft.rs`: the layers of the circle FFT in both directions, and
//!   on them the proof library's `interpolate` and `evaluate` for columns
//!   of any size.
//! - `kernels/sum.rs`: the inner product of a column with weights in the
//!   extension field, which is the proof library's evaluation of a column
//!   at a point outside its domain.
//! - `kernels/secure.rs`: FRI's quotients and folds, on columns of the
//!   extension field: the numerators of a sample point, the quotient at
//!   every row, and the fold of a line and of a circle.
//! - `kernels/lookup.rs`: the lookup argument's columns: the fractions of a
//!   table's entries, their sum over the rows, and the last column's
//!   running sum.
//! - `kernels/constraints.rs`: a table's constraints, each by the kernel of
//!   its structure. These are a model's own: a pack has them for the model
//!   it was written for.
//!
//! **A pack for a device** is beside the CPU's, in a directory of the
//! device's name: for a CUDA card, `cuda`. It holds each of its kernels as
//! what tinygrad had the device's compiler make, which for a card is PTX,
//! and its manifest says how each is launched. The device is reached
//! through a loader, which is its memory, its copies and its launches:
//! `kernels/cuda.rs` is a CUDA card's, and the rest of this module knows it
//! as `card` and by nothing of CUDA's. A prover with a device's pack still
//! has the CPU's, and does
//! with it what the device's pack has no kernel for: columns too small to be
//! worth a trip to the device, and the sums.
//!
//! **A column may stay on the device.** `kernels/resident.rs` is a column's
//! values in the device's memory, from the operation that made them until
//! something on the host reads them or the device has no room. The FFT's
//! drivers leave their results there, and the hashing of a tree reads them
//! there. `kernels/opening.rs` is what follows a commitment, from columns
//! that are there: a column at a point, FRI's quotient and FRI's folds. A
//! table's constraints are evaluated there from its columns where they
//! are, its lookup columns' fractions are made there, and a column is
//! opened at a proof's queries by a few values read together:
//! `docs/DEVICE_COLUMNS.md`. What is left to the CPU's kernels is a column
//! too small for a launch, and the lookup argument's sums.
//!
//! **On a Mac the host's large allocations are mappings of their own**:
//! `kernels/pages.rs` is the process's allocator there, so that a column in
//! host memory is memory Metal can run a kernel on
//! (`docs/METAL_ONE_MEMORY.md`). It is installed nowhere else. And a
//! column there is lent to the GPU, not sent: the loader makes a buffer
//! that is the column's memory, and a driver reads it as a column on the
//! device. A card's memory is its own, and what it reads is sent. What the
//! GPU makes to be kept as a column is written in host memory the same
//! way, where the host reads it: nothing is fetched, and a column is in
//! one place. A card's results are the card's, and are fetched.

mod blake2s;
mod constraints;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod cuda;
mod fft;
mod lookup;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal;
mod opening;
#[cfg(unix)]
mod pages;
mod resident;
mod secure;
mod sum;
mod traffic;

// The loader of the device this build has beyond the CPU. Everything else
// here says `card`, and does not know which loader that is: a device's
// memory, its copies, its launches and its addresses are the loader's, and
// so are the name a pack calls the device by, the pack's directory and what
// its kernels are compiled to. One build has one loader, picked here: the
// GPU of an Apple-silicon Mac through Metal, and a CUDA card anywhere else.
// A Mac has no CUDA driver and no other machine has Metal.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
use cuda as card;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use metal as card;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use serde::Deserialize;
use stwo::core::vcs::blake2_hash::Blake2sHasher;

pub use constraints::{
    Constraint, ConstraintValue, DeviceConstraint, DeviceConstraintValue, CONSTRAINT_LOG_ROWS,
};
pub use fft::{
    DeviceEvaluation, DeviceInterpolation, Direction, Evaluation, Interpolation, BLOCK_LOG_SIZE,
    MIN_FFT_LOG_SIZE,
};
pub use lookup::{LookupEntry, LookupValue, Multiplicity, LOOKUP_ELEMENTS, LOOKUP_TUPLE};
pub use opening::{DeviceQuotientTerm, WEIGHT_CONSTANTS};
#[cfg(unix)]
pub use pages::{host_mapped, Mapped, LARGE_BYTES};
pub(crate) use resident::{words_of, words_of_mut};
pub use resident::{
    CardColumn, CardWords, DeviceColumns, Layout, LentColumn, Pinned, Place, Placed,
    DEVICE_MEMORY_VARIABLE,
};
pub use secure::{Fold, QuotientTerm, MIN_SECURE_LOG_ROWS, QUOTIENT_CONSTANTS};
pub use sum::{MAX_INNER_PRODUCT_LOG_ROWS, MIN_INNER_PRODUCT_LOG_ROWS};
pub use traffic::For;

/// The pack format this prover reads.
pub const FORMAT: &str = "tinystark-kernels/4";
const MANIFEST_FILE: &str = "kernels.json";
/// The device every pack is for, and the others a prover may have a loader
/// for: a CUDA card, and the GPU of an Apple-silicon Mac.
pub const CPU: &str = "CPU";
pub const CUDA: &str = "CUDA";
pub const METAL: &str = "METAL";
/// The device this build has a loader for beyond the CPU, by tinygrad's
/// name for it; the directory of its pack, beside the CPU's; what its
/// kernels are in a pack, as the pack's manifest says it; and the file of
/// the pack that Python writes them into.
pub const DEVICE: &str = card::NAME;
pub const DEVICE_DIRECTORY: &str = card::DIRECTORY;
pub const DEVICE_LANGUAGE: &str = card::LANGUAGE;
pub const DEVICE_IMAGE_FILE: &str = card::IMAGE_FILE;
/// The environment variable that names the device to compute on, for a
/// process that was not told another way: `CPU`, which is what it is when
/// unset, or [`DEVICE`], with a card's number where it is not the first,
/// as [`device_of`] reads it. A list of several is for the `prove` command
/// to hand proofs out to (`handout.rs`), and is no device's name here.
pub use crate::handout::DEVICE_VARIABLE;
/// The environment variable that names the directory of the device's pack,
/// where that is not the directory of the device's name inside the CPU's
/// pack.
pub const DEVICE_PACK_VARIABLE: &str = "TINYSTARK_DEVICE_PACK";

/// A device's name as tinygrad has it, taken apart: what the device is,
/// [`CPU`] or [`DEVICE`], and its number, which follows a colon and is 0
/// where there is none. `CUDA` is `CUDA:0`, the machine's first card, and
/// `CUDA:1` its second.
///
/// Refused: a name that is neither device's; what follows a colon and is
/// not a number in digits; and a number other than 0 for the CPU, or for a
/// device a machine has one of. Whether the machine has a card of the
/// number is asked when the device is opened.
pub fn device_of(name: &str) -> Result<(&'static str, usize), String> {
    let (kind, number) = match name.split_once(':') {
        Some((kind, number)) => (kind, Some(number)),
        None => (name, None),
    };
    let kind = match kind {
        CPU => CPU,
        kind if kind == card::NAME => card::NAME,
        _ => {
            return Err(format!(
                "unknown device {name:?}: the devices are {CPU:?} and {:?}",
                card::NAME
            ))
        }
    };
    let number = match number {
        None => 0,
        Some(digits)
            if !digits.is_empty() && digits.bytes().all(|digit| digit.is_ascii_digit()) =>
        {
            digits
                .parse::<usize>()
                .map_err(|_| format!("unknown device {name:?}: no machine has that many"))?
        }
        Some(_) => {
            return Err(format!(
                "unknown device {name:?}: what follows the colon is the device's number, in \
                 digits, as in \"CUDA:1\""
            ))
        }
    };
    if number != 0 && (kind == CPU || !card::NUMBERED) {
        return Err(format!(
            "unknown device {name:?}: {kind} takes no number but 0, a machine having one"
        ));
    }
    Ok((kind, number))
}

const EVALUATE_LAYER: &str = "evaluate_layer";
const INTERPOLATE_LAYER: &str = "interpolate_layer";
const SCALE: &str = "scale";
const INNER_PRODUCT: &str = "inner_product";
const ACCUMULATE_NUMERATORS: &str = "accumulate_numerators";
const COMBINE_QUOTIENTS: &str = "combine_quotients";
const FOLD_LINE: &str = "fold_line";
const FOLD_CIRCLE_INTO_LINE: &str = "fold_circle_into_line";
const CONSTRAINT: &str = "constraint";
const LOOKUP_FRACTIONS: &str = "lookup_fractions";
const SUM_ROWS: &str = "sum_rows";
const PREFIX_SUM: &str = "prefix_sum";
const BLAKE2S_COMPRESS: &str = "blake2s_compress";
const BLAKE2S_COMPRESS_PAIRS: &str = "blake2s_compress_pairs";
const LIFT: &str = "lift";
const BARYCENTRIC_WEIGHTS: &str = "barycentric_weights";
const INNER_PRODUCT_PARTS: &str = "inner_product_parts";
const NEIGHBOUR: &str = "neighbour";
const PICK: &str = "pick";

/// The environment variable that names the C compiler. Unset, it is `cc`.
pub const COMPILER_VARIABLE: &str = "CC";
/// What the compiler is asked for, beyond a shared library. `-march=native`
/// makes the library this machine's: a build directory is not to be moved
/// to another.
const COMPILER_FLAGS: [&str; 3] = ["-O2", "-march=native", "-fPIC"];

// ---------------------------------------------------------------------------
// The manifest
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestJson {
    format: String,
    device: String,
    language: String,
    /// For a card's pack: the compute capability its kernels were compiled
    /// for, as the compiler names it.
    #[serde(default)]
    arch: Option<String>,
    /// For a Metal pack: the version of Metal's shading language its
    /// kernels were compiled as, as tinygrad asks the compiler for it.
    #[serde(default)]
    language_version: Option<String>,
    tinygrad: String,
    source: SourceJson,
    kernels: Vec<KernelJson>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceJson {
    file: String,
    blake2s: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KernelJson {
    operation: String,
    log_size: u32,
    /// Absent for an operation that has no layers.
    #[serde(default)]
    layer: Option<u32>,
    /// For a constraint's kernel, the name of the structure it is of.
    #[serde(default)]
    structure: Option<String>,
    /// For a kernel that moves a column to a neighbouring row: by how many
    /// places.
    #[serde(default)]
    step: Option<i32>,
    function: String,
    arguments: Vec<ArgumentJson>,
    /// For a device's kernel: how many groups of threads it is launched as,
    /// along three axes, and how many threads a group has.
    #[serde(default)]
    global: Option<[u32; 3]>,
    #[serde(default)]
    local: Option<[u32; 3]>,
    /// For a device's kernel: where its image is in the pack's file of
    /// them, the first byte and how many.
    #[serde(default)]
    image: Option<(usize, usize)>,
    /// Whether the manifest is of a device other than the CPU: not read
    /// from it, and set once it has been.
    #[serde(skip)]
    on_device: bool,
}

#[derive(Deserialize, PartialEq, Eq, Debug)]
#[serde(deny_unknown_fields)]
struct ArgumentJson {
    role: String,
    dtype: String,
    size: usize,
}

impl ArgumentJson {
    fn uint32(role: &str, size: usize) -> Self {
        Self {
            role: role.into(),
            dtype: "uint32".into(),
            size,
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

// ---------------------------------------------------------------------------
// The system's loader
// ---------------------------------------------------------------------------
//
// Four functions of the C library, declared by hand: a crate for them would
// be a new dependency for four lines.

#[cfg(unix)]
mod loader {
    use super::*;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    /// Resolve every symbol now, and keep them out of the way of other
    /// libraries' names.
    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0;

    /// An open shared library. Its functions are good until it is dropped.
    pub struct Library(*mut c_void);

    // SAFETY: the handle is only read after the library is open: `dlsym` may
    // be called from any thread, and the kernels keep no state.
    unsafe impl Send for Library {}
    unsafe impl Sync for Library {}

    fn last_error() -> String {
        // SAFETY: `dlerror` returns null or a C string that is good until the
        // next call into the loader on this thread; it is copied at once.
        unsafe {
            let message = dlerror();
            if message.is_null() {
                "the loader gave no reason".into()
            } else {
                CStr::from_ptr(message).to_string_lossy().into_owned()
            }
        }
    }

    impl Library {
        /// Opens a library of the system's by its name, which the loader
        /// looks for where the system keeps its libraries: for a device's
        /// driver, which is the machine's and not a pack's.
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        pub fn named(name: &str) -> Result<Self, String> {
            let plain = name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-');
            if name.is_empty() || !plain {
                return Err(format!("{name:?} is not a library's name"));
            }
            let c_name = CString::new(name).expect("no zero byte, checked above");
            // SAFETY: `c_name` is a C string that outlives the call. Opening
            // a library runs its initializers: this one is the system's.
            let handle = unsafe { dlopen(c_name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                return Err(format!("opening {name}: {}", last_error()));
            }
            Ok(Self(handle))
        }

        /// Opens the library at `path`, which must be absolute: a bare name
        /// would be searched for in the system's library directories.
        pub fn open(path: &Path) -> Result<Self, String> {
            if !path.is_absolute() {
                return Err(format!("{} is not an absolute path", path.display()));
            }
            let name = CString::new(path.as_os_str().as_encoded_bytes())
                .map_err(|_| format!("{} has a zero byte in its name", path.display()))?;
            // SAFETY: `name` is a C string that outlives the call. Opening a
            // library runs its initializers: see the module's note on what a
            // pack is.
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                return Err(format!("opening {}: {}", path.display(), last_error()));
            }
            Ok(Self(handle))
        }

        /// The address of the function `name`, which the library must have.
        pub fn function(&self, name: &str) -> Result<*mut c_void, String> {
            let symbol =
                CString::new(name).map_err(|_| format!("{name:?} has a zero byte in it"))?;
            // SAFETY: the handle is an open library's, and `symbol` is a C
            // string that outlives the call.
            let address = unsafe { dlsym(self.0, symbol.as_ptr()) };
            if address.is_null() {
                return Err(format!(
                    "the library has no function {name}: {}",
                    last_error()
                ));
            }
            Ok(address)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: the handle was opened once and is closed once. Nothing
            // holds a function of the library past the pack that owns it.
            unsafe {
                dlclose(self.0);
            }
        }
    }
}

#[cfg(not(unix))]
mod loader {
    use super::*;

    pub struct Library;

    impl Library {
        pub fn named(_name: &str) -> Result<Self, String> {
            Err("kernels are loaded on Linux and macOS only".into())
        }

        pub fn open(_path: &Path) -> Result<Self, String> {
            Err("kernels are loaded on Linux and macOS only".into())
        }

        pub fn function(&self, _name: &str) -> Result<*mut c_void, String> {
            Err("kernels are loaded on Linux and macOS only".into())
        }
    }
}

use loader::Library;

// ---------------------------------------------------------------------------
// Compiling a pack's source
// ---------------------------------------------------------------------------

/// The C compiler: what [`COMPILER_VARIABLE`] names, or `cc`.
fn compiler() -> String {
    match std::env::var(COMPILER_VARIABLE) {
        Ok(name) if !name.trim().is_empty() => name,
        _ => "cc".into(),
    }
}

static TEMPORARY: AtomicUsize = AtomicUsize::new(0);

/// The shared library of a pack's source in `build_dir`, compiled now if it
/// is not there. Its name is a hash of the source's hash, the compiler's
/// name and the flags, so another source, compiler or set of flags is
/// another library.
fn library_of(
    source: &Path,
    source_hash: &str,
    build_dir: &Path,
    compiler: &str,
) -> Result<PathBuf, String> {
    let key = format!("{source_hash}\n{compiler}\n{}", COMPILER_FLAGS.join(" "));
    let name = hex(&Blake2sHasher::hash(key.as_bytes()).0[..16]);
    std::fs::create_dir_all(build_dir)
        .map_err(|why| format!("creating {}: {why}", build_dir.display()))?;
    let build_dir = build_dir
        .canonicalize()
        .map_err(|why| format!("{}: {why}", build_dir.display()))?;
    let library = build_dir.join(format!("kernels-{name}.so"));
    if library.is_file() {
        return Ok(library);
    }
    // Compiled under another name and then renamed, so that a library is
    // either whole or absent whoever else is compiling the same one.
    let unfinished = build_dir.join(format!(
        "kernels-{name}.{}.{}.tmp",
        std::process::id(),
        TEMPORARY.fetch_add(1, Ordering::Relaxed)
    ));
    let output = Command::new(compiler)
        .args(COMPILER_FLAGS)
        .arg("-shared")
        .arg("-o")
        .arg(&unfinished)
        .arg(source)
        .output()
        .map_err(|why| {
            format!(
                "running the C compiler {compiler:?}: {why}. The tinygrad backend's kernels \
                 for the CPU are C, and need one; {COMPILER_VARIABLE} names it"
            )
        })?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&unfinished);
        let said = String::from_utf8_lossy(&output.stderr);
        let said: String = said.chars().take(2000).collect();
        return Err(format!(
            "{compiler} did not compile {}: {said}",
            source.display()
        ));
    }
    std::fs::rename(&unfinished, &library)
        .map_err(|why| format!("keeping {}: {why}", library.display()))?;
    Ok(library)
}

// ---------------------------------------------------------------------------
// A pack
// ---------------------------------------------------------------------------

/// A pack's manifest and the file it names, read and held to the manifest's
/// hash.
struct Read {
    manifest: ManifestJson,
    source_path: PathBuf,
    /// The bytes of the file the manifest names: the C source, or a
    /// device's images.
    source: Vec<u8>,
    hash: String,
}

impl Read {
    fn of(pack_dir: &Path, on_device: bool) -> Result<Self, String> {
        let manifest_path = pack_dir.join(MANIFEST_FILE);
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|why| format!("reading {}: {why}", manifest_path.display()))?;
        let mut manifest: ManifestJson = serde_json::from_str(&text)
            .map_err(|why| format!("{}: {why}", manifest_path.display()))?;
        if manifest.format != FORMAT {
            return Err(format!(
                "{} is of format {:?}; this prover reads {FORMAT:?}. Write the kernels again",
                manifest_path.display(),
                manifest.format
            ));
        }
        for kernel in &mut manifest.kernels {
            kernel.on_device = on_device;
        }
        // The source is a file of the pack's own directory, by a plain name.
        let file = &manifest.source.file;
        if file.is_empty() || file.contains(['/', '\\']) || file.starts_with('.') {
            return Err(format!("{file:?} is not the name of a file in the pack"));
        }
        let source_path = pack_dir.join(file);
        let source = std::fs::read(&source_path)
            .map_err(|why| format!("reading {}: {why}", source_path.display()))?;
        let hash = hex(&Blake2sHasher::hash(&source).0);
        if hash != manifest.source.blake2s {
            return Err(format!(
                "{} is not the file its manifest was written for: write the kernels again",
                source_path.display()
            ));
        }
        Ok(Self {
            manifest,
            source_path,
            source,
            hash,
        })
    }
}

/// What each kernel of a manifest is, once its record has been checked
/// against what its operation takes.
fn wanted_of(kernels: &[KernelJson]) -> Result<Vec<(Wanted, &KernelJson)>, String> {
    {
        let mut wanted = Vec::new();
        let mut seen = BTreeSet::new();
        for kernel in kernels {
            let name = &kernel.function;
            let plain = name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
            if name.is_empty() || !plain {
                return Err(format!("{name:?} is not a function's name"));
            }
            if kernel.step.is_some() && kernel.operation != NEIGHBOUR {
                return Err(format!(
                    "{name} is said to move a column by a step, and is no kernel that does"
                ));
            }
            let (what, described) = match kernel.operation.as_str() {
                BLAKE2S_COMPRESS => (
                    Wanted::Compress(kernel.log_size, blake2s::order_of(kernel)?),
                    format!("the compression of 2^{} rows", kernel.log_size),
                ),
                EVALUATE_LAYER => fft::layer_of(kernel, Direction::Evaluate)?,
                INTERPOLATE_LAYER => fft::layer_of(kernel, Direction::Interpolate)?,
                SCALE => fft::scale_of(kernel)?,
                INNER_PRODUCT => sum::inner_product_of(kernel)?,
                ACCUMULATE_NUMERATORS => secure::numerators_of(kernel)?,
                COMBINE_QUOTIENTS => secure::quotient_of(kernel)?,
                FOLD_LINE => secure::fold_of(kernel, Fold::Line)?,
                FOLD_CIRCLE_INTO_LINE => secure::fold_of(kernel, Fold::CircleIntoLine)?,
                CONSTRAINT => constraints::constraint_of(kernel)?,
                LOOKUP_FRACTIONS => lookup::fractions_of(kernel)?,
                SUM_ROWS => lookup::sum_of(kernel)?,
                PREFIX_SUM => lookup::prefix_of(kernel)?,
                BLAKE2S_COMPRESS_PAIRS => blake2s::pairs_of(kernel)?,
                LIFT => blake2s::lift_of(kernel)?,
                BARYCENTRIC_WEIGHTS => opening::weights_of(kernel)?,
                INNER_PRODUCT_PARTS => opening::parts_kernel_of(kernel)?,
                NEIGHBOUR => constraints::neighbour_of(kernel)?,
                PICK => resident::pick_of(kernel)?,
                other => {
                    return Err(format!(
                        "this prover has no operation {other:?}, which {name} is for"
                    ))
                }
            };
            if !seen.insert(described.clone()) {
                return Err(format!("two kernels for {described}"));
            }
            wanted.push((what, kernel));
        }
        Ok(wanted)
    }
}

/// A raw pointer that may cross to another thread: the threads of a driver
/// write to places that no other thread touches.
#[derive(Clone, Copy)]
struct Shared<T>(T);
// SAFETY: see the type's note; the pointers are used only inside a scope
// that outlives the threads and holds the borrows they came from.
unsafe impl<T> Send for Shared<T> {}
// SAFETY: the same: threads that hold one by reference write through it to
// places that are each one thread's.
unsafe impl<T> Sync for Shared<T> {}

impl<T> Shared<T> {
    /// Taken by a method, so that a closure holds the whole of it and not
    /// the pointers inside.
    fn get(self) -> T {
        self.0
    }
}

/// What a kernel of a manifest is, once its record has been checked.
enum Wanted {
    Compress(u32, [u8; blake2s::INPUTS]),
    /// The hashing of a layer of a tree from the one below: the rows a
    /// launch writes, as a power of two, and the order of its inputs.
    CompressPairs(u32, [u8; blake2s::PAIR_INPUTS]),
    /// A lift: the rows a launch writes and the ratio, as powers of two,
    /// and the words of a row.
    Lift(u32, u32, usize),
    /// A point's weights: the rows a launch writes, as a power of two, and
    /// the order of its inputs.
    Weights(u32, Vec<u8>),
    /// The sum of a column times weights, in parts: the rows a launch
    /// sums, as a power of two.
    Parts(u32),
    /// A column's values at a neighbouring row: the rows, as a power of
    /// two, and how many places on.
    Neighbour(u32, i32),
    /// A few values of a column, each from its own place: the order of its
    /// inputs.
    Pick(Vec<u8>),
    Layer(Direction, u32, u32),
    Scale(u32),
    InnerProduct(u32),
    Fold(Fold, u32, Vec<u8>),
    Numerators(u32, usize, Vec<u8>),
    Quotient(u32, Vec<u8>),
    Fractions(u32, usize, Vec<u8>),
    SumRows(u32, Vec<u8>),
    PrefixSum(u32, Vec<u8>),
    Constraint {
        structure: String,
        log_rows: u32,
        values: usize,
        base: usize,
        secure: usize,
        order: Vec<u8>,
    },
}

/// An open kernel pack.
pub struct KernelPack {
    /// BLAKE2s's compression by how many rows a call does, as a power of
    /// two.
    compress: BTreeMap<u32, blake2s::Compress>,
    /// How many rows this pack's compression kernels have compressed: of
    /// columns, for leaves, and of pairs of hashes, for layers.
    compressions: [AtomicU64; 2],
    /// The FFT's layers by direction, size and layer.
    layers: BTreeMap<(Direction, u32, u32), fft::Layer>,
    /// `scale` by size.
    scales: BTreeMap<u32, fft::Layer>,
    /// How many values this pack's kernels have taken through a whole
    /// `evaluate` and through a whole `interpolate`.
    transformed: [AtomicU64; 2],
    /// The inner product by how many rows a call sums, as a power of two.
    inner_products: BTreeMap<u32, sum::InnerProduct>,
    /// How many rows this pack's inner products have summed.
    summed: AtomicU64,
    /// FRI's folds by which and by the rows a call writes, as a power of
    /// two.
    folds: BTreeMap<(Fold, u32), secure::Ordered>,
    /// The sums of numerators by a call's rows, as a power of two, and
    /// columns.
    numerators: BTreeMap<(u32, usize), secure::Ordered>,
    /// The quotient by a call's rows, as a power of two.
    quotients: BTreeMap<u32, secure::Ordered>,
    /// How much these have done: see [`KernelPack::secure_rows`].
    secure_rows: [AtomicU64; 3],
    /// The lookup argument's fractions by a call's rows, as a power of
    /// two, and entries.
    fractions: BTreeMap<(u32, usize), secure::Ordered>,
    /// The sum over rows by a call's rows, as a power of two.
    sums_of_rows: BTreeMap<u32, secure::Ordered>,
    /// The running sum by a call's rows, as a power of two.
    prefix_sums: BTreeMap<u32, secure::Ordered>,
    /// How much these have done: see [`KernelPack::lookup_rows`].
    lookup_rows: [AtomicU64; 3],
    /// The constraints' kernels, by their structures' names.
    constraints: BTreeMap<String, constraints::ConstraintKernel>,
    /// How many rows of constraints these have evaluated.
    constraint_rows: AtomicU64,
    /// What a device's pack gave, beyond the kernels it put among those
    /// above: the compression by a launch's rows, as a power of two; the
    /// FFT's layers and `scale` over whole columns; and the constraints'
    /// kernels of a launch's size.
    device_compress: BTreeMap<u32, blake2s::CardCompress>,
    /// A device's hashing of a layer of a tree from the one below, by the
    /// rows a launch writes, as a power of two; and its lifts, by those
    /// rows and the ratio, as powers of two, and the words of a row.
    device_pairs: BTreeMap<u32, blake2s::CardPairs>,
    device_lifts: BTreeMap<(u32, u32, usize), card::Kernel>,
    /// A device's kernels for a point's weights and for the sum of a column
    /// times them, in parts, by the rows of a launch, as a power of two.
    device_weights: BTreeMap<u32, secure::Ordered>,
    device_parts: BTreeMap<u32, card::Kernel>,
    /// A device's kernels for a column's values at a neighbouring row, by
    /// the rows, as a power of two, and the places on; and its kernel that
    /// reads a few values each from its own place.
    device_neighbours: BTreeMap<(u32, i32), card::Kernel>,
    device_pick: Option<secure::Ordered>,
    /// How many tables have had their constraints evaluated on a device
    /// from columns where they are, and how many their lookup columns made
    /// there.
    device_tables: [AtomicU64; 2],
    /// How many bytes of hashes were fetched from a device once they were
    /// made, and the nanoseconds the copies took.
    hashes_fetched: [AtomicU64; 2],
    device_layers: BTreeMap<(Direction, u32, u32), card::Kernel>,
    device_scales: BTreeMap<u32, card::Kernel>,
    device_constraints: BTreeMap<String, constraints::ConstraintKernel>,
    /// The device whose pack was attached, by its name, what it is, and
    /// which of the machine's it is.
    device: Option<(String, String, usize)>,
    /// How much this pack's kernels for a device have done: see
    /// [`KernelPack::device_work`].
    device_work: AtomicU64,
    tinygrad: String,
    source_hash: String,
    // Dropped last: the functions above are the library's.
    _library: Library,
}

impl KernelPack {
    /// Opens the pack in `pack_dir`, compiling its source into `build_dir`
    /// if that was not done before.
    ///
    /// Refused: a pack of another format, device or language; a source that
    /// is not the one the manifest hashed; a kernel this prover does not
    /// know, or one whose arguments are not what its operation takes; a
    /// function the library lacks.
    pub fn open(pack_dir: &Path, build_dir: &Path) -> Result<Self, String> {
        Self::open_with_compiler(pack_dir, build_dir, &compiler())
    }

    /// [`KernelPack::open`] with the C compiler named, in place of the one
    /// the environment names.
    pub fn open_with_compiler(
        pack_dir: &Path,
        build_dir: &Path,
        compiler: &str,
    ) -> Result<Self, String> {
        let read = Read::of(pack_dir, false)?;
        let manifest = &read.manifest;
        let tinygrad = manifest.tinygrad.clone();
        if manifest.device != CPU
            || manifest.language != "C"
            || manifest.arch.is_some()
            || manifest.language_version.is_some()
        {
            return Err(format!(
                "the kernels in {} are {} for the device {}; the pack a prover opens first is C \
                 for the CPU, and a device's is beside it",
                pack_dir.display(),
                manifest.language,
                manifest.device
            ));
        }
        let Read {
            manifest,
            source_path,
            hash,
            ..
        } = read;
        let wanted = wanted_of(&manifest.kernels)?;

        let library_path = library_of(&source_path, &hash, build_dir, compiler)?;
        let library = Library::open(&library_path)?;
        let mut pack = Self {
            compress: BTreeMap::new(),
            compressions: [AtomicU64::new(0), AtomicU64::new(0)],
            layers: BTreeMap::new(),
            scales: BTreeMap::new(),
            transformed: [AtomicU64::new(0), AtomicU64::new(0)],
            inner_products: BTreeMap::new(),
            summed: AtomicU64::new(0),
            folds: BTreeMap::new(),
            numerators: BTreeMap::new(),
            quotients: BTreeMap::new(),
            secure_rows: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            fractions: BTreeMap::new(),
            sums_of_rows: BTreeMap::new(),
            prefix_sums: BTreeMap::new(),
            lookup_rows: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            constraints: BTreeMap::new(),
            constraint_rows: AtomicU64::new(0),
            device_compress: BTreeMap::new(),
            device_pairs: BTreeMap::new(),
            device_lifts: BTreeMap::new(),
            device_weights: BTreeMap::new(),
            device_parts: BTreeMap::new(),
            device_neighbours: BTreeMap::new(),
            device_pick: None,
            device_tables: [AtomicU64::new(0), AtomicU64::new(0)],
            hashes_fetched: [AtomicU64::new(0), AtomicU64::new(0)],
            device_layers: BTreeMap::new(),
            device_scales: BTreeMap::new(),
            device_constraints: BTreeMap::new(),
            device: None,
            device_work: AtomicU64::new(0),
            tinygrad,
            source_hash: hash,
            _library: library,
        };
        for (what, kernel) in wanted {
            let name = &kernel.function;
            if kernel.global.is_some() || kernel.local.is_some() || kernel.image.is_some() {
                return Err(format!(
                    "{name} is said to be launched or to have an image, as a device's kernel is, \
                     in a pack for the CPU"
                ));
            }
            let address = pack._library.function(name)?;
            // SAFETY, for each: the address is a function's, of the library
            // this pack holds for as long as it holds the function. That it
            // has the signature is what the manifest says of it, which was
            // checked above against what the operation takes, and what
            // tinygrad wrote: the output and then the buffers in the
            // manifest's order.
            match what {
                Wanted::Compress(log_rows, order) => {
                    let function =
                        unsafe { std::mem::transmute::<*mut c_void, blake2s::Function>(address) };
                    pack.compress
                        .insert(log_rows, blake2s::Compress { function, order });
                }
                Wanted::CompressPairs(..)
                | Wanted::Lift(..)
                | Wanted::Weights(..)
                | Wanted::Parts(..)
                | Wanted::Neighbour(..)
                | Wanted::Pick(..) => {
                    return Err(format!(
                        "{name} reads what is left on a device, and is a device's kernel alone"
                    ));
                }
                Wanted::Layer(direction, log_size, layer) => {
                    let function =
                        unsafe { std::mem::transmute::<*mut c_void, fft::Layer>(address) };
                    pack.layers.insert((direction, log_size, layer), function);
                }
                Wanted::Scale(log_size) => {
                    let function =
                        unsafe { std::mem::transmute::<*mut c_void, fft::Layer>(address) };
                    pack.scales.insert(log_size, function);
                }
                Wanted::InnerProduct(log_rows) => {
                    let function =
                        unsafe { std::mem::transmute::<*mut c_void, sum::InnerProduct>(address) };
                    pack.inner_products.insert(log_rows, function);
                }
                // These three keep the address, and choose the function's
                // type by how many buffers the manifest said it reads.
                Wanted::Fold(kind, log_rows, order) => {
                    pack.folds
                        .insert((kind, log_rows), secure::Ordered::new(address, order));
                }
                Wanted::Numerators(log_rows, columns, order) => {
                    pack.numerators
                        .insert((log_rows, columns), secure::Ordered::new(address, order));
                }
                Wanted::Quotient(log_rows, order) => {
                    pack.quotients
                        .insert(log_rows, secure::Ordered::new(address, order));
                }
                Wanted::Fractions(log_rows, entries, order) => {
                    pack.fractions
                        .insert((log_rows, entries), secure::Ordered::new(address, order));
                }
                Wanted::SumRows(log_rows, order) => {
                    pack.sums_of_rows
                        .insert(log_rows, secure::Ordered::new(address, order));
                }
                Wanted::PrefixSum(log_rows, order) => {
                    pack.prefix_sums
                        .insert(log_rows, secure::Ordered::new(address, order));
                }
                Wanted::Constraint {
                    structure,
                    values,
                    base,
                    secure,
                    order,
                    ..
                } => {
                    let kernel =
                        constraints::ConstraintKernel::new(address, values, base, secure, order);
                    pack.constraints.insert(structure, kernel);
                }
            }
        }
        Ok(pack)
    }

    /// The pack in `pack_dir` for the CPU, and with it the pack for
    /// `device` that is beside it: [`CPU`], which is [`KernelPack::open`],
    /// or [`DEVICE`], whose pack is in [`DEVICE_DIRECTORY`] inside
    /// `pack_dir`. A card is named with its number where it is not the
    /// machine's first, as [`device_of`] reads it.
    pub fn open_on(pack_dir: &Path, build_dir: &Path, device: &str) -> Result<Self, String> {
        let (kind, number) = device_of(device)?;
        let mut pack = Self::open(pack_dir, build_dir)?;
        if kind != CPU {
            pack.attach_device(&pack_dir.join(card::DIRECTORY), number)?;
        }
        Ok(pack)
    }

    /// The pack in `pack_dir` for the CPU, and with it the pack of the
    /// device the environment names, if it names one: [`DEVICE_VARIABLE`],
    /// and [`DEVICE_PACK_VARIABLE`] for a device's pack that is somewhere
    /// else than beside the CPU's.
    pub fn open_for_environment(pack_dir: &Path, build_dir: &Path) -> Result<Self, String> {
        let named = |variable: &str| match std::env::var(variable) {
            Ok(value) if !value.trim().is_empty() => Some(value),
            _ => None,
        };
        let device = named(DEVICE_VARIABLE).unwrap_or_else(|| CPU.into());
        let (kind, number) =
            device_of(&device).map_err(|why| format!("{DEVICE_VARIABLE}: {why}"))?;
        match named(DEVICE_PACK_VARIABLE) {
            // The pack there is held to being this prover's device's when
            // it is attached, which is the one device a name can be for
            // beyond the CPU.
            Some(elsewhere) if kind != CPU => {
                let mut pack = Self::open(pack_dir, build_dir)?;
                pack.attach_device(Path::new(&elsewhere), number)
                    .map_err(|why| format!("{DEVICE_PACK_VARIABLE}: {why}"))?;
                Ok(pack)
            }
            _ => Self::open_on(pack_dir, build_dir, &device)
                .map_err(|why| format!("{DEVICE_VARIABLE}: {why}")),
        }
    }

    /// Adds the kernels of the device's pack in `device_dir` to this pack,
    /// and opens the device of this `number`: 0 is a machine's first card,
    /// and a Mac's one GPU. From then on what the device's pack has a
    /// kernel for is done on the device, at the sizes it has them for.
    ///
    /// Refused: a pack that is not for a device this prover has; one
    /// compiled for a newer card than the one it is opened on, or written
    /// by another tinygrad than this pack was; a file of images that is not
    /// the one the manifest hashed; a kernel this prover does not know, or
    /// one whose arguments or launch are not what its operation takes. A
    /// second device's pack is refused too, and so are a number the machine
    /// has no card for and a second card for a process that has one open.
    pub fn attach_device(&mut self, device_dir: &Path, number: usize) -> Result<(), String> {
        if let Some((device, ..)) = &self.device {
            return Err(format!("the pack has kernels for {device} already"));
        }
        let Read {
            manifest, source, ..
        } = Read::of(device_dir, true)?;
        let manifest = &manifest;
        if manifest.device != card::NAME || manifest.language != card::LANGUAGE {
            return Err(format!(
                "the kernels in {} are {} for the device {}; the device this prover has beyond \
                 the CPU is {}, whose kernels are {}",
                device_dir.display(),
                manifest.language,
                manifest.device,
                card::NAME,
                card::LANGUAGE
            ));
        }
        if manifest.tinygrad != self.tinygrad {
            return Err(format!(
                "the kernels in {} were written by tinygrad {}, and the CPU's by {}: write both \
                 again",
                device_dir.display(),
                manifest.tinygrad,
                self.tinygrad
            ));
        }
        let arch = card::Arch::of(
            manifest.arch.as_deref(),
            manifest.language_version.as_deref(),
            device_dir,
        )?;
        let wanted = wanted_of(&manifest.kernels)?;
        let card = card::device_on(number)?;
        card.loads(&arch, device_dir)?;
        let images = Arc::new(source);
        for (what, record) in wanted {
            let name = &record.function;
            let (Some(global), Some(local), Some(image)) =
                (record.global, record.local, record.image)
            else {
                return Err(format!(
                    "{name} does not say how it is launched or where its image is"
                ));
            };
            // Before the loader looks at the record: what it would say of a
            // kernel's image is not what is wrong with a sum.
            if matches!(
                what,
                Wanted::InnerProduct(_) | Wanted::SumRows(..) | Wanted::PrefixSum(..)
            ) {
                return Err(format!(
                    "{name} is a sum the CPU's kernels make, which this prover has no \
                     device's kernel for"
                ));
            }
            let sizes = record.arguments.iter().map(|argument| argument.size);
            let kernel = card::Kernel::new(name, &images, image, global, local, sizes.collect())?;
            match what {
                Wanted::Compress(log_rows, order) => {
                    self.device_compress
                        .insert(log_rows, blake2s::CardCompress { kernel, order });
                }
                Wanted::CompressPairs(log_rows, order) => {
                    self.device_pairs
                        .insert(log_rows, blake2s::CardPairs { kernel, order });
                }
                Wanted::Lift(log_rows, log_ratio, width) => {
                    self.device_lifts
                        .insert((log_rows, log_ratio, width), kernel);
                }
                Wanted::Weights(log_rows, order) => {
                    self.device_weights
                        .insert(log_rows, secure::Ordered::on_card(kernel, order));
                }
                Wanted::Parts(log_rows) => {
                    self.device_parts.insert(log_rows, kernel);
                }
                Wanted::Neighbour(log_rows, step) => {
                    self.device_neighbours.insert((log_rows, step), kernel);
                }
                Wanted::Pick(order) => {
                    self.device_pick = Some(secure::Ordered::on_card(kernel, order));
                }
                Wanted::Layer(direction, log_size, layer) => {
                    self.device_layers
                        .insert((direction, log_size, layer), kernel);
                }
                Wanted::Scale(log_size) => {
                    self.device_scales.insert(log_size, kernel);
                }
                Wanted::Fold(kind, log_rows, order) => {
                    self.folds
                        .insert((kind, log_rows), secure::Ordered::on_card(kernel, order));
                }
                Wanted::Numerators(log_rows, columns, order) => {
                    self.numerators
                        .insert((log_rows, columns), secure::Ordered::on_card(kernel, order));
                }
                Wanted::Quotient(log_rows, order) => {
                    self.quotients
                        .insert(log_rows, secure::Ordered::on_card(kernel, order));
                }
                Wanted::Fractions(log_rows, entries, order) => {
                    self.fractions
                        .insert((log_rows, entries), secure::Ordered::on_card(kernel, order));
                }
                Wanted::Constraint {
                    structure,
                    log_rows,
                    values,
                    base,
                    secure,
                    order,
                } => {
                    let kernel = constraints::ConstraintKernel::on_card(
                        kernel, log_rows, values, base, secure, order,
                    );
                    self.device_constraints.insert(structure, kernel);
                }
                Wanted::InnerProduct(_) | Wanted::SumRows(..) | Wanted::PrefixSum(..) => {
                    unreachable!("a sum was refused before its kernel was made")
                }
            }
        }
        self.device = Some((
            manifest.device.clone(),
            card.name().to_owned(),
            card.number(),
        ));
        Ok(())
    }

    /// The device whose pack this one has beside the CPU's, by its name, if
    /// it has one.
    pub fn device(&self) -> Option<&str> {
        self.device.as_ref().map(|(device, ..)| device.as_str())
    }

    /// What that device is, as its driver names it.
    pub fn device_name(&self) -> Option<&str> {
        self.device.as_ref().map(|(_, name, _)| name.as_str())
    }

    /// Which of the machine's devices of that name it is: 0 is the first
    /// card, and `CUDA:1` is number 1.
    pub fn device_number(&self) -> Option<usize> {
        self.device.as_ref().map(|&(_, _, number)| number)
    }

    /// How much this pack's kernels for a device have done: rows, each
    /// counted as the driver that did them counts its own.
    pub fn device_work(&self) -> u64 {
        self.device_work.load(Ordering::Relaxed)
    }

    /// How many kernels this process has launched on the device, and how
    /// many bytes it has sent to the device and fetched from it. Nothing
    /// before a device's pack was attached.
    pub fn device_traffic(&self) -> (u64, u64, u64) {
        match (&self.device, card::device()) {
            (Some(_), Ok(card)) => card.counts(),
            _ => (0, 0, 0),
        }
    }

    /// The bytes this process has sent to the device and fetched from it,
    /// by what for: a name, and the two counts. Their sums are the second
    /// and third of [`KernelPack::device_traffic`]. Nothing before a
    /// device's pack was attached.
    pub fn device_traffic_by_purpose(&self) -> Vec<(&'static str, u64, u64)> {
        match &self.device {
            Some(_) => traffic::by_purpose(),
            None => Vec::new(),
        }
    }

    /// How long this process has spent in copies to the device, and in
    /// copies from it, in seconds. A copy from the device waits for the
    /// kernels launched before it, so their running is in the second.
    pub fn device_seconds(&self) -> (f64, f64) {
        match (&self.device, card::device()) {
            (Some(_), Ok(card)) => card.seconds(),
            _ => (0.0, 0.0),
        }
    }

    /// What the device's columns are taking of its memory, and what has
    /// been done with them: nothing, for a pack with no device.
    pub fn device_columns(&self) -> Option<DeviceColumns> {
        self.device.as_ref()?;
        resident::columns().ok()
    }

    /// Changes how many bytes of the device's memory its columns may take,
    /// and moves out those that are over it. The device is the process's:
    /// so is this, for every pack that has it.
    pub fn set_device_memory(&self, bytes: usize) -> Result<(), String> {
        if self.device.is_none() {
            return Err("the pack has no device whose memory to give out".into());
        }
        resident::set_budget(bytes)
    }

    /// How many tables this pack has had a device evaluate the constraints
    /// of, from columns where they are, and how many it has had a device
    /// make the lookup columns of.
    pub fn device_tables(&self) -> (u64, u64) {
        let [constraints, lookups] = &self.device_tables;
        (
            constraints.load(Ordering::Relaxed),
            lookups.load(Ordering::Relaxed),
        )
    }

    /// How many bytes of hashes this pack has fetched from the device once
    /// they were made there, and the seconds the copies took: a tree's
    /// hashes are kept on the host.
    pub fn device_hashes_fetched(&self) -> (u64, f64) {
        let [bytes, nanoseconds] = &self.hashes_fetched;
        (
            bytes.load(Ordering::Relaxed),
            nanoseconds.load(Ordering::Relaxed) as f64 * 1e-9,
        )
    }

    /// What a driver ends with: `work` counted if a device did it, and
    /// whatever went wrong on the device while it was done. A driver's
    /// threads launch kernels and cannot say that one failed; the device
    /// keeps the failure, and here it is the driver's.
    fn device_done(&self, on_device: bool, work: usize) -> Result<(), String> {
        if !on_device {
            return Ok(());
        }
        self.device_work.fetch_add(work as u64, Ordering::Relaxed);
        card::device()?.failure()
    }

    /// The tinygrad version that wrote the pack, as its manifest says.
    pub fn tinygrad(&self) -> &str {
        &self.tinygrad
    }

    /// The hash of the pack's source, in hexadecimal.
    pub fn source_hash(&self) -> &str {
        &self.source_hash
    }
}
