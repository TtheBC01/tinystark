//! The GPU of an Apple-silicon Mac, for the kernels tinygrad wrote for
//! Metal.
//!
//! This is the whole of what the prover needs of the GPU, and it is what
//! `cuda.rs` is of a card: open the device, load a kernel's image, hold
//! memory, copy to it and from it, and launch. The names are the same, and
//! `kernels.rs` builds one of the two: this one on macOS.
//!
//! Metal is an Objective-C framework. It is opened through the system's
//! loader, with the Objective-C runtime and the library that makes the data
//! a kernel is loaded from, and what is called of them is declared here by
//! hand: a crate for it would be a new dependency. A call to an object is a
//! call to the runtime's `objc_msgSend` with the object, the name of what is
//! asked of it, and the arguments; the type it is called with is written out
//! at each call, from Metal's headers. The prover needs no compiler: a pack
//! holds each kernel as the library that macOS's compiler made of what
//! tinygrad wrote.
//!
//! **What is different from a card.**
//!
//! - **The GPU's memory is the host's.** A buffer's bytes are at an address
//!   this process reads and writes. So a copy to the GPU or from it is the
//!   host's own, and it must wait for the kernels that read or write that
//!   buffer, which a card's driver does by itself. The buffers that kernels
//!   launched and not yet waited for have touched are kept in a list, and a
//!   copy to or from any other buffer does not wait.
//! - **Kernels are launched many to a command buffer.** A launch is put in
//!   the buffer that is open, and the buffer is handed to the GPU when it
//!   has enough, when something waits, and when the thread gives the GPU
//!   up. What is in a buffer runs in the order it was put there, and the
//!   buffers in the order they were handed over.
//! - **Asking for more memory than there is does not fail**: the system
//!   swaps. The most the columns may take is the list's budget
//!   (`resident.rs`), which is an eighth of what Metal recommends for a
//!   process where nothing else is said, and what this loader holds in all
//!   is kept under that recommendation.
//! - **Objects are counted by hand.** What Metal makes with `new` is this
//!   code's to release. What it hands back otherwise is released when the
//!   thread's pool is emptied, which is when the thread gives the GPU up,
//!   and is kept past that only if it is retained here.
//!
//! - **The host's memory can be the GPU's.** Memory of the host's that is
//!   whole pages, at a page, is lent: Metal makes a buffer that is that
//!   memory, and a kernel reads it where it lies, with nothing copied
//!   ([`Session::lend`], `docs/METAL_ONE_MEMORY.md`). A lent buffer is read
//!   by kernels and never written, it takes none of the GPU's memory, and it
//!   is given back, after the kernels that read it have run, before the
//!   host writes or frees what it lent.
//! - **And what a kernel makes can be written there.** Memory of the host's
//!   is lent to be written too ([`Session::lend_to_write`]): the kernels
//!   that make a result write it where the host will read it, and nothing is
//!   fetched. The buffer keeps what owns the memory, and frees it after
//!   itself if it is given back unread. Once the result is made the buffer
//!   is sealed ([`Session::seal`]), and is from then on as any lent buffer:
//!   read, never written.
//!
//! **Nothing here knows what a column is**, as in `cuda.rs`: the columns
//! that stay on the GPU are `resident.rs`'s.
//!
//! **A kernel's image is code**, as a C pack's source is: loading it runs it
//! on the GPU with the prover's rights there.

use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::loader::Library;
use super::pages;
use super::resident;
use super::traffic::{self, For};

/// What tinygrad calls the device this loader is for, which is what a pack's
/// manifest and [`super::DEVICE_VARIABLE`] name it by.
pub(super) const NAME: &str = super::METAL;
/// The directory of this device's pack, beside the CPU's.
pub(super) const DIRECTORY: &str = "metal";
/// What this device's kernels are in a pack, as its manifest says it: Metal
/// libraries, which begin with these four letters.
pub(super) const LANGUAGE: &str = "MTLB";
/// Whether memory of the host's is lent to this device: its memory is the
/// host's.
pub(super) const LENDS: bool = true;
/// Whether a machine may have several of this device, each named by its
/// number: an Apple-silicon Mac has one GPU, which takes no number but 0.
pub(super) const NUMBERED: bool = false;
/// The file of a pack that holds them, one after another, as Python writes
/// it: the manifest names it too.
pub(super) const IMAGE_FILE: &str = "kernels.mtlb";

/// Whether `words` values of the host's memory are enough to be lent: what
/// the host's allocator gives a mapping of its own (`pages.rs`).
pub(super) const fn lends(words: usize) -> bool {
    4 * words >= pages::LARGE_BYTES
}

/// The system's libraries this loader calls, where the system's loader
/// finds them.
const OBJC: &str = "/usr/lib/libobjc.A.dylib";
const SYSTEM: &str = "/usr/lib/libSystem.B.dylib";
const FOUNDATION: &str = "/System/Library/Frameworks/Foundation.framework/Foundation";
/// Metal gives no default device to a process that has not loaded this.
const GRAPHICS: &str = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics";
const METAL: &str = "/System/Library/Frameworks/Metal.framework/Metal";

/// The most memory that buffers no launch is using may hold: a launch's
/// buffers are kept for the next launch of the same sizes, and freed when
/// they are more than this.
const SPARE_BYTES: usize = 1 << 30;
/// The most launches put in one command buffer before it is handed to the
/// GPU: the system stops a buffer that holds the GPU too long.
const LAUNCHES_A_BUFFER: usize = 64;
/// The most command buffers handed over and not yet looked at for an error.
const BUFFERS_UNSEEN: usize = 64;
/// The most buffers Metal binds to a kernel's function.
const MOST_BUFFERS: usize = 31;
/// The most threads in a group that any GPU allows: a pipeline says its own
/// limit when a kernel is loaded.
const MOST_THREADS: u64 = 1024;
/// The part of what Metal recommends a process use that the columns may
/// take where [`resident::DEVICE_MEMORY_VARIABLE`] does not say: one in
/// this many. Measured, on one Mac of 24 GB and one model: with a quarter
/// and more the machine ran short of memory and a proof took half as long
/// again; with half it swapped.
const COLUMNS_SHARE: usize = 8;
/// Memory that the host and the GPU both see: `MTLResourceStorageModeShared`.
const SHARED: usize = 0;

/// What owns memory of the host's that a buffer is: kept with the buffer
/// that was lent it to write, and dropped once that buffer is given back.
/// The loader knows nothing of it but that.
pub(super) type Home = Box<dyn Any + Send + Sync>;

/// An Objective-C object, and the name of something asked of one.
type Id = *mut c_void;
type Sel = *const c_void;

/// Three sizes, as Metal takes a grid's: `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Size {
    width: usize,
    height: usize,
    depth: usize,
}

/// The system's version: `NSOperatingSystemVersion`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Version {
    major: isize,
    minor: isize,
    patch: isize,
}

#[cfg(test)]
thread_local! {
    /// For a test: the bytes of columns above which the GPU says it has no
    /// memory to give this thread.
    pub(super) static FULL_AT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// For a test: the most bytes this loader holds, for this thread, in
    /// place of what Metal recommends.
    static LIMIT_AT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// For a test: the most threads of a group that a kernel loaded by this
    /// thread starts together, in place of what its pipeline says.
    static THREADS_AT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// For a test: whether Metal is taken to have made no buffer of the
    /// memory this thread lends it.
    pub(super) static LENT_NONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// How many sessions this thread holds: one or none.
    static HOLDING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether this thread holds the GPU: it cannot take it again, and what
/// must take it to be given back is not dropped by it.
fn held_here() -> bool {
    HOLDING.get() > 0
}

/// The names of what is asked of Metal's objects, each registered with the
/// runtime once.
macro_rules! selectors {
    ($($field:ident: $name:literal;)*) => {
        struct Selectors {
            $($field: Sel,)*
        }

        impl Selectors {
            /// # Safety
            ///
            /// `register` is the runtime's `sel_registerName`.
            unsafe fn register(register: unsafe extern "C" fn(*const c_char) -> Sel) -> Self {
                Self {
                    // SAFETY, for each: the name is a C string of the
                    // program's own.
                    $($field: unsafe { register(concat!($name, "\0").as_ptr().cast()) },)*
                }
            }
        }
    };
}

selectors! {
    name: "name";
    utf8: "UTF8String";
    string_with_utf8: "stringWithUTF8String:";
    process_info: "processInfo";
    system_version: "operatingSystemVersion";
    localized_description: "localizedDescription";
    supports_family: "supportsFamily:";
    recommended_working_set: "recommendedMaxWorkingSetSize";
    new_command_queue: "newCommandQueue";
    new_buffer: "newBufferWithLength:options:";
    new_buffer_no_copy: "newBufferWithBytesNoCopy:length:options:deallocator:";
    contents: "contents";
    new_library: "newLibraryWithData:error:";
    new_function: "newFunctionWithName:";
    new_pipeline: "newComputePipelineStateWithFunction:error:";
    most_threads: "maxTotalThreadsPerThreadgroup";
    command_buffer: "commandBuffer";
    compute_encoder: "computeCommandEncoder";
    blit_encoder: "blitCommandEncoder";
    set_pipeline: "setComputePipelineState:";
    set_buffer: "setBuffer:offset:atIndex:";
    dispatch: "dispatchThreadgroups:threadsPerThreadgroup:";
    copy: "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:";
    end_encoding: "endEncoding";
    commit: "commit";
    wait: "waitUntilCompleted";
    error: "error";
}

/// Asks `object` for `selector`, with the arguments and the result of the
/// types given, which are the ones Metal's headers declare.
///
/// Used inside `unsafe`: the object must be one that answers the selector,
/// and the types must be the method's.
macro_rules! send {
    ($runtime:expr, $result:ty, $object:expr, $selector:ident $(, $argument:expr => $type:ty)*) => {{
        let function = std::mem::transmute::<
            *mut c_void,
            unsafe extern "C" fn(Id, Sel $(, $type)*) -> $result,
        >($runtime.message);
        function($object, $runtime.selectors.$selector $(, $argument)*)
    }};
}

/// The functions of the system's libraries that this loader calls.
struct Runtime {
    /// `objc_msgSend`, which is called as a function of whatever type the
    /// method asked for has.
    message: *mut c_void,
    retain: unsafe extern "C" fn(Id) -> Id,
    release: unsafe extern "C" fn(Id),
    pool_push: unsafe extern "C" fn() -> *mut c_void,
    pool_pop: unsafe extern "C" fn(*mut c_void),
    /// `dispatch_data_create`: bytes, how many, a queue and what frees
    /// them. With neither of the last two the bytes are copied.
    data_create: unsafe extern "C" fn(*const c_void, usize, Id, Id) -> Id,
    data_release: unsafe extern "C" fn(Id),
    create_device: unsafe extern "C" fn() -> Id,
    selectors: Selectors,
    string: Id,
    process: Id,
    // Dropped last: the functions above are the libraries'.
    _libraries: [Library; 5],
}

impl Runtime {
    fn open() -> Result<Self, String> {
        let open = |path: &str| {
            Library::open(Path::new(path)).map_err(|why| {
                format!("{why}. The kernels for Metal need macOS's Metal, which has that library")
            })
        };
        let (objc, system) = (open(OBJC)?, open(SYSTEM)?);
        let (foundation, graphics, metal) = (open(FOUNDATION)?, open(GRAPHICS)?, open(METAL)?);
        // SAFETY, for each: the address is of the library's function of
        // this name, whose type is the one its header declares.
        unsafe {
            let get_class = std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*const c_char) -> Id,
            >(objc.function("objc_getClass")?);
            let register = std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*const c_char) -> Sel,
            >(objc.function("sel_registerName")?);
            let class = |name: &CStr| {
                let class = get_class(name.as_ptr());
                if class.is_null() {
                    Err(format!("Metal: the system has no class {name:?}"))
                } else {
                    Ok(class)
                }
            };
            Ok(Self {
                message: objc.function("objc_msgSend")?,
                retain: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Id) -> Id>(
                    objc.function("objc_retain")?,
                ),
                release: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Id)>(
                    objc.function("objc_release")?,
                ),
                pool_push: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> *mut c_void>(
                    objc.function("objc_autoreleasePoolPush")?,
                ),
                pool_pop: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(
                    objc.function("objc_autoreleasePoolPop")?,
                ),
                data_create: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*const c_void, usize, Id, Id) -> Id,
                >(system.function("dispatch_data_create")?),
                data_release: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Id)>(
                    system.function("dispatch_release")?,
                ),
                create_device: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> Id>(
                    metal.function("MTLCreateSystemDefaultDevice")?,
                ),
                selectors: Selectors::register(register),
                string: class(c"NSString")?,
                process: class(c"NSProcessInfo")?,
                _libraries: [objc, system, foundation, graphics, metal],
            })
        }
    }

    /// The text of one of the system's strings, or nothing for none.
    ///
    /// # Safety
    ///
    /// `string` is an `NSString` or null.
    unsafe fn text(&self, string: Id) -> Option<String> {
        if string.is_null() {
            return None;
        }
        // SAFETY: the caller's; the characters are good until the thread's
        // pool is emptied, and are copied at once.
        unsafe {
            let characters = send!(self, *const c_char, string, utf8);
            (!characters.is_null())
                .then(|| CStr::from_ptr(characters).to_string_lossy().into_owned())
        }
    }

    /// What one of the system's errors says, for the words of a refusal.
    ///
    /// # Safety
    ///
    /// `error` is an `NSError` or null.
    unsafe fn said(&self, error: Id) -> String {
        if error.is_null() {
            return "no reason was given".into();
        }
        // SAFETY: the caller's.
        unsafe {
            let description = send!(self, Id, error, localized_description);
            self.text(description)
                .unwrap_or_else(|| "an error it has no words for".into())
        }
    }
}

/// What a pack's kernels were compiled for, as its manifest says it: the
/// family of the GPU, as `Apple9`, and the version of Metal's shading
/// language, as `metal4.0`.
pub(super) struct Arch {
    family: String,
    /// Metal's own number for the family.
    family_number: isize,
    language: String,
    /// The first macOS that loads a library of that version.
    macos: isize,
}

/// Metal's number for a family of GPUs by tinygrad's name for it, which is
/// Metal's own less `MTLGPUFamily`: `Apple9` is 1009 and `Mac2` 2002.
fn family_number(family: &str) -> Option<isize> {
    let (base, number) = match family.strip_prefix("Apple") {
        Some(number) => (1000, number),
        None => (2000, family.strip_prefix("Mac")?),
    };
    let plain =
        !number.is_empty() && number.len() <= 3 && number.bytes().all(|b| b.is_ascii_digit());
    let number = plain.then(|| number.parse::<isize>().ok()).flatten()?;
    (number >= 1).then_some(base + number)
}

/// The first macOS that loads a library compiled as `version` of Metal's
/// language, where `version` is what tinygrad asks the compiler for, by
/// tinygrad's own rule at the version this prover pins.
fn first_macos(version: &str) -> Option<isize> {
    match version {
        "metal4.0" => Some(26),
        "metal3.1" => Some(14),
        "metal3.0" => Some(13),
        "macos-metal2.0" => Some(0),
        _ => None,
    }
}

impl Arch {
    /// What `arch` and `language_version` name. `pack` is where the pack
    /// is, for the words of a refusal.
    pub(super) fn of(
        arch: Option<&str>,
        language_version: Option<&str>,
        pack: &Path,
    ) -> Result<Self, String> {
        let family = arch.and_then(|arch| Some((arch, family_number(arch)?)));
        let Some((family, family_number)) = family else {
            return Err(format!(
                "{} does not say what GPU its kernels were compiled for",
                pack.display()
            ));
        };
        let language = language_version.and_then(|version| Some((version, first_macos(version)?)));
        let Some((language, macos)) = language else {
            return Err(format!(
                "{} does not say what version of Metal's language its kernels are, or says one \
                 this prover does not know",
                pack.display()
            ));
        };
        Ok(Self {
            family: family.to_owned(),
            family_number,
            language: language.to_owned(),
            macos,
        })
    }

    /// Whether a Mac whose system is of the major version `system`, and
    /// whose GPU is or is not of this family, loads the kernels: the
    /// refusal's words where it does not. `pack` and `gpu` are for them.
    fn loaded_by(
        &self,
        system: isize,
        of_family: bool,
        gpu: &str,
        pack: &Path,
    ) -> Result<(), String> {
        if !of_family {
            return Err(format!(
                "the kernels in {} were compiled for a GPU of the family {}, and this machine's \
                 {gpu} is not of it: write the kernels again on this machine",
                pack.display(),
                self.family
            ));
        }
        if system < self.macos {
            return Err(format!(
                "the kernels in {} are {} of Metal's language, which macOS {} and later load, \
                 and this machine's is macOS {system}: write the kernels again on this machine",
                pack.display(),
                self.language,
                self.macos
            ));
        }
        Ok(())
    }
}

/// A place in the device's memory: a word of a [`Buffer`], or of a column
/// that stays there. What it is made of is the loader's own: here it is one
/// of Metal's buffers and how many bytes into it. Nothing outside the
/// loader does arithmetic on one but through [`Address::further`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Address {
    buffer: Id,
    offset: usize,
}

// SAFETY: an address is a name for memory and is not that memory: it is
// used only by a thread that holds the device's session.
unsafe impl Send for Address {}
// SAFETY: as above.
unsafe impl Sync for Address {}

impl Address {
    /// No place: what stands where an address is written before it is used.
    pub(super) const NONE: Self = Self {
        buffer: std::ptr::null_mut(),
        offset: 0,
    };

    /// The place `words` words further on, which must be within the memory
    /// this one is in, or at its end.
    pub(super) const fn further(self, words: usize) -> Self {
        Self {
            buffer: self.buffer,
            offset: self.offset + 4 * words,
        }
    }

    /// Whether `words` words from here and as many from `other` have a word
    /// in common.
    fn overlaps(self, other: Self, words: usize) -> bool {
        let bytes = 4 * words;
        self.buffer == other.buffer
            && !(self.offset + bytes <= other.offset || other.offset + bytes <= self.offset)
    }
}

/// The command buffer that launches are being put in, not yet handed to the
/// GPU, with what is writing to it. Both are retained.
struct Open {
    buffer: Id,
    encoder: Id,
    /// Whether the encoder takes launches: the other kind takes copies.
    compute: bool,
    launches: usize,
}

/// What has been asked of the GPU and not yet waited for.
#[derive(Default)]
struct Commands {
    open: Option<Open>,
    /// Command buffers handed over and not yet looked at for an error, in
    /// the order they were handed over: retained.
    committed: Vec<Id>,
    /// The buffers that what is above reads or writes: the host does not
    /// touch one of these before waiting.
    busy: BTreeSet<usize>,
}

/// What is kept of the GPU between launches.
struct State {
    /// Buffers no launch is using, by their size in bytes.
    spare: BTreeMap<usize, Vec<Id>>,
    spare_bytes: usize,
    /// The bytes of every buffer this loader holds.
    allocated: usize,
    /// Values that are the same for every launch, sent once and kept for as
    /// long as the process runs: by what they are and how many words.
    constants: BTreeMap<(&'static str, usize), Address>,
    /// The columns that stay on the GPU: `resident.rs`'s.
    columns: resident::Registry,
    /// The buffers that are memory of the host's, lent to be read: no
    /// kernel writes one, and none is kept for another launch. One lent to
    /// be written is here from when it is sealed.
    lent: BTreeSet<usize>,
    commands: RefCell<Commands>,
}

// SAFETY: the objects named here are used only by the thread that holds the
// lock the state is behind.
unsafe impl Send for State {}

/// The GPU, with the queue this process hands it work through.
pub(super) struct Device {
    runtime: Runtime,
    gpu: Id,
    queue: Id,
    name: String,
    /// The major version of the system.
    system: isize,
    /// The most memory this loader holds: what Metal recommends a process
    /// use of the GPU's.
    limit: usize,
    state: Mutex<State>,
    /// What went wrong in a launch whose caller could not be told.
    failure: Mutex<Option<String>>,
    /// Buffers whose owners were dropped, with the column each was, if it
    /// was one: given back by the next thread to take the GPU. An owner may
    /// be dropped by a thread that holds the GPU, and so cannot take it to
    /// give its buffer back.
    dropped: Mutex<Vec<(Buffer, Option<u64>)>>,
    launches: AtomicU64,
    sent: AtomicU64,
    fetched: AtomicU64,
    /// How many times memory of the host's was lent, and its bytes; and
    /// how many of those buffers have not been given back.
    lent: AtomicU64,
    lent_bytes: AtomicU64,
    lent_now: AtomicU64,
    /// How many times memory of the host's was lent to be written, and its
    /// bytes: those buffers are among the ones not given back, too.
    written: AtomicU64,
    written_bytes: AtomicU64,
    /// Nanoseconds in copies to the GPU's memory, and in copies from it.
    /// Either waits for the kernels that touch the buffer it copies, so
    /// their running is in both, and mostly in the second.
    sending: AtomicU64,
    fetching: AtomicU64,
}

// SAFETY: Metal's device and its queue may be used from any thread, and so
// may the runtime's functions. What is not theirs is behind mutexes, and a
// command buffer and what writes to it are used only by the thread that
// holds the state's.
unsafe impl Send for Device {}
// SAFETY: as above.
unsafe impl Sync for Device {}

static DEVICE: OnceLock<Result<Device, String>> = OnceLock::new();

/// The machine's GPU, with the queue this process uses it through, made the
/// first time it is asked for and kept until the process ends.
pub(super) fn device() -> Result<&'static Device, String> {
    DEVICE
        .get_or_init(Device::open)
        .as_ref()
        .map_err(|why| why.clone())
}

/// What a process's columns may take of the memory Metal recommends a
/// process use, where `sharers` processes share the GPU, this one among
/// them: its part of the share that columns have.
fn room(recommended: usize, sharers: usize) -> usize {
    recommended / COLUMNS_SHARE / sharers.max(1)
}

/// The same, asked for by a number, as a card is: the Mac's one GPU is
/// number 0, and any other is refused.
pub(super) fn device_on(number: usize) -> Result<&'static Device, String> {
    if number != 0 {
        return Err(format!(
            "{NAME}:{number}: a Mac has one GPU, which takes no number but 0"
        ));
    }
    device()
}

impl Device {
    fn open() -> Result<Self, String> {
        let runtime = Runtime::open()?;
        // SAFETY: each object is asked for what its class answers, with the
        // types Metal's and Foundation's headers give, inside a pool that
        // is emptied when what it holds has been copied or retained.
        let (gpu, queue, name, system, recommended) = unsafe {
            let pool = (runtime.pool_push)();
            let made = (|| {
                let gpu = (runtime.create_device)();
                if gpu.is_null() {
                    return Err("Metal: the system gave no GPU".to_owned());
                }
                let queue = send!(runtime, Id, gpu, new_command_queue);
                if queue.is_null() {
                    (runtime.release)(gpu);
                    return Err("Metal: the GPU gave no queue to hand it work through".to_owned());
                }
                let name = runtime
                    .text(send!(runtime, Id, gpu, name))
                    .unwrap_or_else(|| "a GPU with no name".into());
                let process = send!(runtime, Id, runtime.process, process_info);
                let version = send!(runtime, Version, process, system_version);
                let recommended = send!(runtime, u64, gpu, recommended_working_set);
                Ok((gpu, queue, name, version.major, recommended as usize))
            })();
            (runtime.pool_pop)(pool);
            made?
        };
        Ok(Self {
            runtime,
            gpu,
            queue,
            name,
            system,
            limit: recommended,
            state: Mutex::new(State {
                spare: BTreeMap::new(),
                spare_bytes: 0,
                allocated: 0,
                constants: BTreeMap::new(),
                // The host's part of a proof comes out of the same memory,
                // and a column kept here is held twice while the host has
                // its copy: the columns may take a part of what Metal
                // recommends that left a proof of 14 GB room on a Mac of 24.
                columns: resident::Registry::new(room(recommended, crate::handout::sharers()?))?,
                lent: BTreeSet::new(),
                commands: RefCell::new(Commands::default()),
            }),
            failure: Mutex::new(None),
            dropped: Mutex::new(Vec::new()),
            launches: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            fetched: AtomicU64::new(0),
            lent: AtomicU64::new(0),
            lent_bytes: AtomicU64::new(0),
            lent_now: AtomicU64::new(0),
            written: AtomicU64::new(0),
            written_bytes: AtomicU64::new(0),
            sending: AtomicU64::new(0),
            fetching: AtomicU64::new(0),
        })
    }

    /// The GPU's name, as Metal gives it.
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// Which of the machine's GPUs it is: the one, 0.
    pub(super) fn number(&self) -> usize {
        0
    }

    /// Whether this Mac loads kernels compiled for `arch`: its GPU must be
    /// of the family they were compiled for, and its system must load the
    /// version of Metal's language they are. `pack` is where the pack is,
    /// for the words of a refusal.
    pub(super) fn loads(&self, arch: &Arch, pack: &Path) -> Result<(), String> {
        // SAFETY: a device answers whether it is of a family, by Metal's
        // number for the family, with one byte.
        let of_family = unsafe {
            send!(self.runtime, u8, self.gpu, supports_family, arch.family_number => isize) != 0
        };
        arch.loaded_by(self.system, of_family, &self.name, pack)
    }

    /// How many kernels have been launched on the GPU by this process, and
    /// how many bytes it has sent to the GPU's memory and fetched from it.
    pub(super) fn counts(&self) -> (u64, u64, u64) {
        (
            self.launches.load(Ordering::Relaxed),
            self.sent.load(Ordering::Relaxed),
            self.fetched.load(Ordering::Relaxed),
        )
    }

    /// How many times this process has lent the GPU memory of the host's,
    /// and how many bytes that was: a kernel read them where they lay. And
    /// how many of those the GPU has still.
    pub(super) fn lent(&self) -> (u64, u64, u64) {
        (
            self.lent.load(Ordering::Relaxed),
            self.lent_bytes.load(Ordering::Relaxed),
            self.lent_now.load(Ordering::Relaxed),
        )
    }

    /// How many times this process has lent the GPU memory of the host's
    /// to be written, and how many bytes that was: what kernels made was
    /// written where the host reads it.
    pub(super) fn written(&self) -> (u64, u64) {
        (
            self.written.load(Ordering::Relaxed),
            self.written_bytes.load(Ordering::Relaxed),
        )
    }

    /// How long this process has spent in copies to the GPU's memory, and
    /// in copies from it, in seconds. A copy waits for the kernels that
    /// touch what it copies: their running is in these, and mostly in the
    /// second.
    pub(super) fn seconds(&self) -> (f64, f64) {
        let of = |nanoseconds: &AtomicU64| nanoseconds.load(Ordering::Relaxed) as f64 * 1e-9;
        (of(&self.sending), of(&self.fetching))
    }

    /// The GPU to this thread alone, until what is returned is dropped.
    pub(super) fn session(&self) -> Result<Session<'_>, String> {
        self.session_for(For::Other)
    }

    /// The same, for a purpose: what the session copies to the device and
    /// from it is counted for it (`traffic.rs`).
    pub(super) fn session_for(&self, purpose: For) -> Result<Session<'_>, String> {
        // A thread that took the GPU again would wait for itself.
        assert!(!held_here(), "the GPU is taken by a thread that holds it");
        let state = self.state.lock().unwrap_or_else(|held| held.into_inner());
        HOLDING.set(HOLDING.get() + 1);
        // SAFETY: a pool of this thread's, emptied when the session is
        // dropped, on this thread: a session is not sent to another.
        let pool = unsafe { (self.runtime.pool_push)() };
        let mut session = Session {
            device: self,
            state,
            pool,
            purpose: std::cell::Cell::new(purpose),
        };
        let dropped =
            std::mem::take(&mut *self.dropped.lock().unwrap_or_else(|held| held.into_inner()));
        for (buffer, column) in dropped {
            if let Some(column) = column {
                session
                    .state
                    .columns
                    .forget(column, 4 * buffer.words.max(1));
            }
            session.release(buffer);
        }
        Ok(session)
    }

    /// Takes a buffer whose owner is being dropped, to be given back by the
    /// next thread to take the GPU. `column` is the column of
    /// `resident.rs`'s list that it was, if it was one.
    pub(super) fn drop_later(&self, buffer: Buffer, column: Option<u64>) {
        self.dropped
            .lock()
            .unwrap_or_else(|held| held.into_inner())
            .push((buffer, column));
    }

    /// Keeps `why` for [`Device::failure`], unless something is kept.
    pub(super) fn failed(&self, why: String) {
        self.failure
            .lock()
            .unwrap_or_else(|held| held.into_inner())
            .get_or_insert(why);
    }

    /// What went wrong in a launch since this was last asked, if anything
    /// did: a driver whose kernels are launched by threads asks when they
    /// are done, and what was written by then is not to be used.
    pub(super) fn failure(&self) -> Result<(), String> {
        match self
            .failure
            .lock()
            .unwrap_or_else(|held| held.into_inner())
            .take()
        {
            Some(why) => Err(why),
            None => Ok(()),
        }
    }

    /// Launches `kernel` on buffers in the prover's memory: sends each of
    /// `inputs`, in the order the kernel's function takes them, launches,
    /// and fetches what it wrote into `output`.
    ///
    /// A run of launches that each read what the one before wrote keeps
    /// that on the GPU, through `chain`: with `last` false what is written
    /// is not fetched, and the next launch that is given `output` to read
    /// reads it where it is. The last of the run fetches.
    ///
    /// # Safety
    ///
    /// `output` is good for writing as many words as the kernel's manifest
    /// said it writes, and each of `inputs` for reading as many as it said
    /// the kernel reads of it, but for one that `chain` holds, which is not
    /// read.
    pub(super) unsafe fn call(
        &self,
        kernel: &Kernel,
        chain: &mut Chain,
        output: *mut u32,
        inputs: &[*const u32],
        last: bool,
    ) -> Result<(), String> {
        assert_eq!(inputs.len() + 1, kernel.sizes.len());
        let mut session = self.session_for(For::Launch)?;
        let kept = chain.kept.take();
        let mut taken: Vec<Buffer> = Vec::with_capacity(kernel.sizes.len());
        let done = (|| {
            let wrote = session.buffer(kernel.sizes[0])?;
            let mut addresses = vec![wrote.address];
            taken.push(wrote);
            for (&input, &words) in inputs.iter().zip(&kernel.sizes[1..]) {
                match &kept {
                    Some((buffer, stands_for))
                        if std::ptr::eq(*stands_for, input) && buffer.words == words =>
                    {
                        addresses.push(buffer.address);
                    }
                    _ => {
                        let buffer = session.buffer(words)?;
                        addresses.push(buffer.address);
                        taken.push(buffer);
                        let buffer = &taken[taken.len() - 1];
                        // SAFETY: the caller's: the input is good for the
                        // kernel's words of it, which are the buffer's.
                        unsafe { session.send_from(buffer, 0, input, words)? };
                    }
                }
            }
            session.launch(kernel, &addresses)?;
            if last {
                // SAFETY: the caller's: the output is good for the kernel's
                // words of it, which are the buffer's.
                unsafe { session.fetch_into(&taken[0], 0, output, taken[0].words)? };
            }
            Ok(())
        })();
        // What is given back here may be handed to a later launch before
        // this one has run: the GPU does what it is asked in the order it
        // was asked, and the host waits before it touches a buffer that a
        // kernel not yet waited for does.
        if let Some((buffer, _)) = kept {
            session.release(buffer);
        }
        let mut taken = taken.into_iter();
        match taken.next() {
            Some(wrote) if done.is_ok() && !last => {
                chain.kept = Some((wrote, output.cast_const()));
            }
            Some(wrote) => session.release(wrote),
            None => {}
        }
        for buffer in taken {
            session.release(buffer);
        }
        done
    }
}

/// What a run of launches keeps on the GPU between them: see
/// [`Device::call`].
#[derive(Default)]
pub(super) struct Chain {
    /// What the launch before wrote, and the place in the prover's memory
    /// that it stands for.
    kept: Option<(Buffer, *const u32)>,
}

impl Drop for Chain {
    fn drop(&mut self) {
        // A run that ended without its last launch: an error's.
        if let Some((buffer, _)) = self.kept.take() {
            if let Ok(mut session) = device().and_then(Device::session) {
                session.release(buffer);
            }
        }
    }
}

/// Some of the GPU's memory: `words` values of 32 bits, in a buffer of
/// Metal's that this owns. One that is `lent` is memory of the host's, and
/// one of those that was lent to be written has, as `home`, what owns that
/// memory, until it is taken.
///
/// The home is freed by the session the buffer is given back to, after the
/// buffer. A buffer dropped otherwise leaves it: memory that is never freed,
/// and not memory a kernel writes after it was.
pub(super) struct Buffer {
    address: Address,
    words: usize,
    lent: bool,
    home: Option<ManuallyDrop<Home>>,
}

impl Buffer {
    /// The address of the buffer's word `at`.
    pub(super) fn at(&self, at: usize) -> Address {
        assert!(at <= self.words);
        self.address.further(at)
    }

    /// How many words the buffer is.
    pub(super) const fn words(&self) -> usize {
        self.words
    }

    /// The bytes of the GPU's memory the buffer takes.
    pub(super) fn bytes(&self) -> usize {
        4 * self.words.max(1)
    }

    /// Whether the buffer is memory of the host's, lent.
    pub(super) const fn is_lent(&self) -> bool {
        self.lent
    }

    /// Whether the buffer has what owns the host's memory that it is.
    pub(super) const fn has_home(&self) -> bool {
        self.home.is_some()
    }

    /// What owns the memory the buffer is, if the buffer has it: the
    /// caller's from here on, to keep until the buffer has been given back.
    pub(super) fn take_home(&mut self) -> Option<Home> {
        self.home.take().map(ManuallyDrop::into_inner)
    }

    /// Gives the buffer what owns the memory it is, to be freed after it.
    pub(super) fn give_home(&mut self, home: Home) {
        assert!(self.lent && self.home.is_none());
        self.home = Some(ManuallyDrop::new(home));
    }
}

/// The GPU, held by one thread.
pub(super) struct Session<'a> {
    device: &'a Device,
    state: MutexGuard<'a, State>,
    /// This thread's pool, for as long as it holds the GPU.
    pool: *mut c_void,
    /// What the copies made through this are counted for.
    purpose: std::cell::Cell<For>,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // What was launched is the GPU's to run, whoever takes it next.
        self.hand_over();
        // SAFETY: the pool was made by this session, on this thread, and
        // nothing made since is used after this.
        unsafe { (self.device.runtime.pool_pop)(self.pool) };
        HOLDING.set(HOLDING.get() - 1);
    }
}

impl Session<'_> {
    /// Says what the copies made from here on are counted for, and gives
    /// what they were counted for until now.
    pub(super) fn doing(&self, purpose: For) -> For {
        self.purpose.replace(purpose)
    }

    /// `words` values of the GPU's memory, with whatever a launch before
    /// left in them.
    pub(super) fn buffer(&mut self, words: usize) -> Result<Buffer, String> {
        // Metal gives no memory of no size, and a kernel may read none of a
        // buffer.
        let bytes = 4 * words.max(1);
        if let Some(buffer) = self
            .state
            .spare
            .get_mut(&bytes)
            .and_then(|spare| spare.pop())
        {
            self.state.spare_bytes -= bytes;
            let address = Address { buffer, offset: 0 };
            return Ok(Buffer {
                address,
                words,
                lent: false,
                home: None,
            });
        }
        let mut buffer = self.take(bytes);
        if buffer.is_none() && self.state.spare_bytes > 0 {
            // The memory may be full of what no launch is using.
            self.free_spare()?;
            buffer = self.take(bytes);
        }
        // Or of columns: the one used longest ago is moved to the host, and
        // then the next, until there is room or none is left to move.
        while buffer.is_none() && resident::move_one_out(self)? {
            self.free_spare()?;
            buffer = self.take(bytes);
        }
        match buffer {
            Some(buffer) => {
                let address = Address { buffer, offset: 0 };
                Ok(Buffer {
                    address,
                    words,
                    lent: false,
                    home: None,
                })
            }
            None => Err(format!(
                "Metal, taking memory of the GPU: none was given: {bytes} bytes asked for, \
                 {} held of {}",
                self.state.allocated, self.device.limit
            )),
        }
    }

    /// Asks Metal for a buffer of `bytes`, and gives it, or nothing where
    /// there is no memory to give.
    fn take(&mut self, bytes: usize) -> Option<Id> {
        // A test may say that the GPU is out of memory for this thread
        // while its columns hold more than so many bytes: memory is not
        // filled to see what a full one does.
        #[cfg(test)]
        if FULL_AT
            .get()
            .is_some_and(|most| self.state.columns.held() + bytes > most)
        {
            return None;
        }
        // Metal gives more than there is, and the system swaps: what this
        // loader holds is kept under what Metal recommends.
        let limit = self.device.limit;
        #[cfg(test)]
        let limit = LIMIT_AT.get().unwrap_or(limit);
        if self.state.allocated + bytes > limit {
            return None;
        }
        // SAFETY: a device makes a buffer of a length, with options, and
        // gives it retained, or gives none.
        let buffer = unsafe {
            send!(self.device.runtime, Id, self.device.gpu, new_buffer, bytes => usize, SHARED => usize)
        };
        if buffer.is_null() {
            return None;
        }
        self.state.allocated += bytes;
        Some(buffer)
    }

    /// Where the GPU keeps the `words` values that `make` gives, which are
    /// the same whenever they are asked for by this name: sent the first
    /// time, and kept until the process ends.
    pub(super) fn constant(
        &mut self,
        what: &'static str,
        words: usize,
        make: impl FnOnce() -> Vec<u32>,
    ) -> Result<Address, String> {
        if let Some(&address) = self.state.constants.get(&(what, words)) {
            return Ok(address);
        }
        let values = make();
        assert_eq!(values.len(), words);
        let buffer = self.buffer(words)?;
        self.send(&buffer, 0, &values)?;
        self.state.constants.insert((what, words), buffer.address);
        Ok(buffer.address)
    }

    /// `words` values of the host's memory at `from` as a buffer of the
    /// GPU's, which is that memory: nothing is copied, and a kernel reads
    /// the values where they lie. Nothing, where the memory is not what
    /// Metal takes: whole pages that begin at a page, mapped and not given
    /// by `malloc`. Those are the host's allocations of
    /// [`pages::LARGE_BYTES`] and more.
    ///
    /// The buffer is for kernels to read. It is given back with
    /// [`Session::release`], which waits for the kernels that read it.
    ///
    /// # Safety
    ///
    /// `from` is good for reading `words` words and stays so, with no word
    /// of them written, until the buffer has been given back.
    pub(super) unsafe fn lend(&mut self, from: *const u32, words: usize) -> Option<Buffer> {
        // SAFETY: the caller's.
        let buffer = unsafe { self.wrap(from.cast_mut(), words) }?;
        self.state.lent.insert(buffer as usize);
        self.device.lent.fetch_add(1, Ordering::Relaxed);
        self.device
            .lent_bytes
            .fetch_add(4 * words as u64, Ordering::Relaxed);
        let address = Address { buffer, offset: 0 };
        Some(Buffer {
            address,
            words,
            lent: true,
            home: None,
        })
    }

    /// `words` values of the host's memory at `into` as a buffer of the
    /// GPU's for kernels to write: what they make is written where the host
    /// will read it, and nothing is fetched. `home` is what owns the memory,
    /// and the buffer keeps it. Where the memory is not what Metal takes,
    /// as for [`Session::lend`], `home` is given back and the caller takes a
    /// buffer of the GPU's.
    ///
    /// When what was to be written has been launched the buffer is sealed,
    /// [`Session::seal`], and nothing is written to it again. Given back
    /// with its home, it frees the home after itself.
    ///
    /// # Safety
    ///
    /// `into` is memory that `home` owns, good for writing `words` words
    /// for as long as `home` is not dropped. Nothing reads or writes those
    /// words but this session's kernels until [`Session::settle`] has been
    /// asked of the buffer after it was sealed, and nothing writes them
    /// after that until the buffer has been given back.
    pub(super) unsafe fn lend_to_write(
        &mut self,
        into: *mut u32,
        words: usize,
        home: Home,
    ) -> Result<Buffer, Home> {
        // SAFETY: the caller's.
        let Some(buffer) = (unsafe { self.wrap(into, words) }) else {
            return Err(home);
        };
        self.device.written.fetch_add(1, Ordering::Relaxed);
        self.device
            .written_bytes
            .fetch_add(4 * words as u64, Ordering::Relaxed);
        let address = Address { buffer, offset: 0 };
        Ok(Buffer {
            address,
            words,
            lent: true,
            home: Some(ManuallyDrop::new(home)),
        })
    }

    /// Says that what was to be written to a buffer of the host's memory
    /// has been launched: from here on nothing is written to it through the
    /// GPU, as to any lent buffer. A buffer of the GPU's own is left as it
    /// is.
    pub(super) fn seal(&mut self, buffer: &Buffer) {
        if buffer.lent {
            self.state.lent.insert(buffer.address.buffer as usize);
        }
    }

    /// Waits for the kernels launched that read or write the buffer: the
    /// host reads what they made only then.
    pub(super) fn settle(&self, buffer: &Buffer) -> Result<(), String> {
        self.quiet(buffer.address)
    }

    /// Metal's buffer that is `words` words of the host's memory at `at`,
    /// retained, and counted among those not given back: nothing, where the
    /// memory is too little, not at a page, or not what Metal takes.
    ///
    /// # Safety
    ///
    /// `at` is good for reading `words` words until the buffer is released.
    unsafe fn wrap(&mut self, at: *mut u32, words: usize) -> Option<Id> {
        let bytes = 4 * words;
        if bytes < pages::LARGE_BYTES || !(at as usize).is_multiple_of(pages::page_bytes()) {
            return None;
        }
        // The pages the words lie in, the last of them whole: from a page,
        // they are mapped, each holding a word that is. For memory of the
        // process's allocator they are pages of the one mapping the words
        // are in (`pages.rs`), which is what Metal asks; what else is this
        // large and at a page is rare, and Metal may refuse it.
        let whole = pages::whole_pages(bytes);
        // SAFETY: a device makes a buffer of memory it is given, of a
        // length, with options and with nothing to call when the buffer is
        // freed, and gives it retained, or gives none. The memory is the
        // caller's to keep.
        let buffer = unsafe {
            send!(
                self.device.runtime, Id, self.device.gpu, new_buffer_no_copy,
                at.cast::<c_void>() => *mut c_void, whole => usize, SHARED => usize,
                std::ptr::null_mut() => Id
            )
        };
        #[cfg(test)]
        let buffer = if LENT_NONE.get() && !buffer.is_null() {
            // SAFETY: the buffer was made a line ago and nothing has it.
            unsafe { (self.device.runtime.release)(buffer) };
            std::ptr::null_mut()
        } else {
            buffer
        };
        if buffer.is_null() {
            return None;
        }
        self.device.lent_now.fetch_add(1, Ordering::Relaxed);
        Some(buffer)
    }

    /// Gives back a buffer that is memory of the host's, once the kernels
    /// that read or write it have run: from then on the memory is the
    /// host's alone, and is freed here if the buffer had what owns it.
    fn take_back(&mut self, buffer: Buffer) {
        // What went wrong in a kernel is the next waiter's to hear.
        if let Err(why) = self.quiet(buffer.address) {
            self.device.failed(why);
        }
        // The memory is the host's to free once this has been given back,
        // and not before: a kernel may have been reading it until now.
        // SAFETY: the buffer is this device's, and says where its bytes
        // are without reading them.
        let lent = unsafe { self.place(buffer.address) };
        assert!(
            pages::is_mapped(lent.cast(), pages::page_bytes()),
            "memory lent to the GPU was freed before it was given back"
        );
        self.state.lent.remove(&(buffer.address.buffer as usize));
        self.device.lent_now.fetch_sub(1, Ordering::Relaxed);
        // SAFETY: the buffer is one this device made of the host's memory,
        // which nothing reads now: it is released once, and frees nothing.
        unsafe { (self.device.runtime.release)(buffer.address.buffer) };
        // And then what owned the memory, if the buffer had it still: no
        // one took what was written there.
        if let Some(home) = buffer.home {
            drop(ManuallyDrop::into_inner(home));
        }
    }

    /// Whether the buffer `address` is in is memory of the host's, lent:
    /// then nothing writes to it through the GPU.
    fn is_lent(&self, address: Address) -> bool {
        self.state.lent.contains(&(address.buffer as usize))
    }

    /// Gives a buffer back: to be kept for a launch of the same size, or,
    /// if it is memory of the host's, to be the host's alone again.
    pub(super) fn release(&mut self, buffer: Buffer) {
        if buffer.lent {
            return self.take_back(buffer);
        }
        let bytes = 4 * buffer.words.max(1);
        if self.state.spare_bytes + bytes > SPARE_BYTES {
            // What went wrong in a kernel is the next waiter's to hear.
            if let Err(why) = self.free_spare() {
                self.device.failed(why);
            }
        }
        self.state
            .spare
            .entry(bytes)
            .or_default()
            .push(buffer.address.buffer);
        self.state.spare_bytes += bytes;
    }

    fn free_spare(&mut self) -> Result<(), String> {
        if self.state.spare_bytes == 0 {
            return Ok(());
        }
        // A buffer given back may still be read or written by a kernel that
        // was launched and has not run: it is waited for first.
        let waited = self.wait();
        for (bytes, spare) in std::mem::take(&mut self.state.spare) {
            for buffer in spare {
                // SAFETY: the buffer is one this device made and nothing
                // holds: it is released once.
                unsafe { (self.device.runtime.release)(buffer) };
                self.state.allocated -= bytes;
            }
        }
        self.state.spare_bytes = 0;
        waited
    }

    /// The list of the columns that stay on the GPU.
    pub(super) fn columns(&mut self) -> &mut resident::Registry {
        &mut self.state.columns
    }

    /// Where a place in the GPU's memory is in this process's.
    ///
    /// # Safety
    ///
    /// `address` is of memory of this device's.
    unsafe fn place(&self, address: Address) -> *mut u32 {
        // SAFETY: the caller's: a buffer of shared memory says where its
        // bytes are, and the offset is within them.
        unsafe {
            let contents = send!(self.device.runtime, *mut u8, address.buffer, contents);
            contents.add(address.offset).cast()
        }
    }

    /// Waits for the kernels launched, if one of them reads or writes the
    /// buffer `address` is in: the host touches a buffer only then.
    fn quiet(&self, address: Address) -> Result<(), String> {
        let busy = self
            .state
            .commands
            .borrow()
            .busy
            .contains(&(address.buffer as usize));
        if busy {
            self.wait()
        } else {
            Ok(())
        }
    }

    /// `values` to the buffer, from its word `at` on.
    pub(super) fn send(&self, buffer: &Buffer, at: usize, values: &[u32]) -> Result<(), String> {
        // SAFETY: a slice is good for reading all of itself.
        unsafe { self.send_from(buffer, at, values.as_ptr(), values.len()) }
    }

    /// `words` values at `from` to the buffer, from its word `at` on.
    ///
    /// # Safety
    ///
    /// `from` is good for reading `words` words.
    pub(super) unsafe fn send_from(
        &self,
        buffer: &Buffer,
        at: usize,
        from: *const u32,
        words: usize,
    ) -> Result<(), String> {
        assert!(at + words <= buffer.words);
        // SAFETY: the caller's, and the buffer has room from `at` on.
        unsafe { self.send_to(buffer.at(at), from, words) }
    }

    /// `words` values at `from` to the GPU's memory at `address`, once the
    /// kernels that touch that memory have run.
    ///
    /// # Safety
    ///
    /// `from` is good for reading `words` words, and `address` is of
    /// memory of this device's with room for as many.
    pub(super) unsafe fn send_to(
        &self,
        address: Address,
        from: *const u32,
        words: usize,
    ) -> Result<(), String> {
        if words == 0 {
            return Ok(());
        }
        assert!(
            !self.is_lent(address),
            "memory the host lent is not written through the GPU"
        );
        let start = std::time::Instant::now();
        let waited = self.quiet(address);
        if waited.is_ok() {
            // SAFETY: the caller's; the two are not the same memory, one
            // being the GPU's buffer.
            unsafe { std::ptr::copy_nonoverlapping(from, self.place(address), words) };
        }
        self.device
            .sending
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.device
            .sent
            .fetch_add(4 * words as u64, Ordering::Relaxed);
        traffic::sent(self.purpose.get(), 4 * words as u64);
        waited
    }

    /// The buffer's values from its word `at` on, into `values`, once every
    /// kernel that touches it has run.
    pub(super) fn fetch(
        &self,
        buffer: &Buffer,
        at: usize,
        values: &mut [u32],
    ) -> Result<(), String> {
        // SAFETY: a slice borrowed uniquely is good for writing all of
        // itself.
        unsafe { self.fetch_into(buffer, at, values.as_mut_ptr(), values.len()) }
    }

    /// `words` of the buffer's values from its word `at` on, to `into`.
    ///
    /// # Safety
    ///
    /// `into` is good for writing `words` words.
    pub(super) unsafe fn fetch_into(
        &self,
        buffer: &Buffer,
        at: usize,
        into: *mut u32,
        words: usize,
    ) -> Result<(), String> {
        assert!(at + words <= buffer.words);
        // SAFETY: the caller's, and the buffer has `words` words from `at`.
        unsafe { self.fetch_from(buffer.at(at), into, words) }
    }

    /// `words` values of the GPU's memory at `address`, to `into`, once
    /// every kernel that touches that memory has run.
    ///
    /// # Safety
    ///
    /// `into` is good for writing `words` words, and `address` is of
    /// memory of this device's that has as many.
    pub(super) unsafe fn fetch_from(
        &self,
        address: Address,
        into: *mut u32,
        words: usize,
    ) -> Result<(), String> {
        if words == 0 {
            return Ok(());
        }
        let start = std::time::Instant::now();
        let waited = self.quiet(address);
        if waited.is_ok() {
            // SAFETY: the caller's; the two are not the same memory, one
            // being the GPU's buffer.
            unsafe { std::ptr::copy_nonoverlapping(self.place(address).cast_const(), into, words) };
        }
        self.device
            .fetching
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.device
            .fetched
            .fetch_add(4 * words as u64, Ordering::Relaxed);
        traffic::fetched(self.purpose.get(), 4 * words as u64);
        waited
    }

    /// The command buffer that is open, with an encoder of the kind asked
    /// for: made if there is none, and its encoder changed if it is of the
    /// other kind.
    fn open(&self, compute: bool) -> Result<(Id, Id), String> {
        let runtime = &self.device.runtime;
        let mut commands = self.state.commands.borrow_mut();
        // SAFETY: a queue gives a command buffer, and a command buffer an
        // encoder of either kind: each is retained here, since it is used
        // until it is handed over, which may be after this thread's pool
        // is emptied. An encoder is ended before another is made.
        unsafe {
            let buffer = match &commands.open {
                Some(open) => open.buffer,
                None => {
                    let buffer = send!(runtime, Id, self.device.queue, command_buffer);
                    if buffer.is_null() {
                        return Err("Metal: the queue gave no command buffer".into());
                    }
                    (runtime.retain)(buffer)
                }
            };
            if let Some(open) = &commands.open {
                if open.compute == compute {
                    return Ok((open.buffer, open.encoder));
                }
                send!(runtime, (), open.encoder, end_encoding);
                (runtime.release)(open.encoder);
            }
            let launches = commands.open.as_ref().map_or(0, |open| open.launches);
            let encoder = if compute {
                send!(runtime, Id, buffer, compute_encoder)
            } else {
                send!(runtime, Id, buffer, blit_encoder)
            };
            if encoder.is_null() {
                // Nothing can be put in the buffer: it is handed over as it
                // is, so that what it holds is not lost.
                commands.open = None;
                send!(runtime, (), buffer, commit);
                commands.committed.push(buffer);
                return Err("Metal: a command buffer gave nothing to write to it with".into());
            }
            let encoder = (runtime.retain)(encoder);
            commands.open = Some(Open {
                buffer,
                encoder,
                compute,
                launches,
            });
            Ok((buffer, encoder))
        }
    }

    /// Hands the open command buffer to the GPU, if there is one.
    fn hand_over(&self) {
        let runtime = &self.device.runtime;
        let mut commands = self.state.commands.borrow_mut();
        if let Some(open) = commands.open.take() {
            // SAFETY: the encoder is the open buffer's, ended once and
            // released once; the buffer is handed over once and kept,
            // retained, until it is looked at.
            unsafe {
                send!(runtime, (), open.encoder, end_encoding);
                (runtime.release)(open.encoder);
                send!(runtime, (), open.buffer, commit);
            }
            commands.committed.push(open.buffer);
        }
    }

    /// `words` values of the GPU's memory at `from`, to its memory at
    /// `to`, in their turn among the kernels launched.
    ///
    /// Both must be of memory of this device's with as many words, and the
    /// two stretches must not overlap.
    pub(super) fn copy(&self, to: Address, from: Address, words: usize) -> Result<(), String> {
        if words == 0 {
            return Ok(());
        }
        assert!(!to.overlaps(from, words));
        assert!(
            !self.is_lent(to),
            "memory the host lent is not written through the GPU"
        );
        let (_, encoder) = self.open(false)?;
        // SAFETY: the caller's: both stretches are in buffers of this
        // device's. The encoder is one that copies.
        unsafe {
            send!(
                self.device.runtime, (), encoder, copy,
                from.buffer => Id, from.offset => usize, to.buffer => Id, to.offset => usize,
                4 * words => usize
            );
        }
        let mut commands = self.state.commands.borrow_mut();
        commands.busy.insert(to.buffer as usize);
        commands.busy.insert(from.buffer as usize);
        Ok(())
    }

    /// `words` values of the GPU's memory from `address` on each made
    /// `value`, once the kernels that touch that memory have run: one
    /// value at every row, with nothing sent.
    ///
    /// The address must be of memory of this device's with as many words.
    pub(super) fn fill(&self, address: Address, value: u32, words: usize) -> Result<(), String> {
        if words == 0 {
            return Ok(());
        }
        assert!(
            !self.is_lent(address),
            "memory the host lent is not written through the GPU"
        );
        self.quiet(address)?;
        // SAFETY: the caller's: the stretch is this device's, and no
        // kernel not yet run touches it.
        unsafe { std::slice::from_raw_parts_mut(self.place(address), words).fill(value) };
        Ok(())
    }

    /// Launches `kernel` on the GPU's memory at `addresses`: where it
    /// writes, and then what it reads, in the order its function takes
    /// them. It does not wait for the kernel: a fetch does.
    ///
    /// Each address must be of memory of this device's that has the words
    /// the kernel's manifest gives for it, and the first must overlap none
    /// of the others.
    pub(super) fn launch(&mut self, kernel: &Kernel, addresses: &[Address]) -> Result<(), String> {
        assert_eq!(addresses.len(), kernel.sizes.len());
        assert!(addresses[1..].iter().all(|&read| read != addresses[0]));
        assert!(
            !self.is_lent(addresses[0]),
            "memory the host lent is not written through the GPU"
        );
        let pipeline = self.loaded(kernel)?;
        let (_, encoder) = self.open(true)?;
        let runtime = &self.device.runtime;
        let size = |[width, height, depth]: [usize; 3]| Size {
            width,
            height,
            depth,
        };
        // SAFETY: the pipeline is of a function loaded on this device,
        // which takes as many buffers as the manifest gave it, bound here
        // in its order; the encoder is one that launches.
        unsafe {
            send!(runtime, (), encoder, set_pipeline, pipeline => Id);
            for (index, address) in addresses.iter().enumerate() {
                send!(
                    runtime, (), encoder, set_buffer,
                    address.buffer => Id, address.offset => usize, index => usize
                );
            }
            send!(
                runtime, (), encoder, dispatch,
                size(kernel.global) => Size, size(kernel.local) => Size
            );
        }
        self.device.launches.fetch_add(1, Ordering::Relaxed);
        let full = {
            let mut commands = self.state.commands.borrow_mut();
            for address in addresses {
                commands.busy.insert(address.buffer as usize);
            }
            let open = commands.open.as_mut().expect("opened above");
            open.launches += 1;
            open.launches >= LAUNCHES_A_BUFFER
        };
        if full {
            self.hand_over();
            if self.state.commands.borrow().committed.len() >= BUFFERS_UNSEEN {
                self.wait()
                    .map_err(|why| format!("{why}, by the time {} was launched", kernel.name()))?;
            }
        }
        Ok(())
    }

    /// Waits until every kernel launched has run, and says what went wrong
    /// in one, if anything did.
    pub(super) fn wait(&self) -> Result<(), String> {
        self.hand_over();
        let runtime = &self.device.runtime;
        let mut commands = self.state.commands.borrow_mut();
        let committed = std::mem::take(&mut commands.committed);
        commands.busy.clear();
        let mut wrong = None;
        // SAFETY: each is a command buffer handed over and retained, looked
        // at once and released once. A queue runs its buffers in the order
        // they were handed over, so each is waited for in turn.
        unsafe {
            for buffer in committed {
                send!(runtime, (), buffer, wait);
                let error = send!(runtime, Id, buffer, error);
                if !error.is_null() && wrong.is_none() {
                    wrong = Some(format!("Metal, running kernels: {}", runtime.said(error)));
                }
                (runtime.release)(buffer);
            }
        }
        wrong.map_or(Ok(()), Err)
    }

    /// The kernel's pipeline on the GPU, its image loaded the first time.
    fn loaded(&self, kernel: &Kernel) -> Result<Id, String> {
        let loaded = kernel.loaded.get_or_init(|| {
            let runtime = &self.device.runtime;
            let image = &kernel.images[kernel.image.0..kernel.image.0 + kernel.image.1];
            let name = kernel.name();
            // SAFETY: the image's bytes are copied into the data; the
            // device makes a library of it, the library a function by a
            // name that is one of the system's strings, and the device a
            // pipeline of the function: each is given retained, or not at
            // all with the reason. Loading runs nothing on the GPU.
            unsafe {
                let data = (runtime.data_create)(
                    image.as_ptr().cast(),
                    image.len(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
                if data.is_null() {
                    return Err(format!("Metal, loading {name}: the system took no bytes"));
                }
                let mut error: Id = std::ptr::null_mut();
                let library = send!(
                    runtime, Id, self.device.gpu, new_library,
                    data => Id, &mut error => *mut Id
                );
                (runtime.data_release)(data);
                if library.is_null() {
                    return Err(format!("Metal, loading {name}: {}", runtime.said(error)));
                }
                let named = send!(
                    runtime, Id, runtime.string, string_with_utf8,
                    kernel.function.as_ptr() => *const c_char
                );
                let function = send!(runtime, Id, library, new_function, named => Id);
                (runtime.release)(library);
                if function.is_null() {
                    return Err(format!(
                        "Metal, finding {name} in its image: it is not there"
                    ));
                }
                let mut error: Id = std::ptr::null_mut();
                let pipeline = send!(
                    runtime, Id, self.device.gpu, new_pipeline,
                    function => Id, &mut error => *mut Id
                );
                (runtime.release)(function);
                if pipeline.is_null() {
                    return Err(format!(
                        "Metal, making {name} ready to launch: {}",
                        runtime.said(error)
                    ));
                }
                let most = send!(runtime, usize, pipeline, most_threads);
                #[cfg(test)]
                let most = THREADS_AT.get().map_or(most, |fewer| most.min(fewer));
                let threads: usize = kernel.local.iter().product();
                if threads > most {
                    (runtime.release)(pipeline);
                    return Err(format!(
                        "{name} is launched as {threads} threads in a group, and this GPU \
                         starts {most} of it together at the most: write the kernels again on \
                         this machine"
                    ));
                }
                Ok(Loaded { pipeline })
            }
        });
        match loaded {
            Ok(loaded) => Ok(loaded.pipeline),
            Err(why) => Err(why.clone()),
        }
    }
}

struct Loaded {
    pipeline: Id,
}

/// One kernel of a pack for Metal.
pub(super) struct Kernel {
    function: CString,
    /// The pack's file of images, and where this kernel's is in it.
    images: Arc<Vec<u8>>,
    image: (usize, usize),
    global: [usize; 3],
    local: [usize; 3],
    /// The words of each buffer the function takes, in its own order: what
    /// it writes, and then what it reads.
    sizes: Vec<usize>,
    loaded: OnceLock<Result<Loaded, String>>,
}

// SAFETY: a pipeline is the device's, and is used only by a thread that
// holds the device's session.
unsafe impl Send for Kernel {}
// SAFETY: as above.
unsafe impl Sync for Kernel {}

impl Kernel {
    /// A kernel as its manifest's record gives it, checked: `image` is where
    /// its image is in `images`, the first byte and how many, and `sizes`
    /// the words of each buffer its function takes.
    pub(super) fn new(
        function: &str,
        images: &Arc<Vec<u8>>,
        image: (usize, usize),
        global: [u32; 3],
        local: [u32; 3],
        sizes: Vec<usize>,
    ) -> Result<Self, String> {
        let end = image.0.checked_add(image.1);
        if image.1 < 8 || end.is_none_or(|end| end > images.len()) {
            return Err(format!(
                "{function}: its image is not inside the pack's file"
            ));
        }
        let bytes = &images[image.0..image.0 + image.1];
        // What macOS's compiler makes begins and ends so, and names the
        // function it holds.
        if !bytes.starts_with(b"MTLB") || !bytes.ends_with(b"ENDT") {
            return Err(format!("{function}: its image is not a Metal library"));
        }
        let named = function.as_bytes();
        if named.is_empty() || !bytes.windows(named.len()).any(|window| window == named) {
            return Err(format!("{function}: its image does not name it"));
        }
        // What a GPU can be asked to start, and what Metal binds to a
        // function: these say so before a proof has begun. A pipeline says
        // how many threads of its own kernel start together when the
        // kernel is loaded.
        let threads: u64 = local.iter().map(|&size| u64::from(size)).product();
        let right = global.iter().chain(&local).all(|&size| size >= 1) && threads <= MOST_THREADS;
        if !right {
            return Err(format!(
                "{function}: a GPU does not launch {global:?} groups of {local:?} threads"
            ));
        }
        if sizes.is_empty() || sizes.len() > MOST_BUFFERS {
            return Err(format!(
                "{function}: Metal binds from one to {MOST_BUFFERS} buffers to a kernel, not {}",
                sizes.len()
            ));
        }
        Ok(Self {
            function: CString::new(function)
                .map_err(|_| format!("{function:?} has a zero byte in it"))?,
            images: Arc::clone(images),
            image,
            global: global.map(|size| size as usize),
            local: local.map(|size| size as usize),
            sizes,
            loaded: OnceLock::new(),
        })
    }

    pub(super) fn name(&self) -> &str {
        self.function.to_str().unwrap_or("a kernel")
    }

    /// The words of each buffer the function takes, in its own order.
    pub(super) fn sizes(&self) -> &[usize] {
        &self.sizes
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let Some(Ok(loaded)) = self.loaded.take() else {
            return;
        };
        if let Ok(session) = device().and_then(Device::session) {
            // SAFETY: the pipeline was made on this device once and is
            // released once; nothing launched is still running after the
            // wait, and nothing holds the pipeline past the kernel.
            unsafe {
                let _ = session.wait();
                (session.device.runtime.release)(loaded.pipeline);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        family_number, first_macos, pages, Address, Arch, Id, Kernel, Sel, LENT_NONE, LIMIT_AT,
        THREADS_AT,
    };
    use std::ffi::c_void;
    use std::path::Path;
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    /// The columns of processes that share the GPU take, between them,
    /// the part of the memory Metal recommends that one process's would.
    #[test]
    fn a_shared_gpus_room_is_a_part_of_the_columns_share() {
        const GB: usize = 1 << 30;
        assert_eq!(super::room(16 * GB, 1), 16 * GB / super::COLUMNS_SHARE);
        assert_eq!(super::room(16 * GB, 2), 16 * GB / super::COLUMNS_SHARE / 2);
        for sharers in 1..=8 {
            assert!(sharers * super::room(16 * GB, sharers) <= super::room(16 * GB, 1));
        }
        assert_eq!(super::room(0, 3), 0);
    }

    fn in_buffer(buffer: usize, offset: usize) -> Address {
        Address {
            buffer: buffer as super::Id,
            offset,
        }
    }

    #[test]
    fn an_address_further_on_is_four_bytes_a_word() {
        let start = in_buffer(0x1000, 0);
        assert_eq!(start.further(0), start);
        assert_eq!(start.further(1), in_buffer(0x1000, 4));
        assert_eq!(start.further(3).further(5), start.further(8));
        assert_eq!(start.further(1 << 30), in_buffer(0x1000, 1 << 32));
        // It stays in its buffer, and is another buffer's address at no
        // number of words.
        assert_ne!(start.further(0x1000 / 4), in_buffer(0x2000, 0));
        assert_eq!(Address::NONE, in_buffer(0, 0));
    }

    #[test]
    fn stretches_overlap_when_they_share_a_word_of_one_buffer() {
        let start = in_buffer(0x1000, 64);
        // The same stretch, and one that begins inside the other, either
        // way round.
        assert!(start.overlaps(start, 1));
        assert!(start.overlaps(start.further(7), 8));
        assert!(start.further(7).overlaps(start, 8));
        // One that begins where the other ends does not, either way round.
        assert!(!start.overlaps(start.further(8), 8));
        assert!(!start.further(8).overlaps(start, 8));
        // And none of no words does.
        assert!(!start.overlaps(start, 0));
        // The same words of another buffer are other words.
        assert!(!start.overlaps(in_buffer(0x2000, 64), 8));
    }

    #[test]
    fn a_family_and_a_language_version_are_metals_own() {
        assert_eq!(family_number("Apple9"), Some(1009));
        assert_eq!(family_number("Apple1"), Some(1001));
        assert_eq!(family_number("Apple10"), Some(1010));
        assert_eq!(family_number("Mac2"), Some(2002));
        for not_one in [
            "",
            "Apple",
            "Apple0",
            "apple9",
            "Apple9 ",
            "Apple-9",
            "Apple+9",
            "sm_86",
            "Mac",
            "Apple1000",
        ] {
            assert_eq!(family_number(not_one), None, "{not_one:?}");
        }
        assert_eq!(first_macos("metal4.0"), Some(26));
        assert_eq!(first_macos("metal3.1"), Some(14));
        assert_eq!(first_macos("metal3.0"), Some(13));
        assert_eq!(first_macos("macos-metal2.0"), Some(0));
        for not_one in ["", "metal4", "metal5.0", "Metal4.0", "PTX"] {
            assert_eq!(first_macos(not_one), None, "{not_one:?}");
        }
    }

    #[test]
    fn a_pack_is_loaded_by_a_gpu_of_its_family_on_a_system_new_enough() {
        let pack = Path::new("/a/pack");
        let refused = |arch: Option<&str>, version: Option<&str>| {
            Arch::of(arch, version, pack).err().expect("taken")
        };
        // What a pack must say of itself.
        for arch in [None, Some("sm_86"), Some("Apple")] {
            assert!(refused(arch, Some("metal4.0")).contains("does not say what GPU"));
        }
        for version in [None, Some("metal9.9"), Some("")] {
            assert!(refused(Some("Apple9"), version).contains("what version of Metal's language"));
        }
        // And what loads it.
        let arch = Arch::of(Some("Apple9"), Some("metal4.0"), pack).unwrap();
        assert_eq!((arch.family_number, arch.macos), (1009, 26));
        assert!(arch.loaded_by(26, true, "a GPU", pack).is_ok());
        assert!(arch.loaded_by(27, true, "a GPU", pack).is_ok());
        let older = arch.loaded_by(25, true, "a GPU", pack).unwrap_err();
        assert!(
            older.contains("metal4.0")
                && older.contains("macOS 26 and later")
                && older.contains("macOS 25")
        );
        let other = arch.loaded_by(26, false, "a GPU", pack).unwrap_err();
        assert!(other.contains("the family Apple9") && other.contains("a GPU is not of it"));
        let old = Arch::of(Some("Mac2"), Some("metal3.0"), pack).unwrap();
        assert!(old.loaded_by(13, true, "a GPU", pack).is_ok());
        assert!(old.loaded_by(12, true, "a GPU", pack).is_err());
    }

    /// What a manifest's record must say of a kernel before a proof begins,
    /// with no GPU asked: its image is one of Metal's libraries, whole, in
    /// the pack's file, and names the kernel; its launch is one a GPU
    /// starts; and its buffers are as many as Metal binds.
    #[test]
    fn a_kernel_is_a_library_that_names_it_and_a_launch_metal_takes() {
        let library =
            |name: &str| [b"MTLB\x01\x02\x03\x04", name.as_bytes(), b"\x05\x06ENDT"].concat();
        let one = library("tinystark_one").len();
        let images = Arc::new([library("tinystark_one"), library("tinystark_two")].concat());
        let refused = |function: &str, image, global, local, sizes: Vec<usize>| match Kernel::new(
            function, &images, image, global, local, sizes,
        ) {
            Ok(_) => String::from("taken"),
            Err(why) => why,
        };
        let (groups, threads) = ([4, 1, 1], [32, 1, 1]);
        let taken = |image, global, local, sizes: Vec<usize>| {
            refused("tinystark_one", image, global, local, sizes)
        };
        assert_eq!(taken((0, one), groups, threads, vec![64, 64]), "taken");
        assert_eq!(
            refused("tinystark_two", (one, one), groups, threads, vec![64]),
            "taken"
        );
        // An image that is not in the file, or is too short to be one.
        for image in [
            (2 * one, 8),
            (one + 1, one),
            (usize::MAX, 8),
            (0, 7),
            (0, 0),
        ] {
            let why = taken(image, groups, threads, vec![64]);
            assert!(
                why.contains("not inside the pack's file"),
                "{image:?}: {why}"
            );
        }
        // One that is not a library from its first letters to its last: a
        // byte short at either end, and a byte into the next.
        for image in [(0, one - 1), (1, one - 1), (0, one + 1), (4, one)] {
            let why = taken(image, groups, threads, vec![64]);
            assert!(why.contains("is not a Metal library"), "{image:?}: {why}");
        }
        // A library whole, of another kernel.
        let why = taken((one, one), groups, threads, vec![64]);
        assert!(
            why.contains("tinystark_one: its image does not name it"),
            "{why}"
        );
        // A launch of no groups or no threads, and of more threads in a
        // group than any GPU starts together; as many as that is taken.
        for (global, local) in [
            ([0, 1, 1], threads),
            ([4, 1, 0], threads),
            (groups, [0, 1, 1]),
            (groups, [32, 1, 0]),
            (groups, [64, 32, 1]),
            (groups, [1025, 1, 1]),
        ] {
            let why = taken((0, one), global, local, vec![64]);
            assert!(
                why.contains("a GPU does not launch"),
                "{global:?} {local:?}: {why}"
            );
        }
        assert_eq!(taken((0, one), groups, [32, 32, 1], vec![64]), "taken");
        assert_eq!(
            taken((0, one), [1 << 20, 1 << 10, 1], threads, vec![64]),
            "taken"
        );
        // No buffer, and one more than Metal binds.
        for count in [0, 32, 40] {
            let why = taken((0, one), groups, threads, vec![64; count]);
            assert!(
                why.contains("Metal binds from one to 31 buffers"),
                "{count}: {why}"
            );
        }
        assert_eq!(taken((0, one), groups, threads, vec![64; 31]), "taken");
        assert_eq!(taken((0, one), groups, threads, vec![64]), "taken");
    }

    /// A copy on the GPU is of one stretch to another that shares no word
    /// with it.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says. Without
    /// one there is no GPU.
    /// Whether the tests' pack names a device: the tests of the GPU's own
    /// memory are not run without one.
    fn a_device_is_named() -> bool {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device().is_none() {
            eprintln!("no device is named: not run");
        }
        pack.device().is_some()
    }

    /// Words of the host's in a mapping of their own: twice the least that
    /// is lent and some more, so not a whole number of pages.
    fn lendable() -> Vec<u32> {
        let words = 2 * pages::LARGE_BYTES / 4 + 1000;
        (0..words as u32)
            .map(|at| at.wrapping_mul(0x9e37_79b9) | 1)
            .collect()
    }

    /// Whether anything asked of the GPU has not been waited for.
    fn pending(session: &super::Session<'_>) -> bool {
        let commands = session.state.commands.borrow();
        commands.open.is_some() || !commands.committed.is_empty()
    }

    #[test]
    fn memory_of_whole_pages_at_a_page_is_lent_and_read_where_it_lies() {
        if !a_device_is_named() {
            return;
        }
        let values = lendable();
        let bytes = 4 * values.len() as u64;
        let device = super::device().unwrap();
        let mut session = device.session().unwrap();
        // Lending and sending are this thread's alone while it holds the
        // GPU, so the counts are compared exactly.
        let (lent_before, bytes_before, now_before) = device.lent();
        let sent_before = device.counts().1;
        let into = session.buffer(values.len()).unwrap();
        let allocated = session.state.allocated;
        // SAFETY: the vector is not written or dropped until the buffer has
        // been given back.
        let lent = unsafe { session.lend(values.as_ptr(), values.len()) }.expect("not lent");
        assert!(lent.is_lent());
        assert_eq!(lent.words(), values.len());
        // The buffer is the vector's memory: nothing was copied.
        // SAFETY: the address is of a buffer of this device's.
        assert_eq!(
            unsafe { session.place(lent.at(0)) }.cast_const(),
            values.as_ptr()
        );
        assert!(session.is_lent(lent.at(0)) && session.is_lent(lent.at(5)));
        // It is the pages the words lie in, the last of them whole, which
        // is what Metal's documentation asks.
        let objc = super::Library::open(Path::new(super::OBJC)).unwrap();
        // SAFETY: the runtime's functions of these names, with the types
        // its header gives; a buffer says how long it is.
        let length = unsafe {
            let register = std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*const std::ffi::c_char) -> Sel,
            >(objc.function("sel_registerName").unwrap());
            let ask = std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Id, Sel) -> usize>(
                objc.function("objc_msgSend").unwrap(),
            );
            ask(lent.at(0).buffer, register(c"length".as_ptr()))
        };
        assert_eq!(length, pages::whole_pages(4 * values.len()));
        assert!(length > 4 * values.len());
        assert_eq!(
            session.state.allocated, allocated,
            "it takes none of the GPU's memory"
        );
        assert_eq!(
            device.lent(),
            (lent_before + 1, bytes_before + bytes, now_before + 1)
        );
        // The GPU reads it where it lies: copied there to a buffer of the
        // GPU's own, which is fetched.
        assert!(!into.is_lent() && !session.is_lent(into.at(0)));
        session.copy(into.at(0), lent.at(0), values.len()).unwrap();
        let mut got = vec![0u32; values.len()];
        session.fetch(&into, 0, &mut got).unwrap();
        assert_eq!(got, values);
        session.copy(into.at(0), lent.at(1000), 24).unwrap();
        session.fetch(&into, 0, &mut got[..24]).unwrap();
        assert_eq!(got[..24], values[1000..1024]);
        assert_eq!(device.counts().1, sent_before, "nothing was sent");
        // Given back: no longer lent, and not kept for another launch.
        let spare = session.state.spare_bytes;
        let was = lent.at(0);
        session.release(lent);
        assert!(!session.is_lent(was));
        assert_eq!(session.state.spare_bytes, spare);
        assert_eq!(session.state.allocated, allocated);
        assert_eq!(
            device.lent(),
            (lent_before + 1, bytes_before + bytes, now_before)
        );
        session.release(into);
    }

    #[test]
    fn what_is_small_or_not_at_a_page_is_not_lent() {
        if !a_device_is_named() {
            return;
        }
        let values = lendable();
        let (least, page) = (pages::LARGE_BYTES / 4, pages::page_bytes() / 4);
        let device = super::device().unwrap();
        let mut session = device.session().unwrap();
        let before = device.lent();
        // SAFETY: the vector is not written or dropped until what was lent
        // of it has been given back.
        unsafe {
            // Under the least the host maps on its own.
            assert!(session.lend(values.as_ptr(), least - 1).is_none());
            assert!(session.lend(values.as_ptr(), 1).is_none());
            // Not at a page.
            assert!(session.lend(values.as_ptr().add(1), least).is_none());
            assert!(session.lend(values.as_ptr().add(page - 1), least).is_none());
            assert_eq!(device.lent(), before, "what is not lent is not counted");
            // The least, at a page, and the same a page further on.
            for from in [0, page] {
                let from = values.as_ptr().add(from);
                let lent = session.lend(from, least).expect("not lent");
                assert_eq!(session.place(lent.at(0)).cast_const(), from);
                session.release(lent);
            }
        }
        assert_eq!(
            device.lent(),
            (
                before.0 + 2,
                before.1 + 2 * pages::LARGE_BYTES as u64,
                before.2
            )
        );
        // Memory Metal makes no buffer of is not lent, and not counted.
        LENT_NONE.set(true);
        // SAFETY: as above.
        let none = unsafe { session.lend(values.as_ptr(), values.len()) };
        LENT_NONE.set(false);
        assert!(none.is_none());
        assert_eq!(device.lent().0, before.0 + 2);
        assert!(session.state.lent.is_empty() || device.lent().2 == before.2);
    }

    #[test]
    fn what_is_given_back_is_no_longer_metals() {
        if !a_device_is_named() {
            return;
        }
        // The runtime's weak references: one to an object is nothing once
        // the object is gone.
        let objc = super::Library::open(Path::new(super::OBJC)).unwrap();
        type Weak = unsafe extern "C" fn(*mut Id, Id) -> Id;
        type Load = unsafe extern "C" fn(*mut Id) -> Id;
        // SAFETY: the runtime's functions of these names, with the types
        // its header gives.
        let (init, load) = unsafe {
            (
                std::mem::transmute::<*mut c_void, Weak>(objc.function("objc_initWeak").unwrap()),
                std::mem::transmute::<*mut c_void, Load>(
                    objc.function("objc_loadWeakRetained").unwrap(),
                ),
            )
        };
        let device = super::device().unwrap();
        let values = lendable();
        let mut slots: Vec<Box<Id>> = Vec::new();
        for _ in 0..16 {
            let mut session = device.session().unwrap();
            let into = session.buffer(64).unwrap();
            // SAFETY: the vector is not written or dropped until the buffer
            // has been given back.
            let lent = unsafe { session.lend(values.as_ptr(), values.len()) }.expect("not lent");
            session.copy(into.at(0), lent.at(0), 64).unwrap();
            let mut slot: Box<Id> = Box::new(std::ptr::null_mut());
            // SAFETY: the slot is the weak reference's own, and stays where
            // it is; the buffer is an object.
            unsafe { init(&mut *slot, lent.at(0).buffer) };
            // SAFETY: the slot was made a weak reference above.
            let held = unsafe { load(&mut *slot) };
            assert!(!held.is_null(), "a buffer that is lent is Metal's");
            // SAFETY: what `load` gave was retained for this.
            unsafe { (device.runtime.release)(held) };
            session.release(lent);
            // And one lent to be written, the same.
            let (at, home, _) = writable(WRITTEN);
            // SAFETY: the memory is the home's, which the buffer keeps.
            let Ok(made) = (unsafe { session.lend_to_write(at, WRITTEN, home) }) else {
                panic!("not lent to be written");
            };
            session.copy(made.at(0), into.at(0), 64).unwrap();
            let mut written: Box<Id> = Box::new(std::ptr::null_mut());
            // SAFETY: as above.
            unsafe { init(&mut *written, made.at(0).buffer) };
            session.release(made);
            session.release(into);
            slots.push(slot);
            slots.push(written);
        }
        // Each thread's pool was emptied when it gave the GPU up.
        for slot in &mut slots {
            // SAFETY: as above.
            let held = unsafe { load(&mut **slot) };
            assert!(held.is_null(), "a buffer given back is still Metal's");
        }
    }

    #[test]
    fn what_was_lent_is_given_back_once_what_reads_it_has_run() {
        if !a_device_is_named() {
            return;
        }
        let (values, others) = (lendable(), lendable());
        let device = super::device().unwrap();
        let mut session = device.session().unwrap();
        session.wait().unwrap();
        let (one, other) = (session.buffer(64).unwrap(), session.buffer(64).unwrap());
        session.send(&one, 0, &[5; 64]).unwrap();
        // SAFETY: neither vector is written or dropped until what was lent
        // of it has been given back.
        let (lent, unread) = unsafe {
            (
                session.lend(values.as_ptr(), values.len()).unwrap(),
                session.lend(others.as_ptr(), others.len()).unwrap(),
            )
        };
        // A copy that reads neither: what was lent is given back without
        // waiting for it.
        session.copy(other.at(0), one.at(0), 64).unwrap();
        assert!(pending(&session));
        session.release(unread);
        assert!(pending(&session), "waited for what does not read it");
        // A copy that reads it is waited for.
        session.copy(one.at(0), lent.at(8), 64).unwrap();
        assert!(session
            .state
            .commands
            .borrow()
            .busy
            .contains(&(lent.at(0).buffer as usize)));
        session.release(lent);
        assert!(
            !pending(&session),
            "given back with a copy still to read it"
        );
        let mut got = [0u32; 64];
        session.fetch(&one, 0, &mut got).unwrap();
        assert_eq!(got, values[8..72]);
        session.fetch(&other, 0, &mut got).unwrap();
        assert_eq!(got, [5; 64]);
        session.release(one);
        session.release(other);
    }

    #[test]
    fn nothing_is_written_through_the_gpu_to_what_was_lent() {
        if !a_device_is_named() {
            return;
        }
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        let values = lendable();
        let as_they_were = values.clone();
        // The kernel of the pack that writes the fewest words, and fewer
        // than were lent.
        let kernel = pack
            .device_scales
            .values()
            .min_by_key(|kernel| kernel.sizes[0])
            .expect("the pack scales");
        assert!(kernel.sizes[0] <= values.len());
        let device = super::device().unwrap();
        let mut session = device.session().unwrap();
        let own = session.buffer(64).unwrap();
        let read: Vec<_> = kernel.sizes[1..]
            .iter()
            .map(|&words| session.buffer(words).unwrap())
            .collect();
        // SAFETY: the vector is not written or dropped until the buffer has
        // been given back.
        let lent = unsafe { session.lend(values.as_ptr(), values.len()) }.expect("not lent");
        let mut addresses = vec![lent.at(0)];
        addresses.extend(read.iter().map(|buffer| buffer.at(0)));
        let refused = |what: &str, write: &mut dyn FnMut()| {
            let write = std::panic::AssertUnwindSafe(write);
            assert!(std::panic::catch_unwind(write).is_err(), "{what}");
        };
        refused("a copy to it", &mut || {
            let _ = session.copy(lent.at(0), own.at(0), 8);
        });
        refused("a copy into the middle of it", &mut || {
            let _ = session.copy(lent.at(4096), own.at(0), 8);
        });
        refused("a fill", &mut || {
            let _ = session.fill(lent.at(8), 7, 4);
        });
        refused("a send", &mut || {
            let _ = session.send(&lent, 0, &[1, 2, 3]);
        });
        refused("a launch that writes it", &mut || {
            let _ = session.launch(kernel, &addresses);
        });
        // What reads it is not refused.
        session.copy(own.at(0), lent.at(0), 8).unwrap();
        let mut got = [0u32; 8];
        session.fetch(&own, 0, &mut got).unwrap();
        assert_eq!(got, values[..8]);
        session.fetch(&lent, 16, &mut got).unwrap();
        assert_eq!(got, values[16..24]);
        session.release(lent);
        session.release(own);
        for buffer in read {
            session.release(buffer);
        }
        drop(session);
        assert_eq!(values, as_they_were);
    }

    /// Memory for kernels to write, with what owns it: a vector of zeros
    /// that the host's allocator mapped on its own, and a count of how many
    /// times it has been freed.
    struct Owned {
        values: Vec<u32>,
        freed: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Drop for Owned {
        fn drop(&mut self) {
            self.freed.fetch_add(1, Ordering::SeqCst);
        }
    }

    type Freed = Arc<std::sync::atomic::AtomicUsize>;

    /// `words` zeros to be written, where they are, what owns them, and
    /// the count of their being freed.
    fn writable(words: usize) -> (*mut u32, super::Home, Freed) {
        let freed = Freed::default();
        let mut owned = Owned {
            values: vec![0u32; words],
            freed: Arc::clone(&freed),
        };
        let at = owned.values.as_mut_ptr();
        (at, Box::new(owned), freed)
    }

    /// The words of a column's size and a little more.
    const WRITTEN: usize = 2 * pages::LARGE_BYTES / 4 + 1000;

    /// What kernels write to memory lent to be written is in the host's
    /// memory, with nothing fetched; sealed, the buffer is written no more;
    /// given back, it frees what owned the memory, once.
    #[test]
    fn what_is_written_to_memory_lent_for_it_is_the_hosts_and_is_freed_after_the_buffer() {
        if !a_device_is_named() {
            return;
        }
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        let values = lendable();
        assert_eq!(values.len(), WRITTEN);
        let bytes = 4 * WRITTEN as u64;
        // The kernel of the pack that writes the fewest words.
        let kernel = pack
            .device_scales
            .values()
            .min_by_key(|kernel| kernel.sizes[0])
            .expect("the pack scales");
        let wrote = kernel.sizes[0];
        assert!(wrote <= WRITTEN / 2);
        let device = super::device().unwrap();
        let mut session = device.session().unwrap();
        let (lent_before, written_before) = (device.lent(), device.written());
        let from = session.buffer(WRITTEN).unwrap();
        session.send(&from, 0, &values).unwrap();
        let own = session.buffer(wrote).unwrap();
        let read: Vec<_> = kernel.sizes[1..]
            .iter()
            .map(|&words| {
                let buffer = session.buffer(words).unwrap();
                session.send(&buffer, 0, &values[..words]).unwrap();
                buffer
            })
            .collect();
        let allocated = session.state.allocated;
        let (at, home, freed) = writable(WRITTEN);
        // SAFETY: the memory is the home's, and is read here only after the
        // kernels that write it have been waited for.
        let made = unsafe { session.lend_to_write(at, WRITTEN, home) };
        let Ok(made) = made else {
            panic!("not lent to be written");
        };
        assert!(made.is_lent() && made.words() == WRITTEN);
        // The buffer is that memory, it takes none of the GPU's, and it is
        // counted: as written, and among what is not given back.
        // SAFETY: the address is of a buffer of this device's.
        assert_eq!(unsafe { session.place(made.at(0)) }, at);
        assert_eq!(session.state.allocated, allocated);
        assert_eq!(
            device.written(),
            (written_before.0 + 1, written_before.1 + bytes)
        );
        assert_eq!(
            device.lent(),
            (lent_before.0, lent_before.1, lent_before.2 + 1)
        );
        // It is written through the GPU, as a lent buffer is not: by a
        // copy, by a kernel, in the middle of it, and by a fill.
        assert!(!session.is_lent(made.at(0)));
        let middle = WRITTEN / 2;
        session.copy(made.at(0), from.at(0), middle).unwrap();
        let mut addresses = vec![made.at(middle)];
        addresses.extend(read.iter().map(|buffer| buffer.at(0)));
        session.launch(kernel, &addresses).unwrap();
        // The same launch into a buffer of the GPU's own, to compare.
        addresses[0] = own.at(0);
        session.launch(kernel, &addresses).unwrap();
        session.fill(made.at(WRITTEN - 8), 7, 8).unwrap();
        let mut scaled = vec![0u32; wrote];
        session.fetch(&own, 0, &mut scaled).unwrap();
        assert!(scaled.iter().any(|value| *value != 0));
        // The host reads what was written where it lies, once the kernels
        // have run: nothing is fetched for it.
        session
            .copy(made.at(middle + wrote), from.at(0), 64)
            .unwrap();
        assert!(pending(&session));
        let fetched = device.counts().2;
        session.settle(&made).unwrap();
        assert!(!pending(&session), "the host read under a kernel");
        // SAFETY: the memory is the home's, which the buffer keeps, and
        // every kernel that writes it has run.
        let host = unsafe { std::slice::from_raw_parts(at.cast_const(), WRITTEN) };
        assert_eq!(host[..middle], values[..middle]);
        assert_eq!(host[middle..middle + wrote], scaled[..]);
        assert_eq!(host[middle + wrote..middle + wrote + 64], values[..64]);
        assert_eq!(host[WRITTEN - 8..], [7; 8]);
        assert_eq!(device.counts().2, fetched, "nothing was fetched");
        // Waiting for a buffer nothing touches waits for nothing.
        session.copy(own.at(0), from.at(0), 8).unwrap();
        session.settle(&made).unwrap();
        assert!(pending(&session), "waited for what does not touch it");
        // Sealed: read, and written no more.
        session.seal(&made);
        assert!(session.is_lent(made.at(0)) && session.is_lent(made.at(middle)));
        let refused = |what: &str, write: &mut dyn FnMut()| {
            let write = std::panic::AssertUnwindSafe(write);
            assert!(std::panic::catch_unwind(write).is_err(), "{what}");
        };
        refused("a copy to it", &mut || {
            let _ = session.copy(made.at(0), from.at(0), 8);
        });
        refused("a fill", &mut || {
            let _ = session.fill(made.at(8), 9, 4);
        });
        refused("a send", &mut || {
            let _ = session.send(&made, 0, &[1, 2, 3]);
        });
        addresses[0] = made.at(0);
        refused("a launch that writes it", &mut || {
            let _ = session.launch(kernel, &addresses);
        });
        session.copy(own.at(0), made.at(middle), wrote).unwrap();
        let mut got = vec![0u32; wrote];
        session.fetch(&own, 0, &mut got).unwrap();
        assert_eq!(got, scaled);
        // A buffer of the GPU's own is not sealed by being asked.
        session.seal(&own);
        assert!(!session.is_lent(own.at(0)));
        // Given back with a copy still to read it: waited for, then no
        // longer lent, and then what owned the memory is freed, once.
        session.copy(own.at(0), made.at(0), 8).unwrap();
        assert!(pending(&session));
        assert_eq!(freed.load(Ordering::SeqCst), 0);
        let was = made.at(0);
        session.release(made);
        assert!(
            !pending(&session),
            "given back with a copy still to read it"
        );
        assert!(!session.is_lent(was));
        assert_eq!(freed.load(Ordering::SeqCst), 1);
        assert_eq!(session.state.allocated, allocated);
        assert_eq!(device.lent(), lent_before);
        assert_eq!(
            device.written(),
            (written_before.0 + 1, written_before.1 + bytes)
        );
        session.release(from);
        session.release(own);
        for buffer in read {
            session.release(buffer);
        }
    }

    /// Memory Metal does not take to be written comes back with what owns
    /// it, unfreed and uncounted: too little, at no page, or refused.
    #[test]
    fn memory_that_is_not_lent_to_be_written_comes_back_with_its_owner() {
        if !a_device_is_named() {
            return;
        }
        let (least, page) = (pages::LARGE_BYTES / 4, pages::page_bytes() / 4);
        let device = super::device().unwrap();
        let mut session = device.session().unwrap();
        let before = (device.lent(), device.written());
        let (at, mut home, freed) = writable(WRITTEN);
        // SAFETY: the memory is the home's; nothing is launched on it.
        unsafe {
            for (from, words) in [(0, least - 1), (0, 1), (1, least), (page - 1, least)] {
                home = match session.lend_to_write(at.add(from), words, home) {
                    Err(home) => home,
                    Ok(_) => panic!("{words} words {from} words from a page were lent"),
                };
            }
            LENT_NONE.set(true);
            let none = session.lend_to_write(at, WRITTEN, home);
            LENT_NONE.set(false);
            home = match none {
                Err(home) => home,
                Ok(_) => panic!("lent, where Metal made no buffer"),
            };
        }
        assert_eq!((device.lent(), device.written()), before);
        assert_eq!(freed.load(Ordering::SeqCst), 0);
        // It is what was given.
        let owned = home.downcast::<Owned>().expect("the owner that was given");
        assert_eq!(owned.values.as_ptr(), at.cast_const());
        // The least, at a page, is lent.
        let (at, home, freed) = writable(least);
        // SAFETY: as above.
        let Ok(made) = (unsafe { session.lend_to_write(at, least, home) }) else {
            panic!("the least was not lent");
        };
        session.release(made);
        assert_eq!(freed.load(Ordering::SeqCst), 1);
        assert_eq!(device.lent().2, before.0 .2);
    }

    /// What owns a buffer's memory can be taken from it: the buffer given
    /// back then frees nothing, and the memory is its taker's. Given to
    /// the buffer again, it is freed after it. And a buffer that is
    /// dropped, and not given back, leaves its memory: Metal may write it
    /// still.
    #[test]
    fn what_owns_a_buffers_memory_is_freed_by_whoever_has_it_last() {
        // A buffer that is no memory of the GPU's, dropped: nothing freed.
        let (_, home, freed) = writable(16);
        let nowhere = Address {
            buffer: std::ptr::null_mut(),
            offset: 0,
        };
        let mut buffer = super::Buffer {
            address: nowhere,
            words: 16,
            lent: true,
            home: Some(std::mem::ManuallyDrop::new(home)),
        };
        // Taken once, and then there is none.
        let home = buffer.take_home().expect("the buffer had it");
        assert!(buffer.take_home().is_none());
        buffer.give_home(home);
        {
            let _gone = buffer;
        }
        assert_eq!(freed.load(Ordering::SeqCst), 0, "freed under Metal");
        if !a_device_is_named() {
            return;
        }
        let device = super::device().unwrap();
        let mut session = device.session().unwrap();
        let now = device.lent().2;
        let (at, home, freed) = writable(WRITTEN);
        // SAFETY: the memory is the home's, kept here until the buffer has
        // been given back.
        let Ok(mut made) = (unsafe { session.lend_to_write(at, WRITTEN, home) }) else {
            panic!("not lent to be written");
        };
        session.fill(made.at(0), 3, WRITTEN).unwrap();
        let home = made.take_home().expect("the buffer had it");
        session.release(made);
        assert_eq!(device.lent().2, now);
        assert_eq!(
            freed.load(Ordering::SeqCst),
            0,
            "freed with its taker alive"
        );
        let owned = home.downcast::<Owned>().expect("the owner that was given");
        assert!(owned.values.iter().all(|value| *value == 3));
        drop(owned);
        assert_eq!(freed.load(Ordering::SeqCst), 1);
        // Given to the buffer again, it goes with it.
        let (at, home, freed) = writable(WRITTEN);
        // SAFETY: as above.
        let Ok(mut made) = (unsafe { session.lend_to_write(at, WRITTEN, home) }) else {
            panic!("not lent to be written");
        };
        let home = made.take_home().expect("the buffer had it");
        made.give_home(home);
        assert_eq!(freed.load(Ordering::SeqCst), 0);
        session.release(made);
        assert_eq!(freed.load(Ordering::SeqCst), 1);
        assert_eq!(device.lent().2, now);
    }

    #[test]
    fn memory_freed_before_it_is_given_back_is_refused() {
        if !a_device_is_named() {
            return;
        }
        let device = super::device().unwrap();
        // Another thread may map the same pages the moment they are free,
        // so one try in several is enough: with nothing looked at, none
        // would be refused.
        let mut refused = 0;
        for _ in 0..8 {
            let values = lendable();
            let mut session = device.session().unwrap();
            // SAFETY: the vector is dropped with its buffer not given back,
            // which is what is refused; nothing reads the buffer after.
            let lent = unsafe { session.lend(values.as_ptr(), values.len()) }.expect("not lent");
            drop(values);
            let give_back = std::panic::AssertUnwindSafe(|| session.release(lent));
            refused += usize::from(std::panic::catch_unwind(give_back).is_err());
        }
        assert!(
            refused > 0,
            "memory that was freed was given back as the host's"
        );
    }

    #[test]
    fn a_thread_that_holds_the_gpu_does_not_take_it_again() {
        if !a_device_is_named() {
            return;
        }
        let device = super::device().unwrap();
        let session = device.session().unwrap();
        let again = std::panic::catch_unwind(|| device.session().map(drop));
        assert!(again.is_err(), "it would wait for itself");
        drop(session);
        // Given up, it is taken again.
        drop(device.session().unwrap());
        drop(device.session().unwrap());
    }

    #[test]
    fn a_copy_on_the_gpu_is_between_stretches_apart() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device().is_none() {
            eprintln!("no device is named: not run");
            return;
        }
        const WORDS: usize = 24;
        let mut session = super::device().unwrap().session().unwrap();
        let buffer = session.buffer(WORDS).unwrap();
        let values: Vec<u32> = (0..WORDS as u32).map(|at| 0x0100_0000 | at).collect();
        session.send(&buffer, 0, &values).unwrap();
        // The second eight words over the last eight: apart, and copied.
        session.copy(buffer.at(16), buffer.at(8), 8).unwrap();
        let mut got = vec![0u32; WORDS];
        session.fetch(&buffer, 0, &mut got).unwrap();
        assert_eq!(got[..16], values[..16]);
        assert_eq!(got[16..], values[8..16]);
        // Eight words over eight that begin four on, and the other way
        // round: refused before Metal is asked.
        for (to, from) in [(0, 4), (4, 0), (8, 8)] {
            let copy = std::panic::AssertUnwindSafe(|| {
                let _ = session.copy(buffer.at(to), buffer.at(from), 8);
            });
            assert!(std::panic::catch_unwind(copy).is_err(), "{to} from {from}");
        }
        session.fetch(&buffer, 0, &mut got).unwrap();
        assert_eq!(got[..16], values[..16]);
        // A fill is the host's, after the copy before it.
        session.copy(buffer.at(0), buffer.at(8), 8).unwrap();
        session.fill(buffer.at(4), 7, 2).unwrap();
        session.fetch(&buffer, 0, &mut got).unwrap();
        assert_eq!(got[..4], values[8..12]);
        assert_eq!(got[4..6], [7, 7]);
        assert_eq!(got[6..8], values[14..16]);
        session.release(buffer);
    }

    /// What this loader holds is counted, and kept under a limit: asked for
    /// more it gives none, and says how much it holds.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says.
    #[test]
    fn memory_is_counted_and_none_is_given_past_the_limit() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device().is_none() {
            eprintln!("no device is named: not run");
            return;
        }
        // Of a size no other test's buffers are, so that none is handed
        // back from those a launch gave up.
        const WORDS: usize = (1 << 12) + 56;
        let mut session = super::device().unwrap().session().unwrap();
        let before = session.state.allocated;
        let first = session.buffer(WORDS).unwrap();
        assert_eq!(session.state.allocated, before + 4 * WORDS);
        assert_eq!((first.words(), first.bytes()), (WORDS, 4 * WORDS));
        // Room for that one and not for another like it: none is given,
        // and nothing is counted. With room for one more, one is given.
        // Asked of the loader's own taking of memory, and not of a buffer:
        // a buffer that is refused moves columns out to make room, and
        // the tests beside this one have columns there.
        let held = session.state.allocated;
        LIMIT_AT.set(Some(held + 4 * WORDS - 4));
        let refused = session.take(4 * WORDS);
        LIMIT_AT.set(Some(held + 4 * WORDS));
        let given = session.take(4 * WORDS);
        LIMIT_AT.set(None);
        assert!(refused.is_none(), "memory was given past the limit");
        assert_eq!(
            session.state.allocated,
            held + 4 * WORDS,
            "what was refused was counted, or what was given was not"
        );
        let second = super::Buffer {
            address: Address {
                buffer: given.expect("memory was not given up to the limit"),
                offset: 0,
            },
            words: WORDS,
            lent: false,
            home: None,
        };
        session.release(second);
        // Given back, it is kept for the next of its size and still held;
        // and that next is the same memory, not more.
        let held = session.state.allocated;
        session.release(first);
        assert_eq!(session.state.allocated, held);
        let again = session.buffer(WORDS).unwrap();
        assert_eq!(session.state.allocated, held);
        session.release(again);
        // And what no launch is using is no longer counted once it is
        // freed.
        let spare = session.state.spare_bytes;
        assert!(spare >= 8 * WORDS);
        session.free_spare().unwrap();
        assert_eq!(session.state.allocated, held - spare);
        assert_eq!(session.state.spare_bytes, 0);
    }

    /// A kernel is launched as so many threads in a group, and a pipeline
    /// says how many of its kernel a GPU starts together: a kernel that
    /// asks for more is refused when it is loaded.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says.
    #[test]
    fn a_kernel_of_more_threads_than_its_pipeline_starts_is_refused() {
        crate::backend::TinygradBackend::use_test_kernels();
        let pack = crate::backend::TinygradBackend::kernels().unwrap();
        if pack.device().is_none() {
            eprintln!("no device is named: not run");
            return;
        }
        // A kernel of the pack's, made again so that it is not yet loaded.
        let (_, known) = pack.device_scales.iter().next().expect("the pack scales");
        let again = || {
            Kernel::new(
                known.name(),
                &known.images,
                known.image,
                known.global.map(|size| size as u32),
                known.local.map(|size| size as u32),
                known.sizes.clone(),
            )
            .unwrap()
        };
        let threads: usize = known.local.iter().product();
        assert!(threads > 1, "the kernel is launched a thread at a time");
        // Made before the device is taken, and so dropped after it is
        // given up, whatever fails below: a kernel that was loaded gives
        // its pipeline back through the device.
        let (fewer, enough) = (again(), again());
        let mut session = super::device().unwrap().session().unwrap();
        let buffers: Vec<_> = known
            .sizes
            .iter()
            .map(|&words| session.buffer(words).unwrap())
            .collect();
        let addresses: Vec<Address> = buffers.iter().map(|buffer| buffer.at(0)).collect();
        // The values a kernel reads are whatever is there: a product of
        // any words is words.
        THREADS_AT.set(Some(threads - 1));
        let refused = session.launch(&fewer, &addresses);
        THREADS_AT.set(None);
        let refused = refused.expect_err("launched as more threads than the pipeline starts");
        assert!(
            refused.contains(&format!("{threads} threads in a group"))
                && refused.contains(&format!("starts {} of it together", threads - 1)),
            "{refused}"
        );
        // And with what its pipeline does say, it is launched.
        THREADS_AT.set(Some(threads));
        let launched = session.launch(&enough, &addresses);
        THREADS_AT.set(None);
        launched.unwrap();
        session.wait().unwrap();
        for buffer in buffers {
            session.release(buffer);
        }
    }
}
