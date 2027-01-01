//! A CUDA card, for the kernels tinygrad wrote for one.
//!
//! This is the whole of what the prover needs of a card: open the driver,
//! make a context, load a kernel's image, hold memory, copy to it and from
//! it, and launch. The driver is NVIDIA's own library, `libcuda.so.1`, which
//! a machine with a card has. It is opened through the system's loader when
//! a pack for CUDA is opened, and its functions are declared here by hand: a
//! crate for them would be a new dependency for two dozen lines. The prover
//! needs no CUDA toolkit and no compiler: a pack holds each kernel as the
//! PTX that tinygrad had NVRTC make of it, and the driver compiles that for
//! the card it finds.
//!
//! **Nothing here knows what a column is.** A kernel's inputs are sent, it
//! is launched, and what it wrote is fetched or left where it is: a launch
//! at a time, one thread at a time. The columns that stay on the card are
//! `resident.rs`'s, which keeps its list of them in what is kept here of
//! the card, and is asked to move one out when the card has no memory left
//! to give.
//!
//! **A kernel's image is code**, as a C pack's source is: loading it runs it
//! on the card with the prover's rights there.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::loader::Library;
use super::resident;
use super::traffic::{self, For};

/// The driver's library, by the name the system's loader finds it under.
const DRIVER: &str = "libcuda.so.1";

/// The most memory of the card that buffers no launch is using may hold: a
/// launch's buffers are kept for the next launch of the same sizes, and
/// freed when they are more than this.
const SPARE_BYTES: usize = 1 << 30;
/// What is left of a card's free memory for everything that is not a
/// column: the buffers of a launch, those kept for the next launch, and a
/// tree's hashes on their way to the host.
const MARGIN_BYTES: usize = 2 << 30;

type Status = c_int;
type Context = *mut c_void;
type Module = *mut c_void;
type Function = *mut c_void;
/// An address in the card's memory, as the driver gives and takes it.
type Raw = u64;

/// What tinygrad calls the device this loader is for, which is what a pack's
/// manifest and [`super::DEVICE_VARIABLE`] name it by.
pub(super) const NAME: &str = super::CUDA;
/// The directory of this device's pack, beside the CPU's.
pub(super) const DIRECTORY: &str = "cuda";
/// What this device's kernels are in a pack, as its manifest says it.
pub(super) const LANGUAGE: &str = "PTX";
/// Whether memory of the host's is lent to this device: a card's memory is
/// its own.
pub(super) const LENDS: bool = false;
/// Whether a machine may have several of this device, each named by its
/// number after a colon, as tinygrad names them: `CUDA:1` is the second
/// card.
pub(super) const NUMBERED: bool = true;

/// Whether `words` values of the host's memory are enough to be lent:
/// none is, to a card.
pub(super) const fn lends(_words: usize) -> bool {
    false
}
/// The file of a pack that holds them, one after another, as Python writes
/// it: the manifest names it too.
pub(super) const IMAGE_FILE: &str = "kernels.ptx";

/// What a pack's kernels were compiled for, as its manifest's `arch` says
/// it: for a card a compute capability, `sm_86` for 8.6.
pub(super) struct Arch(u32);

impl Arch {
    /// What `arch` names. `pack` is where the pack is, for the words of a
    /// refusal. A card's kernels are in no version of a language that a
    /// pack names: one that says `language_version` is another device's.
    pub(super) fn of(
        arch: Option<&str>,
        language_version: Option<&str>,
        pack: &Path,
    ) -> Result<Self, String> {
        if let Some(version) = language_version {
            return Err(format!(
                "{} says its kernels are {version} of a language, which a card's pack does not \
                 say",
                pack.display()
            ));
        }
        arch.and_then(|arch| arch.strip_prefix("sm_"))
            .and_then(|number| number.parse::<u32>().ok())
            .map(Self)
            .ok_or_else(|| {
                format!(
                    "{} does not say what card its kernels were compiled for",
                    pack.display()
                )
            })
    }
}

/// A place in the device's memory: a word of a [`Buffer`], or of a column
/// that stays there. What it is made of is the loader's own: on a card it is
/// the card's number for the place. Nothing outside the loader does
/// arithmetic on one but through [`Address::further`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Address(Raw);

impl Address {
    /// No place: what stands where an address is written before it is used.
    pub(super) const NONE: Self = Self(0);

    /// The place `words` words further on, which must be within the memory
    /// this one is in, or at its end.
    pub(super) const fn further(self, words: usize) -> Self {
        Self(self.0 + 4 * words as u64)
    }

    /// Whether `words` words from here and as many from `other` have a word
    /// in common.
    const fn overlaps(self, other: Self, words: usize) -> bool {
        let bytes = 4 * words as u64;
        !(self.0 + bytes <= other.0 || other.0 + bytes <= self.0)
    }
}

#[cfg(test)]
thread_local! {
    /// For a test: the bytes of columns above which the card says it has
    /// no memory to give this thread.
    pub(super) static FULL_AT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The driver's launch: a function, how many groups of threads along three
/// axes and how many threads in a group, the shared memory of a group, a
/// stream, and the kernel's arguments two ways, of which the first is used.
type Launch = unsafe extern "C" fn(
    Function,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> Status;

/// The driver's functions, each with the name it has in the library and the
/// type the driver's header declares it with.
macro_rules! driver {
    ($($field:ident: $name:literal, $type:ty;)*) => {
        struct Driver {
            $($field: $type,)*
            // Dropped last: the functions above are the library's.
            _library: Library,
        }

        impl Driver {
            fn open() -> Result<Self, String> {
                let library = Library::named(DRIVER).map_err(|why| {
                    format!(
                        "{why}. The kernels for CUDA need NVIDIA's driver, which has that library"
                    )
                })?;
                Ok(Self {
                    // SAFETY, for each: the address is of the driver's
                    // function of this name, whose type is the one given
                    // beside the name.
                    $($field: unsafe {
                        std::mem::transmute::<*mut c_void, $type>(library.function($name)?)
                    },)*
                    _library: library,
                })
            }
        }
    };
}

driver! {
    init: "cuInit", unsafe extern "C" fn(c_uint) -> Status;
    device_get: "cuDeviceGet", unsafe extern "C" fn(*mut c_int, c_int) -> Status;
    device_get_count: "cuDeviceGetCount", unsafe extern "C" fn(*mut c_int) -> Status;
    device_get_name: "cuDeviceGetName", unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Status;
    device_compute_capability: "cuDeviceComputeCapability", unsafe extern "C" fn(*mut c_int, *mut c_int, c_int) -> Status;
    ctx_create: "cuCtxCreate_v2", unsafe extern "C" fn(*mut Context, c_uint, c_int) -> Status;
    ctx_set_current: "cuCtxSetCurrent", unsafe extern "C" fn(Context) -> Status;
    ctx_synchronize: "cuCtxSynchronize", unsafe extern "C" fn() -> Status;
    module_load_data: "cuModuleLoadData", unsafe extern "C" fn(*mut Module, *const c_void) -> Status;
    module_get_function: "cuModuleGetFunction", unsafe extern "C" fn(*mut Function, Module, *const c_char) -> Status;
    module_unload: "cuModuleUnload", unsafe extern "C" fn(Module) -> Status;
    mem_alloc: "cuMemAlloc_v2", unsafe extern "C" fn(*mut Raw, usize) -> Status;
    mem_free: "cuMemFree_v2", unsafe extern "C" fn(Raw) -> Status;
    mem_get_info: "cuMemGetInfo_v2", unsafe extern "C" fn(*mut usize, *mut usize) -> Status;
    memcpy_to: "cuMemcpyHtoD_v2", unsafe extern "C" fn(Raw, *const c_void, usize) -> Status;
    memcpy_from: "cuMemcpyDtoH_v2", unsafe extern "C" fn(*mut c_void, Raw, usize) -> Status;
    memcpy_within: "cuMemcpyDtoD_v2", unsafe extern "C" fn(Raw, Raw, usize) -> Status;
    memset: "cuMemsetD32_v2", unsafe extern "C" fn(Raw, c_uint, usize) -> Status;
    launch_kernel: "cuLaunchKernel", Launch;
    get_error_string: "cuGetErrorString", unsafe extern "C" fn(Status, *mut *const c_char) -> Status;
}

impl Driver {
    /// `status` as a result, with the driver's words for what went wrong.
    fn check(&self, status: Status, doing: &str) -> Result<(), String> {
        if status == 0 {
            return Ok(());
        }
        let mut text: *const c_char = std::ptr::null();
        // SAFETY: the driver writes the address of a string of its own, good
        // for as long as the library is open, or leaves it null.
        let said = unsafe {
            (self.get_error_string)(status, &mut text);
            if text.is_null() {
                "an error it has no words for".into()
            } else {
                CStr::from_ptr(text).to_string_lossy().into_owned()
            }
        };
        Err(format!("CUDA, {doing}: {said} (status {status})"))
    }
}

/// What is kept of the card between launches.
struct State {
    /// Buffers no launch is using, by their size in bytes.
    spare: BTreeMap<usize, Vec<Address>>,
    spare_bytes: usize,
    /// Values that are the same for every launch, sent once and kept for as
    /// long as the process runs: by what they are and how many words.
    constants: BTreeMap<(&'static str, usize), Address>,
    /// The columns that stay on the card: `resident.rs`'s.
    columns: resident::Registry,
}

/// A card with a context of the prover's on it.
pub(super) struct Device {
    driver: &'static Driver,
    context: super::Shared<Context>,
    /// Which of the machine's cards this is, as the driver numbers them.
    number: usize,
    name: String,
    /// The card's compute capability, as the compiler names it: 86 for 8.6.
    capability: u32,
    state: Mutex<State>,
    /// What went wrong in a launch whose caller could not be told.
    failure: Mutex<Option<String>>,
    /// Buffers whose owners were dropped, with the column each was, if it
    /// was one: given back by the next thread to take the card. An owner
    /// may be dropped by a thread that holds the card, and so cannot take
    /// it to give its buffer back.
    dropped: Mutex<Vec<(Buffer, Option<u64>)>>,
    launches: AtomicU64,
    sent: AtomicU64,
    fetched: AtomicU64,
    /// Nanoseconds in the driver's copies to the card, and in its copies
    /// from it: a copy from the card waits for the kernels launched before
    /// it, so their running is in the second.
    sending: AtomicU64,
    fetching: AtomicU64,
}

// SAFETY: a context may be used from any thread that has made it current,
// which every [`Session`] does first, and the driver's functions may be
// called from any thread. What is not the driver's is behind mutexes.
unsafe impl Send for Device {}
// SAFETY: as above.
unsafe impl Sync for Device {}

/// What a process's columns may take of a card that has `free` bytes free
/// and is shared by `sharers` processes, this one among them: its part of
/// what is free, less the margin, which each process needs for itself.
fn room(free: usize, sharers: usize) -> usize {
    (free / sharers.max(1)).saturating_sub(MARGIN_BYTES)
}

static DRIVER_STARTED: OnceLock<Result<Driver, String>> = OnceLock::new();
static DEVICE: OnceLock<Result<Device, String>> = OnceLock::new();

/// The driver, opened and started the first time it is asked for.
fn driver() -> Result<&'static Driver, String> {
    DRIVER_STARTED
        .get_or_init(|| {
            let driver = Driver::open()?;
            // SAFETY: the driver's own first call, which takes flags that
            // are none.
            let status = unsafe { (driver.init)(0) };
            driver.check(status, "starting the driver")?;
            Ok(driver)
        })
        .as_ref()
        .map_err(|why| why.clone())
}

/// How many cards the driver has for this process.
pub(super) fn count() -> Result<usize, String> {
    let driver = driver()?;
    let mut cards: c_int = 0;
    // SAFETY: the driver writes a count to the place it is given.
    let status = unsafe { (driver.device_get_count)(&mut cards) };
    driver.check(status, "asking how many cards there are")?;
    Ok(cards.max(0) as usize)
}

/// This process's card, with the context the process uses it through: the
/// one [`device_on`] opened, and the machine's first where none was. It is
/// kept until the process ends.
pub(super) fn device() -> Result<&'static Device, String> {
    DEVICE
        .get_or_init(|| Device::open(0))
        .as_ref()
        .map_err(|why| why.clone())
}

/// The card of this `number`, as this process's card: opened the first time
/// one is asked for.
///
/// Refused: a number the machine has no card for, with how many it has; and
/// a second card, for a process that has one open. A process has one card.
pub(super) fn device_on(number: usize) -> Result<&'static Device, String> {
    // Asked before anything is opened: a number refused is not then what
    // this process is left with for a card.
    let cards = count()?;
    if number >= cards {
        return Err(format!(
            "{NAME}:{number}: the driver has {cards} {} for this process, numbered from 0",
            if cards == 1 { "card" } else { "cards" }
        ));
    }
    let device = DEVICE
        .get_or_init(|| Device::open(number))
        .as_ref()
        .map_err(|why| why.clone())?;
    if device.number != number {
        return Err(format!(
            "{NAME}:{number}: this process has {NAME}:{} open, and a process has one card",
            device.number
        ));
    }
    Ok(device)
}

impl Device {
    fn open(number: usize) -> Result<Self, String> {
        let driver = driver()?;
        let (mut card, mut context): (c_int, Context) = (0, std::ptr::null_mut());
        let (mut major, mut minor): (c_int, c_int) = (0, 0);
        let mut name = [0 as c_char; 128];
        // SAFETY: each call is given places of the types the driver's header
        // says it writes, which outlive the call; the name's place is given
        // with its length, and the driver ends what it writes with a zero.
        let name = unsafe {
            driver.check(
                (driver.device_get)(&mut card, number as c_int),
                "finding the card",
            )?;
            driver.check(
                (driver.device_compute_capability)(&mut major, &mut minor, card),
                "asking the card what it is",
            )?;
            driver.check(
                (driver.device_get_name)(name.as_mut_ptr(), name.len() as c_int - 1, card),
                "asking the card its name",
            )?;
            driver.check(
                (driver.ctx_create)(&mut context, 0, card),
                "making a context on the card",
            )?;
            CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned()
        };
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: the driver writes two sizes to the places it is given.
        let status = unsafe { (driver.mem_get_info)(&mut free, &mut total) };
        driver.check(status, "asking the card how much memory it has free")?;
        Ok(Self {
            driver,
            context: super::Shared(context),
            number,
            name,
            capability: (major * 10 + minor) as u32,
            state: Mutex::new(State {
                spare: BTreeMap::new(),
                spare_bytes: 0,
                constants: BTreeMap::new(),
                columns: resident::Registry::new(room(free, crate::handout::sharers()?))?,
            }),
            failure: Mutex::new(None),
            dropped: Mutex::new(Vec::new()),
            launches: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            fetched: AtomicU64::new(0),
            sending: AtomicU64::new(0),
            fetching: AtomicU64::new(0),
        })
    }

    /// The card's name, as its driver gives it.
    pub(super) fn name(&self) -> &str {
        &self.name
    }

    /// Which of the machine's cards it is, as the driver numbers them.
    pub(super) fn number(&self) -> usize {
        self.number
    }

    /// Whether this card loads kernels compiled for `arch`: a card loads
    /// what was compiled for its own compute capability or an older one.
    /// `pack` is where the pack is, for the words of a refusal.
    pub(super) fn loads(&self, arch: &Arch, pack: &Path) -> Result<(), String> {
        if self.capability < arch.0 {
            return Err(format!(
                "the kernels in {} were compiled for a card of compute capability {}, and \
                 this machine's {} is of {}: write the kernels again on this machine",
                pack.display(),
                arch.0,
                self.name,
                self.capability
            ));
        }
        Ok(())
    }

    /// How many kernels have been launched on the card by this process, and
    /// how many bytes it has sent to the card and fetched from it.
    pub(super) fn counts(&self) -> (u64, u64, u64) {
        (
            self.launches.load(Ordering::Relaxed),
            self.sent.load(Ordering::Relaxed),
            self.fetched.load(Ordering::Relaxed),
        )
    }

    /// How many times memory of the host's was lent to the card, its
    /// bytes, and how many the card has still: never, and none. A card's
    /// memory is its own.
    pub(super) fn lent(&self) -> (u64, u64, u64) {
        (0, 0, 0)
    }

    /// How many times memory of the host's was lent to the card to be
    /// written, and its bytes: never, and none.
    pub(super) fn written(&self) -> (u64, u64) {
        (0, 0)
    }

    /// How long this process has spent in copies to the card, and in copies
    /// from it, in seconds. A copy from the card waits for the kernels
    /// launched before it: their running is in the second.
    pub(super) fn seconds(&self) -> (f64, f64) {
        let of = |nanoseconds: &AtomicU64| nanoseconds.load(Ordering::Relaxed) as f64 * 1e-9;
        (of(&self.sending), of(&self.fetching))
    }

    /// The card to this thread alone, until what is returned is dropped.
    pub(super) fn session(&self) -> Result<Session<'_>, String> {
        self.session_for(For::Other)
    }

    /// The same, for a purpose: what the session copies to the device and
    /// from it is counted for it (`traffic.rs`).
    pub(super) fn session_for(&self, purpose: For) -> Result<Session<'_>, String> {
        let state = self.state.lock().unwrap_or_else(|held| held.into_inner());
        // SAFETY: the context is this device's, which lives as long as the
        // process.
        let status = unsafe { (self.driver.ctx_set_current)(self.context.get()) };
        self.driver
            .check(status, "making the context this thread's")?;
        let mut session = Session {
            device: self,
            state,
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
    /// next thread to take the card. `column` is the column of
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
    /// that on the card, through `chain`: with `last` false what is written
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
        // this one has run: the card does what it is asked in the order it
        // was asked, a copy after the launches before it.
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

/// What a run of launches keeps on the card between them: see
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

/// What owns memory of the host's that a buffer is, on a device whose
/// memory is the host's (`metal.rs`): a card's buffer never has one.
pub(super) type Home = Box<dyn std::any::Any + Send + Sync>;

/// Some of the card's memory: `words` values of 32 bits.
pub(super) struct Buffer {
    address: Address,
    words: usize,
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

    /// The bytes of the card's memory the buffer takes.
    pub(super) fn bytes(&self) -> usize {
        4 * self.words.max(1)
    }

    /// Whether the buffer is memory of the host's, lent: never, on a card.
    pub(super) const fn is_lent(&self) -> bool {
        false
    }

    /// Whether the buffer has what owns the host's memory that it is:
    /// never, on a card.
    pub(super) const fn has_home(&self) -> bool {
        false
    }

    /// What owns the host's memory the buffer is: nothing, on a card.
    pub(super) fn take_home(&mut self) -> Option<Home> {
        None
    }

    /// Gives the buffer what owns the memory it is: a card's buffer is
    /// never the host's memory, and is given none.
    pub(super) fn give_home(&mut self, _home: Home) {
        unreachable!("a card's buffer is not memory of the host's");
    }
}

/// The card, held by one thread.
pub(super) struct Session<'a> {
    device: &'a Device,
    state: MutexGuard<'a, State>,
    /// What the copies made through this are counted for.
    purpose: std::cell::Cell<For>,
}

impl Session<'_> {
    /// Says what the copies made from here on are counted for, and gives
    /// what they were counted for until now.
    pub(super) fn doing(&self, purpose: For) -> For {
        self.purpose.replace(purpose)
    }

    fn check(&self, status: Status, doing: &str) -> Result<(), String> {
        self.device.driver.check(status, doing)
    }

    /// Memory of the host's as memory of the device's, with nothing
    /// copied: a card has none to give, its memory being its own, and what
    /// a kernel is to read is sent. The loader of a device whose memory is
    /// the host's lends (`metal.rs`).
    ///
    /// # Safety
    ///
    /// Nothing is asked: nothing is read.
    pub(super) unsafe fn lend(&mut self, _from: *const u32, _words: usize) -> Option<Buffer> {
        None
    }

    /// Memory of the host's as memory of the device's for kernels to
    /// write: a card has none, and `home`, which owns the memory, is given
    /// back. What a card's kernels make is in the card's memory, and is
    /// fetched.
    ///
    /// # Safety
    ///
    /// Nothing is asked: nothing is written.
    pub(super) unsafe fn lend_to_write(
        &mut self,
        _into: *mut u32,
        _words: usize,
        home: Home,
    ) -> Result<Buffer, Home> {
        Err(home)
    }

    /// Says that what was to be written to a buffer of the host's memory
    /// has been launched: a card has no such buffer, and nothing is done.
    pub(super) fn seal(&mut self, _buffer: &Buffer) {}

    /// Waits for the kernels that write a buffer of the host's memory: a
    /// card has no such buffer, and a fetch from the card waits by itself.
    pub(super) fn settle(&self, _buffer: &Buffer) -> Result<(), String> {
        Ok(())
    }

    /// `words` values of the card's memory, with whatever a launch before
    /// left in them.
    pub(super) fn buffer(&mut self, words: usize) -> Result<Buffer, String> {
        // The driver gives no memory of no size, and a kernel may read none
        // of a buffer.
        let bytes = 4 * words.max(1);
        if let Some(address) = self
            .state
            .spare
            .get_mut(&bytes)
            .and_then(|spare| spare.pop())
        {
            self.state.spare_bytes -= bytes;
            return Ok(Buffer { address, words });
        }
        let mut address = Address::NONE;
        let mut status = self.take(&mut address, bytes);
        if status != 0 && self.state.spare_bytes > 0 {
            // The card may be full of what no launch is using.
            self.free_spare();
            status = self.take(&mut address, bytes);
        }
        // Or of columns: the one used longest ago is moved to the host, and
        // then the next, until there is room or none is left to move.
        while status != 0 && resident::move_one_out(self)? {
            self.free_spare();
            status = self.take(&mut address, bytes);
        }
        if status != 0 {
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: the driver writes two sizes to the places it is given.
            unsafe { (self.device.driver.mem_get_info)(&mut free, &mut total) };
            return Err(self.check(status, "taking memory of the card").unwrap_err()
                + &format!(": {bytes} bytes asked for, {free} free of {total}"));
        }
        Ok(Buffer { address, words })
    }

    /// Asks the driver for `bytes` of the card's memory, and gives its
    /// answer: zero, and the address written, or why not.
    fn take(&mut self, address: &mut Address, bytes: usize) -> Status {
        // A test may say that the card is out of memory for this thread
        // while its columns hold more than so many bytes: a card is not
        // filled to see what a full one does.
        #[cfg(test)]
        if FULL_AT
            .get()
            .is_some_and(|most| self.state.columns.held() + bytes > most)
        {
            /// The driver's own status for it.
            const OUT_OF_MEMORY: Status = 2;
            return OUT_OF_MEMORY;
        }
        // SAFETY: the driver writes an address to the place it is given.
        unsafe { (self.device.driver.mem_alloc)(&mut address.0, bytes) }
    }

    /// Where the card keeps the `words` values that `make` gives, which are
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

    /// Gives a buffer back, to be kept for a launch of the same size.
    pub(super) fn release(&mut self, buffer: Buffer) {
        let bytes = 4 * buffer.words.max(1);
        if self.state.spare_bytes + bytes > SPARE_BYTES {
            self.free_spare();
        }
        self.state
            .spare
            .entry(bytes)
            .or_default()
            .push(buffer.address);
        self.state.spare_bytes += bytes;
    }

    fn free_spare(&mut self) {
        if self.state.spare_bytes == 0 {
            return;
        }
        // A buffer given back may still be read or written by a kernel that
        // was launched and has not run: it is another launch's to use, in
        // its turn, and not the driver's to take away before then.
        // SAFETY: the context is this thread's.
        unsafe { (self.device.driver.ctx_synchronize)() };
        for (_, spare) in std::mem::take(&mut self.state.spare) {
            for address in spare {
                // SAFETY: the address is of memory this device took and
                // nothing holds.
                unsafe { (self.device.driver.mem_free)(address.0) };
            }
        }
        self.state.spare_bytes = 0;
    }

    /// The list of the columns that stay on the card.
    pub(super) fn columns(&mut self) -> &mut resident::Registry {
        &mut self.state.columns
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

    /// `words` values at `from` to the card's memory at `address`.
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
        let start = std::time::Instant::now();
        // SAFETY: the caller's.
        let status = unsafe { (self.device.driver.memcpy_to)(address.0, from.cast(), 4 * words) };
        self.device
            .sending
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.device
            .sent
            .fetch_add(4 * words as u64, Ordering::Relaxed);
        traffic::sent(self.purpose.get(), 4 * words as u64);
        self.check(status, "sending values to the card")
    }

    /// The buffer's values from its word `at` on, into `values`, once every
    /// kernel launched has run.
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

    /// `words` values of the card's memory at `address`, to `into`, once
    /// every kernel launched has run.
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
        // SAFETY: the caller's.
        let status = unsafe { (self.device.driver.memcpy_from)(into.cast(), address.0, 4 * words) };
        self.device
            .fetching
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.device
            .fetched
            .fetch_add(4 * words as u64, Ordering::Relaxed);
        traffic::fetched(self.purpose.get(), 4 * words as u64);
        self.check(status, "fetching values from the card")
    }

    /// `words` values of the card's memory at `from`, to its memory at
    /// `to`, in their turn among the kernels launched: nothing leaves the
    /// card.
    ///
    /// Both must be of memory of this device's with as many words, and the
    /// two stretches must not overlap.
    pub(super) fn copy(&self, to: Address, from: Address, words: usize) -> Result<(), String> {
        if words == 0 {
            return Ok(());
        }
        assert!(!to.overlaps(from, words));
        // SAFETY: the caller's: both stretches are this device's.
        let status = unsafe { (self.device.driver.memcpy_within)(to.0, from.0, 4 * words) };
        self.check(status, "copying values on the card")
    }

    /// `words` values of the card's memory from `address` on each made
    /// `value`, in their turn among the kernels launched: one value at
    /// every row, with nothing sent.
    ///
    /// The address must be of memory of this device's with as many words.
    pub(super) fn fill(&self, address: Address, value: u32, words: usize) -> Result<(), String> {
        if words == 0 {
            return Ok(());
        }
        // SAFETY: the caller's: the stretch is this device's.
        let status = unsafe { (self.device.driver.memset)(address.0, value, words) };
        self.check(status, "filling values on the card")
    }

    /// Launches `kernel` on the card's memory at `addresses`: where it
    /// writes, and then what it reads, in the order its function takes
    /// them. It does not wait for the kernel: a fetch does.
    ///
    /// Each address must be of memory of this device's that has the words
    /// the kernel's manifest gives for it, and the first must overlap none
    /// of the others.
    pub(super) fn launch(&mut self, kernel: &Kernel, addresses: &[Address]) -> Result<(), String> {
        assert_eq!(addresses.len(), kernel.sizes.len());
        assert!(addresses[1..].iter().all(|&read| read != addresses[0]));
        let function = self.loaded(kernel)?;
        let mut arguments: Vec<Raw> = addresses.iter().map(|address| address.0).collect();
        let mut places: Vec<*mut c_void> = arguments
            .iter_mut()
            .map(|argument| std::ptr::from_mut(argument).cast())
            .collect();
        let [gx, gy, gz] = kernel.global;
        let [lx, ly, lz] = kernel.local;
        // SAFETY: the function is of a module loaded on this device and
        // takes as many addresses as the manifest gave it buffers, which
        // `places` points at one by one, for the length of the call: the
        // driver copies them before it returns.
        let status = unsafe {
            (self.device.driver.launch_kernel)(
                function,
                gx,
                gy,
                gz,
                lx,
                ly,
                lz,
                0,
                std::ptr::null_mut(),
                places.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.device.launches.fetch_add(1, Ordering::Relaxed);
        self.check(status, &format!("launching {}", kernel.name()))
    }

    /// Waits until every kernel launched has run.
    pub(super) fn wait(&self) -> Result<(), String> {
        // SAFETY: the context is this thread's.
        let status = unsafe { (self.device.driver.ctx_synchronize)() };
        self.check(status, "waiting for the card")
    }

    /// The kernel's function on the card, its image loaded the first time.
    fn loaded(&self, kernel: &Kernel) -> Result<Function, String> {
        let loaded = kernel.loaded.get_or_init(|| {
            let image = &kernel.images[kernel.image.0..kernel.image.0 + kernel.image.1];
            let (mut module, mut function): (Module, Function) =
                (std::ptr::null_mut(), std::ptr::null_mut());
            // SAFETY: the image ends with a zero byte, which `Kernel::new`
            // saw to, and the name is a C string; both outlive the calls.
            // Loading an image compiles it for the card and runs nothing.
            unsafe {
                self.check(
                    (self.device.driver.module_load_data)(&mut module, image.as_ptr().cast()),
                    &format!("loading {}", kernel.name()),
                )?;
                self.check(
                    (self.device.driver.module_get_function)(
                        &mut function,
                        module,
                        kernel.function.as_ptr(),
                    ),
                    &format!("finding {} in its image", kernel.name()),
                )?;
            }
            Ok(Loaded { module, function })
        });
        match loaded {
            Ok(loaded) => Ok(loaded.function),
            Err(why) => Err(why.clone()),
        }
    }
}

struct Loaded {
    module: Module,
    function: Function,
}

/// One kernel of a pack for a card.
pub(super) struct Kernel {
    function: CString,
    /// The pack's file of images, and where this kernel's is in it.
    images: Arc<Vec<u8>>,
    image: (usize, usize),
    global: [c_uint; 3],
    local: [c_uint; 3],
    /// The words of each buffer the function takes, in its own order: what
    /// it writes, and then what it reads.
    sizes: Vec<usize>,
    loaded: OnceLock<Result<Loaded, String>>,
}

// SAFETY: a module and its function are the context's, and are used only by
// a thread that holds the device's session.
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
        if image.1 < 2 || end.is_none_or(|end| end > images.len()) {
            return Err(format!(
                "{function}: its image is not inside the pack's file"
            ));
        }
        let bytes = &images[image.0..image.0 + image.1];
        // The driver reads an image up to its first zero byte.
        if bytes[image.1 - 1] != 0 || bytes[..image.1 - 1].contains(&0) {
            return Err(format!(
                "{function}: its image is not text that ends with a zero byte"
            ));
        }
        // What a card can be asked to start: the driver refuses more, and
        // these say so before a proof has begun.
        let threads: u64 = local.iter().map(|&size| u64::from(size)).product();
        let right = global.iter().chain(&local).all(|&size| size >= 1)
            && threads <= 1024
            && global[1] <= 65535
            && global[2] <= 65535;
        if !right {
            return Err(format!(
                "{function}: a card does not launch {global:?} groups of {local:?} threads"
            ));
        }
        Ok(Self {
            function: CString::new(function)
                .map_err(|_| format!("{function:?} has a zero byte in it"))?,
            images: Arc::clone(images),
            image,
            global,
            local,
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
            // SAFETY: the module was loaded on this device once and is
            // unloaded once; nothing launched is still running after the
            // wait, and nothing holds the function past the kernel.
            unsafe {
                let _ = session.wait();
                (session.device.driver.module_unload)(loaded.module);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Address;

    #[test]
    fn an_address_further_on_is_four_bytes_a_word() {
        let start = Address(0x1000);
        assert_eq!(start.further(0), start);
        assert_eq!(start.further(1), Address(0x1004));
        assert_eq!(start.further(3).further(5), start.further(8));
        assert_eq!(start.further(1 << 30), Address(0x1000 + (1u64 << 32)));
        assert_eq!(Address::NONE, Address(0));
    }

    #[test]
    fn stretches_overlap_when_they_share_a_word() {
        let start = Address(0x1000);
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
    }

    /// A card's columns may take what is free less the margin, and on a
    /// card that several processes share, each one's part of what is free
    /// less a margin of its own: together they leave each its margin.
    #[test]
    fn a_shared_cards_room_is_a_part_of_what_is_free_less_a_margin_each() {
        const GB: usize = 1 << 30;
        assert_eq!(super::MARGIN_BYTES, 2 * GB);
        assert_eq!(super::room(10 * GB, 1), 8 * GB);
        assert_eq!(super::room(10 * GB, 2), 3 * GB);
        assert_eq!(super::room(10 * GB, 3), 10 * GB / 3 - 2 * GB);
        assert_eq!(super::room(48 * GB, 4), 10 * GB);
        for sharers in 1..=8 {
            let each = super::room(48 * GB, sharers);
            assert!(sharers * (each + super::MARGIN_BYTES) <= 48 * GB);
        }
        // Where a part is less than the margin there is no room, and
        // every column is moved out as soon as it is made.
        assert_eq!(super::room(10 * GB, 5), 0);
        assert_eq!(super::room(GB, 1), 0);
        assert_eq!(super::room(0, 3), 0);
    }

    /// A copy on the card is of one stretch to another that shares no word
    /// with it: the driver does not say what an overlapping one leaves.
    ///
    /// Run with a device named, as `tests/kernels_device.rs` says. Without
    /// one there is no card.
    #[test]
    fn a_copy_on_the_card_is_between_stretches_apart() {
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
        // round: refused before the driver is asked.
        for (to, from) in [(0, 4), (4, 0), (8, 8)] {
            let copy = std::panic::AssertUnwindSafe(|| {
                let _ = session.copy(buffer.at(to), buffer.at(from), 8);
            });
            assert!(std::panic::catch_unwind(copy).is_err(), "{to} from {from}");
        }
        session.fetch(&buffer, 0, &mut got).unwrap();
        assert_eq!(got[..16], values[..16]);
        session.release(buffer);
    }
}
