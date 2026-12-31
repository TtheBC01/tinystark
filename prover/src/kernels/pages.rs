//! The host's large allocations as mappings of their own.
//!
//! Apple's Metal runs a kernel on memory the host already has, if that memory
//! is a whole number of pages, page-aligned, and was mapped rather than given
//! by `malloc`. A column in host memory is a vector, and a vector's memory is
//! the global allocator's. So on a Mac the prover has an allocator of its
//! own: an allocation of [`LARGE_BYTES`] and more is a mapping of its own,
//! and everything smaller is the system's, as it was
//! (`docs/METAL_ONE_MEMORY.md`, step 5.3).
//!
//! - **It is the global allocator on a Mac with an Apple chip, in a prover
//!   built with the tinygrad backend**, and nowhere else: every program that
//!   links that prover has it. On other systems this file is built and
//!   tested, and is not installed.
//! - **A mapping is never used twice.** What is given back is unmapped, and
//!   the next is new, so it is zeroed by the system and nothing of one
//!   allocation is seen by another.
//! - **Whether an allocation is a mapping is told by its size and
//!   alignment alone**, so giving back and growing need no table of what was
//!   given.
//!
//! Three functions of the C library, declared by hand as the loader's are.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The least allocation that is a mapping of its own: a column of 2^16
/// values, four bytes each.
pub const LARGE_BYTES: usize = 1 << 18;

extern "C" {
    fn mmap(
        address: *mut c_void,
        bytes: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, bytes: usize) -> c_int;
    #[cfg_attr(
        not(any(test, all(target_os = "macos", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    fn msync(address: *mut c_void, bytes: usize, flags: c_int) -> c_int;
    fn getpagesize() -> c_int;
}

/// Read and write.
const PROT_READ_WRITE: c_int = 1 | 2;
/// The mapping is this process's own.
const MAP_PRIVATE: c_int = 2;
/// The mapping is of no file: zeroed memory.
#[cfg(target_os = "macos")]
const MAP_ANONYMOUS: c_int = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANONYMOUS: c_int = 0x20;
/// For `msync`: do not wait for anything to be written.
#[cfg_attr(
    not(any(test, all(target_os = "macos", target_arch = "aarch64"))),
    allow(dead_code)
)]
const MS_ASYNC: c_int = 1;
/// What `mmap` returns when it maps nothing.
const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

/// The system's page, in bytes: 16 kB on an Apple chip.
pub fn page_bytes() -> usize {
    static PAGE: AtomicUsize = AtomicUsize::new(0);
    match PAGE.load(Ordering::Relaxed) {
        0 => {
            // SAFETY: the function takes nothing and reads a constant of the
            // system's.
            let page = unsafe { getpagesize() } as usize;
            PAGE.store(page, Ordering::Relaxed);
            page
        }
        page => page,
    }
}

/// Whether the system has `bytes` from `address`, which is at a page, mapped
/// for this process: it is asked, and nothing is read or changed.
///
/// For the loader that lends memory, which is a Mac's, and for the tests.
#[cfg_attr(
    not(any(test, all(target_os = "macos", target_arch = "aarch64"))),
    allow(dead_code)
)]
pub fn is_mapped(address: *const u8, bytes: usize) -> bool {
    // SAFETY: asking the system to write pages back, without waiting,
    // changes nothing; it refuses pages that are not mapped.
    unsafe { msync(address.cast_mut().cast(), bytes, MS_ASYNC) == 0 }
}

/// `bytes` as a whole number of pages: a mapping's length.
pub fn whole_pages(bytes: usize) -> usize {
    let page = page_bytes();
    bytes.div_ceil(page) * page
}

/// Whether an allocation of this size and alignment is a mapping of its own.
/// What is aligned to more than a page is the system's: a mapping starts at
/// a page and no further.
pub fn is_a_mapping(bytes: usize, align: usize) -> bool {
    bytes >= LARGE_BYTES && align <= page_bytes()
}

/// What an allocator has mapped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mapped {
    /// Mappings made, ever.
    pub made: u64,
    /// Their bytes, whole pages.
    pub made_bytes: u64,
    /// Allocations that grew into a new mapping, their values copied.
    pub moved: u64,
    /// The bytes copied for them.
    pub moved_bytes: u64,
    /// Mappings held now.
    pub held: u64,
    /// Their bytes.
    pub held_bytes: u64,
    /// The most bytes held at once.
    pub most_bytes: u64,
}

/// The allocator: mappings for what is large, and for the rest another
/// allocator, which is the system's outside a test.
pub struct Pages<Small = System> {
    small: Small,
    made: AtomicU64,
    made_bytes: AtomicU64,
    moved: AtomicU64,
    moved_bytes: AtomicU64,
    held: AtomicU64,
    held_bytes: AtomicU64,
    most_bytes: AtomicU64,
}

impl Pages {
    pub const fn new() -> Self {
        Self::over(System)
    }
}

impl<Small> Pages<Small> {
    /// The allocator with `small` for what is not a mapping.
    pub const fn over(small: Small) -> Self {
        Self {
            small,
            made: AtomicU64::new(0),
            made_bytes: AtomicU64::new(0),
            moved: AtomicU64::new(0),
            moved_bytes: AtomicU64::new(0),
            held: AtomicU64::new(0),
            held_bytes: AtomicU64::new(0),
            most_bytes: AtomicU64::new(0),
        }
    }

    /// What this allocator has mapped.
    pub fn mapped(&self) -> Mapped {
        Mapped {
            made: self.made.load(Ordering::Relaxed),
            made_bytes: self.made_bytes.load(Ordering::Relaxed),
            moved: self.moved.load(Ordering::Relaxed),
            moved_bytes: self.moved_bytes.load(Ordering::Relaxed),
            held: self.held.load(Ordering::Relaxed),
            held_bytes: self.held_bytes.load(Ordering::Relaxed),
            most_bytes: self.most_bytes.load(Ordering::Relaxed),
        }
    }

    /// A new mapping of `bytes`, a whole number of pages: zeroed, or null if
    /// the system has none.
    unsafe fn map(&self, bytes: usize) -> *mut u8 {
        // SAFETY: a mapping of no file at an address the system chooses
        // touches no memory that is anyone's.
        let address = unsafe {
            mmap(
                std::ptr::null_mut(),
                bytes,
                PROT_READ_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if address == MAP_FAILED {
            return std::ptr::null_mut();
        }
        self.made.fetch_add(1, Ordering::Relaxed);
        self.made_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        self.held.fetch_add(1, Ordering::Relaxed);
        let held = self.held_bytes.fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
        self.most_bytes.fetch_max(held, Ordering::Relaxed);
        address.cast()
    }

    /// Give `bytes` at `address` back to the system: a whole mapping, or the
    /// pages at the end of one.
    ///
    /// # Safety
    ///
    /// The pages are this allocator's and nothing uses them.
    unsafe fn unmap(&self, address: *mut u8, bytes: usize) {
        // SAFETY: the caller's.
        unsafe { munmap(address.cast(), bytes) };
        self.held_bytes.fetch_sub(bytes as u64, Ordering::Relaxed);
    }
}

impl Default for Pages {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: a block is either a mapping of its own, of at least the bytes asked
// and aligned to a page, or the other allocator's; which it is depends on the
// layout alone, so a block goes back where it came from. Nothing unwinds.
unsafe impl<Small: GlobalAlloc> GlobalAlloc for Pages<Small> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if is_a_mapping(layout.size(), layout.align()) {
            // SAFETY: nothing is asked of the caller.
            unsafe { self.map(whole_pages(layout.size())) }
        } else {
            // SAFETY: the caller's layout, passed on.
            unsafe { self.small.alloc(layout) }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if is_a_mapping(layout.size(), layout.align()) {
            // A new mapping is zeroed by the system, and none is used twice.
            // SAFETY: nothing is asked of the caller.
            unsafe { self.map(whole_pages(layout.size())) }
        } else {
            // SAFETY: the caller's layout, passed on.
            unsafe { self.small.alloc_zeroed(layout) }
        }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        if is_a_mapping(layout.size(), layout.align()) {
            // SAFETY: a block of this layout is a mapping of these pages,
            // and the caller is done with it.
            unsafe { self.unmap(pointer, whole_pages(layout.size())) };
            self.held.fetch_sub(1, Ordering::Relaxed);
        } else {
            // SAFETY: a block of this layout is the other allocator's.
            unsafe { self.small.dealloc(pointer, layout) }
        }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, bytes: usize) -> *mut u8 {
        let align = layout.align();
        let was = is_a_mapping(layout.size(), align);
        let will_be = is_a_mapping(bytes, align);
        if !was && !will_be {
            // SAFETY: the other allocator's block, and the caller's layout.
            return unsafe { self.small.realloc(pointer, layout, bytes) };
        }
        if was && will_be {
            let (old, new) = (whole_pages(layout.size()), whole_pages(bytes));
            if new <= old {
                // It fits the mapping it has. The pages past its end go back.
                if new < old {
                    // SAFETY: the pages from `new` on are the end of this
                    // block's mapping, and the block is `bytes` long now.
                    unsafe { self.unmap(pointer.add(new), old - new) };
                }
                return pointer;
            }
        }
        // To a new place, of the other kind or with more pages.
        // SAFETY: the caller says `bytes` is a size this alignment allows.
        let new = unsafe { Layout::from_size_align_unchecked(bytes, align) };
        // SAFETY: as `alloc`.
        let to = unsafe { self.alloc(new) };
        if !to.is_null() {
            // SAFETY: both blocks are at least this long and are apart: one
            // is new. The old block is the caller's to give back.
            unsafe {
                std::ptr::copy_nonoverlapping(pointer, to, layout.size().min(bytes));
                self.dealloc(pointer, layout);
            }
            if was && will_be {
                self.moved.fetch_add(1, Ordering::Relaxed);
                self.moved_bytes
                    .fetch_add(layout.size() as u64, Ordering::Relaxed);
            }
        }
        to
    }
}

/// The prover's allocator: the process's own on a Mac, and nothing's
/// elsewhere.
#[cfg_attr(all(target_os = "macos", target_arch = "aarch64"), global_allocator)]
static HOST: Pages = Pages::new();

/// What this process's large allocations have mapped: nothing where the
/// allocator is not installed.
pub fn host_mapped() -> Mapped {
    HOST.mapped()
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn mprotect(address: *mut c_void, bytes: usize, protection: c_int) -> c_int;
        fn sysconf(name: c_int) -> isize;
    }

    /// The name `sysconf` knows the page's size by.
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: c_int = 29;
    #[cfg(not(target_os = "macos"))]
    const SC_PAGESIZE: c_int = 30;

    /// An allocator for what is small, in a test: each block ends where a
    /// page that may not be touched begins, so that a copy past a block's
    /// end stops the test where it is, on any system.
    struct Fenced;

    // SAFETY: a block is the end of a mapping of its own, of the bytes asked
    // and aligned as asked, and is given back as that mapping. Nothing
    // unwinds.
    unsafe impl GlobalAlloc for Fenced {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let (page, whole) = (page_bytes(), whole_pages(layout.size()));
            // SAFETY: a new mapping, and its last page made untouchable.
            unsafe {
                let base = mmap(
                    std::ptr::null_mut(),
                    whole + page,
                    PROT_READ_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                );
                if base == MAP_FAILED || mprotect(base.add(whole), page, 0) != 0 {
                    return std::ptr::null_mut();
                }
                let start = (whole - layout.size()) / layout.align() * layout.align();
                base.cast::<u8>().add(start)
            }
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            let page = page_bytes();
            // A block starts in its mapping's first page.
            let base = (pointer as usize / page * page) as *mut c_void;
            // SAFETY: the mapping `alloc` made for this block.
            unsafe { munmap(base, whole_pages(layout.size()) + page) };
        }
    }

    fn layout(bytes: usize, align: usize) -> Layout {
        Layout::from_size_align(bytes, align).unwrap()
    }

    /// The bytes of a block, to read and to write.
    unsafe fn bytes<'a>(pointer: *mut u8, count: usize) -> &'a mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(pointer, count) }
    }

    /// A value for each place, so that a block copied short or from the
    /// wrong place shows.
    fn fill(block: &mut [u8]) {
        for (at, byte) in block.iter_mut().enumerate() {
            *byte = (at * 7 + at / 251 + 1) as u8;
        }
    }

    fn filled(block: &[u8]) -> bool {
        block
            .iter()
            .enumerate()
            .all(|(at, byte)| *byte == (at * 7 + at / 251 + 1) as u8)
    }

    #[test]
    fn a_page_is_the_systems_and_a_length_is_whole_pages() {
        let page = page_bytes();
        assert!(page.is_power_of_two() && page >= 4096);
        // SAFETY: the function reads a constant of the system's.
        assert_eq!(page as isize, unsafe { sysconf(SC_PAGESIZE) });
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        assert_eq!(page, 16384);
        assert_eq!(whole_pages(1), page);
        assert_eq!(whole_pages(page), page);
        assert_eq!(whole_pages(page + 1), 2 * page);
        assert_eq!(whole_pages(LARGE_BYTES), LARGE_BYTES);
        assert_eq!(whole_pages(LARGE_BYTES + 1), LARGE_BYTES + page);
    }

    #[test]
    fn what_is_large_is_a_mapping_and_the_rest_is_the_systems() {
        let page = page_bytes();
        assert_eq!(LARGE_BYTES, 4 << 16);
        assert!(is_a_mapping(LARGE_BYTES, 1));
        assert!(is_a_mapping(LARGE_BYTES, page));
        assert!(is_a_mapping(usize::MAX / 4, 64));
        assert!(!is_a_mapping(LARGE_BYTES - 1, 1));
        assert!(!is_a_mapping(0, 1));
        assert!(!is_a_mapping(LARGE_BYTES, 2 * page));

        let pages = Pages::new();
        assert_eq!(pages.mapped(), Mapped::default());
        // SAFETY: each block is given back with the layout it was asked with.
        unsafe {
            for small in [
                layout(LARGE_BYTES - 1, 1),
                layout(64, 64),
                layout(4 * LARGE_BYTES, 2 * page),
            ] {
                let block = pages.alloc(small);
                assert!(!block.is_null());
                assert_eq!(block as usize % small.align(), 0);
                bytes(block, small.size()).fill(1);
                pages.dealloc(block, small);
                let block = pages.alloc_zeroed(small);
                assert!(bytes(block, small.size()).iter().all(|byte| *byte == 0));
                pages.dealloc(block, small);
            }
        }
        assert_eq!(
            pages.mapped(),
            Mapped::default(),
            "none of those is a mapping"
        );
    }

    #[test]
    fn a_mapping_is_aligned_to_a_page_zeroed_and_counted_in_whole_pages() {
        let page = page_bytes();
        let pages = Pages::new();
        let asked = [
            layout(LARGE_BYTES, 4),
            layout(LARGE_BYTES + 1, 1),
            layout(3 * LARGE_BYTES + page - 1, 64),
            layout(LARGE_BYTES, page),
        ];
        let mut blocks = Vec::new();
        let mut total = 0;
        for (index, asked) in asked.iter().enumerate() {
            // SAFETY: a layout of more than no bytes.
            let block = unsafe {
                match index % 2 {
                    0 => pages.alloc(*asked),
                    _ => pages.alloc_zeroed(*asked),
                }
            };
            assert!(!block.is_null());
            assert_eq!(block as usize % page, 0, "a mapping starts at a page");
            let whole = whole_pages(asked.size());
            total += whole as u64;
            let mapped = pages.mapped();
            assert_eq!(
                (mapped.made, mapped.held),
                (index as u64 + 1, index as u64 + 1)
            );
            assert_eq!((mapped.made_bytes, mapped.held_bytes), (total, total));
            assert_eq!(mapped.most_bytes, total);
            // Every byte of every page is there, zeroed, and can be written.
            // SAFETY: the mapping is `whole` bytes.
            let all = unsafe { bytes(block, whole) };
            assert!(all.iter().all(|byte| *byte == 0));
            fill(all);
            blocks.push((block, *asked));
        }
        for (block, asked) in &blocks {
            // SAFETY: as above; no block has been given back.
            assert!(filled(unsafe { bytes(*block, whole_pages(asked.size())) }));
        }
        let mut held = total;
        for (index, (block, asked)) in blocks.into_iter().enumerate() {
            // SAFETY: the block's own layout, and nothing reads it after.
            unsafe { pages.dealloc(block, asked) };
            held -= whole_pages(asked.size()) as u64;
            let mapped = pages.mapped();
            assert_eq!(mapped.held, 3 - index as u64);
            assert_eq!(mapped.held_bytes, held);
            assert_eq!((mapped.made, mapped.made_bytes), (4, total));
            assert_eq!(mapped.most_bytes, total, "the most held is not forgotten");
        }
        assert_eq!(pages.mapped().moved, 0);
        // Nor is it lowered by a smaller mapping made after.
        let last = layout(LARGE_BYTES, 4);
        // SAFETY: the block is given back with its layout.
        unsafe {
            let block = pages.alloc(last);
            assert_eq!(pages.mapped().most_bytes, total);
            pages.dealloc(block, last);
        }
    }

    #[test]
    fn what_is_given_back_is_unmapped() {
        let pages = Pages::new();
        let asked = layout(8 * LARGE_BYTES + 5, 4);
        let whole = whole_pages(asked.size());
        // Another thread may map the same pages the moment they are free, so
        // one try in several is enough: with nothing unmapped, none would be.
        let mut unmapped = 0;
        for _ in 0..8 {
            // SAFETY: the block is given back with its layout and is not
            // touched after.
            unsafe {
                let block = pages.alloc(asked);
                assert!(!block.is_null());
                assert!(is_mapped(block, whole));
                pages.dealloc(block, asked);
                unmapped += usize::from(!is_mapped(block, whole));
            }
        }
        assert!(unmapped > 0, "a block given back is still mapped");
        assert_eq!(pages.mapped().held_bytes, 0);
    }

    #[test]
    fn it_grows_and_shrinks_with_its_values_kept() {
        let page = page_bytes();
        let pages = Pages::new();
        let align = 4;
        // SAFETY: each block is grown or given back with the layout it has.
        unsafe {
            // The system's, growing as the system's: no mapping.
            let mut size = 1000;
            let mut block = pages.alloc(layout(size, align));
            fill(bytes(block, size));
            block = pages.realloc(block, layout(size, align), 5000);
            assert!(filled(bytes(block, size)));
            size = 5000;
            fill(bytes(block, size));
            assert_eq!(pages.mapped(), Mapped::default());

            // Into a mapping.
            block = pages.realloc(block, layout(size, align), LARGE_BYTES + 100);
            assert_eq!(block as usize % page, 0);
            assert!(filled(bytes(block, size)));
            size = LARGE_BYTES + 100;
            let mapped = pages.mapped();
            assert_eq!((mapped.made, mapped.held, mapped.moved), (1, 1, 0));
            assert_eq!(mapped.held_bytes as usize, LARGE_BYTES + page);
            fill(bytes(block, size));

            // Within the pages it has: where it is.
            let same = pages.realloc(block, layout(size, align), LARGE_BYTES + page);
            assert_eq!(same, block);
            assert!(filled(bytes(block, size)));
            size = LARGE_BYTES + page;
            fill(bytes(block, size));
            assert_eq!(pages.mapped(), mapped);

            // To more pages: a new mapping, the old one given back.
            block = pages.realloc(block, layout(size, align), 4 * LARGE_BYTES);
            assert!(filled(bytes(block, size)));
            size = 4 * LARGE_BYTES;
            fill(bytes(block, size));
            let mapped = pages.mapped();
            assert_eq!((mapped.made, mapped.held, mapped.moved), (2, 1, 1));
            assert_eq!(mapped.moved_bytes as usize, LARGE_BYTES + page);
            assert_eq!(mapped.held_bytes as usize, 4 * LARGE_BYTES);
            assert_eq!(mapped.most_bytes as usize, 5 * LARGE_BYTES + page);

            // To fewer pages: where it is, and the pages past it go back.
            let same = pages.realloc(block, layout(size, align), 2 * LARGE_BYTES - 3);
            assert_eq!(same, block);
            size = 2 * LARGE_BYTES - 3;
            assert!(filled(bytes(block, size)));
            let mapped = pages.mapped();
            assert_eq!((mapped.made, mapped.held, mapped.moved), (2, 1, 1));
            assert_eq!(mapped.held_bytes as usize, 2 * LARGE_BYTES);
            assert!(is_mapped(block, 2 * LARGE_BYTES));

            // Out of a mapping, to the system's.
            block = pages.realloc(block, layout(size, align), 3000);
            size = 3000;
            assert!(filled(bytes(block, size)));
            let mapped = pages.mapped();
            assert_eq!((mapped.made, mapped.held, mapped.held_bytes), (2, 0, 0));
            assert_eq!(mapped.moved, 1, "a move is from a mapping to a mapping");
            assert_eq!(mapped.moved_bytes as usize, LARGE_BYTES + page);
            pages.dealloc(block, layout(size, align));
        }
    }

    #[test]
    fn a_block_that_grows_is_read_no_further_than_it_was() {
        let pages = Pages::new();
        let (short, long) = (layout(LARGE_BYTES, 4), layout(4 * LARGE_BYTES, 4));
        // SAFETY: each block is grown or given back with the layout it has.
        unsafe {
            // Made shorter where it is, the pages past the block are no
            // one's, and too few for what it grows into: a copy that read
            // past the block would stop there.
            let block = pages.alloc(layout(2 * LARGE_BYTES, 4));
            let block = pages.realloc(block, layout(2 * LARGE_BYTES, 4), short.size());
            fill(bytes(block, short.size()));
            let grown = pages.realloc(block, short, long.size());
            assert!(filled(bytes(grown, short.size())));
            assert!(bytes(grown, long.size())[short.size()..]
                .iter()
                .all(|byte| *byte == 0));
            pages.dealloc(grown, long);
        }
        assert_eq!(pages.mapped().held_bytes, 0);
    }

    #[test]
    fn a_block_that_changes_kind_is_copied_no_further_than_either_end() {
        let pages = Pages::over(Fenced);
        let (small, large, smaller) =
            (layout(5000, 4), layout(2 * LARGE_BYTES, 4), layout(3000, 4));
        // SAFETY: each block is grown or given back with the layout it has.
        unsafe {
            // Out of the other allocator into a mapping: read no further
            // than the block was, which ends at a page not to be touched.
            let block = pages.alloc(small);
            assert!(!block.is_null());
            fill(bytes(block, small.size()));
            let block = pages.realloc(block, small, large.size());
            assert!(filled(bytes(block, small.size())));
            assert_eq!(pages.mapped().held, 1);
            // Out of a mapping into the other allocator: written no further
            // than the block is now.
            fill(bytes(block, large.size()));
            let block = pages.realloc(block, large, smaller.size());
            assert!(!block.is_null());
            assert!(filled(bytes(block, smaller.size())));
            pages.dealloc(block, smaller);
        }
        let mapped = pages.mapped();
        assert_eq!((mapped.made, mapped.held, mapped.moved), (1, 0, 0));
    }

    #[test]
    fn the_pages_past_a_block_made_shorter_are_unmapped() {
        let pages = Pages::new();
        let long = layout(16 * LARGE_BYTES, 4);
        let short = 2 * LARGE_BYTES;
        let mut unmapped = 0;
        for _ in 0..8 {
            // SAFETY: the block is given back with the layout it has, and
            // the pages past it are not touched.
            unsafe {
                let block = pages.alloc(long);
                let same = pages.realloc(block, long, short);
                assert_eq!(same, block);
                assert!(is_mapped(block, short));
                unmapped += usize::from(!is_mapped(block.add(short), long.size() - short));
                pages.dealloc(block, layout(short, 4));
            }
        }
        assert!(
            unmapped > 0,
            "the pages past a shorter block are still mapped"
        );
        assert_eq!(pages.mapped().held_bytes, 0);
    }

    #[test]
    fn a_mapping_the_system_refuses_is_no_block() {
        let pages = Pages::new();
        let absurd = layout(1 << 60, 4);
        // SAFETY: a layout of more than no bytes; a null block is not used.
        unsafe {
            assert!(pages.alloc(absurd).is_null());
            assert!(pages.alloc_zeroed(absurd).is_null());
            assert_eq!(pages.mapped(), Mapped::default());

            // A block that cannot grow is still there, with its values.
            let asked = layout(LARGE_BYTES, 4);
            let block = pages.alloc(asked);
            fill(bytes(block, asked.size()));
            assert!(pages.realloc(block, asked, 1 << 60).is_null());
            assert!(filled(bytes(block, asked.size())));
            let mapped = pages.mapped();
            assert_eq!((mapped.made, mapped.held, mapped.moved), (1, 1, 0));
            pages.dealloc(block, asked);
        }
    }

    #[test]
    fn many_threads_map_and_give_back_at_once() {
        let pages = Pages::new();
        std::thread::scope(|scope| {
            for thread in 0..8usize {
                let pages = &pages;
                scope.spawn(move || {
                    for round in 0..50usize {
                        let asked = layout(LARGE_BYTES * (1 + (thread + round) % 3) + round, 4);
                        // SAFETY: the block is this thread's until it gives
                        // it back, with its layout.
                        unsafe {
                            let block = pages.alloc(asked);
                            assert!(!block.is_null());
                            let all = bytes(block, asked.size());
                            assert!(all.iter().all(|byte| *byte == 0));
                            all.fill(thread as u8 + 1);
                            assert!(all.iter().all(|byte| *byte == thread as u8 + 1));
                            pages.dealloc(block, asked);
                        }
                    }
                });
            }
        });
        let mapped = pages.mapped();
        assert_eq!((mapped.made, mapped.held, mapped.held_bytes), (400, 0, 0));
        assert!(mapped.most_bytes >= 3 * LARGE_BYTES as u64);
        assert!(mapped.most_bytes <= 8 * 4 * LARGE_BYTES as u64);
    }

    /// On a Mac the process's vectors are this allocator's: a column of the
    /// proof library's, of the least size a device takes, is pages Metal
    /// can wrap.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn on_a_mac_a_column_is_a_mapping_of_its_own() {
        use stwo::prover::backend::simd::column::BaseColumn;
        use stwo::prover::backend::Column;

        let before = host_mapped();
        let column = BaseColumn::zeros(1 << 16);
        let after = host_mapped();
        assert!(after.made > before.made);
        assert!(after.made_bytes >= before.made_bytes + LARGE_BYTES as u64);
        assert_eq!(column.data.as_ptr() as usize % page_bytes(), 0);
        assert!(column.to_cpu().iter().all(|value| value.0 == 0));

        let values: Vec<u32> = (0..1 << 16).collect();
        assert_eq!(values.as_ptr() as usize % page_bytes(), 0);
        assert!(values
            .iter()
            .enumerate()
            .all(|(at, value)| *value == at as u32));
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    #[test]
    fn off_a_mac_the_process_is_not_this_allocators() {
        let values: Vec<u32> = vec![0; 1 << 20];
        assert_eq!(values.len(), 1 << 20);
        assert_eq!(host_mapped(), Mapped::default());
    }
}
