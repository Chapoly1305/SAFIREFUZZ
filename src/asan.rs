//! Shadow-memory redzone sanitizer ("ASan for rehosted MCU firmware").
//!
//! Design (borrowed, not invented):
//! * shadow memory and report format follow AddressSanitizer (LLVM compiler-rt);
//! * every load/store the rewriter emits gets an inline check in front of it, the same way
//!   QASan / Valgrind Memcheck put a check helper on every guest access;
//! * heap redzones come from the firmware's *own* pool allocator, as in Frankenstein's pool
//!   sanitizer: alloc/free are hooked, the allocator's metadata is walked after every call and
//!   the shadow is rebuilt from it, so the memory layout is exactly the device's. Block headers
//!   and free memory are poisoned; an allocated block is accessible only up to the size the
//!   caller requested;
//! * memcpy/memset/memmove are intercepted at their entry (checked as one range, reported at
//!   the caller) and their bodies are not instrumented, like ASan's interceptors;
//! * `halt_on_error=0` behaviour is the default: a violation is recorded and execution goes on,
//!   so an early benign over-read does not hide a later overwrite; the run is reported as a crash
//!   when it ends.
//!
//! * report detail (wiki EMU-3074): every block allocated in the execution is recorded (sequence
//!   number, range, requested size, alloc/free caller = guest LR at the hook), and each report is
//!   followed by `==ASAN==   block:` / `freed:` lines for the nearest block and, for mem* and
//!   ldm/stm accesses, a `range:` line listing every region the access crosses. A block's range
//!   is its usable bytes (pool mode: returned pointer to the end of the allocator block, header
//!   excluded); a zero-size freed block contains its own start address.
//! * `NN_ASAN_ALLOC=replace` (wiki EMU-3076): alloc/free served from a sanitizer-owned arena in
//!   the firmware pool's own region, with redzones and a FIFO quarantine (LibAFL default frontend
//!   logic); reports `use-after-free` (region `quarantine`) and overflows into a `redzone`. In
//!   this mode a block's usable bytes are what the firmware's allocator would have given.
//! * free checks (wiki EMU-3075): freeing a pointer that is not a live block is reported as
//!   `double-free` (pointer of a block freed earlier in the execution) or `invalid-free`.
//!
//! Shadow granularity is 1:1 (one shadow byte per RAM byte), not ASan's 8:1: MCU RAM is small
//! (64 KB on nRF52832) and pool blocks are only 4-byte aligned, so an 8-byte granule could not
//! separate a block header from the first user bytes. Shadow value 0 = addressable, anything
//! else = poisoned with the kind below.
//!
//! Fast path (Thumb, in the rewritten-code area): address outside RAM -> ok; size <= 4 and the
//! shadow of the first and last byte are 0 -> ok. Everything else goes to `slow_check` in Rust,
//! which checks every byte. Not covered: the stack (no frame layout in a binary; firmware stack
//! protector stays the oracle), accesses with SP or PC as base register, VLDM/VSTM, intra-object
//! overflows of global structs.
#![allow(dead_code)]

use capstone::arch::arm::{ArmInsn, ArmOperandType, ArmShift};
use capstone::prelude::*;
use core::arch::asm;
use core::ptr;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

// ---- shadow kinds -------------------------------------------------------------------------
pub const K_OK: u8 = 0;
/// harness-declared soft region (e.g. RX buffer bytes past the declared frame length):
/// reported and fed back as coverage, but not a crash unless `NN_ASAN_SOFT_CRASH=1`
pub const K_SOFT: u8 = 0xf8;
/// harness-declared hard redzone (e.g. past the end of a fixed buffer)
pub const K_REDZONE: u8 = 0xf9;
/// allocator metadata: pool control block and every block header {size, next}
pub const K_HEADER: u8 = 0xfa;
/// free pool memory
pub const K_FREE: u8 = 0xfb;
/// bytes of an allocated block past the size the caller requested
pub const K_TAIL: u8 = 0xfc;
/// replace mode: freed block waiting in the quarantine
pub const K_QUAR: u8 = 0xfd;
/// report kinds that are not shadow values (report keys only)
const R_DOUBLE_FREE: u8 = 0xf0;
const R_INVALID_FREE: u8 = 0xf1;
const R_WDT: u8 = 0xf2;
/// mem* length larger than RAM, or running past the RAM end from inside RAM (wiki EMU-3508)
const R_WILD: u8 = 0xf4;

pub fn kind_name(k: u8) -> &'static str {
    match k {
        K_SOFT => "soft-redzone",
        K_REDZONE => "redzone",
        K_HEADER => "pool-header",
        K_FREE => "pool-free",
        K_TAIL => "pool-alloc-tail",
        K_QUAR => "quarantine",
        _ => "unknown",
    }
}

// ---- configuration (filled by the harness in `set_hooks`) ---------------------------------

/// One pool allocator family ("nrf_mem"-style first-fit pool). Offsets are into the pool
/// control block, which sits at the pool base. Blocks are `{u32 size incl. header, u32 next}`
/// followed by the user bytes.
#[derive(Clone, Copy, Debug)]
pub struct PoolAllocator {
    /// alloc(pool, n) entry: r0 = pool, r1 = requested size
    pub alloc_entry: u32,
    /// an instruction reached on every alloc return path with r0 = returned pointer
    pub alloc_exit: u32,
    /// free(pool, ptr) entry: r0 = pool, r1 = ptr
    pub free_entry: u32,
    /// an instruction reached on every free return path, after the list update
    pub free_exit: u32,
    /// offset of the pool size (bytes, incl. control block) in the control block
    pub size_off: u32,
    pub free_head_off: u32,
    pub alloc_head_off: u32,
    /// size of the control block; the first block starts here
    pub ctrl_size: u32,
}

pub struct Config {
    pub ram_base: u32,
    pub ram_size: u32,
    pub pools: Vec<PoolAllocator>,
    /// memcpy-like functions (dst, src, n) incl. memmove
    pub memcpy: Vec<u32>,
    /// memset-like functions (dst, value, n)
    pub memset: Vec<u32>,
    /// [start, end) code ranges that are never instrumented (allocator bodies, intercepted
    /// functions, harness trampolines)
    pub skip: Vec<(u32, u32)>,
}

static mut CFG: Option<Config> = None;

// ---- runtime state ------------------------------------------------------------------------
const SHADOW_SLACK: usize = 16;
const SHADOW_MAX: usize = 0x40000 + SHADOW_SLACK;
pub static mut SHADOW: [u8; SHADOW_MAX] = [0; SHADOW_MAX];
// shadow offsets written since the last reset: reset clears only [DIRTY_LO, DIRTY_HI)
static mut DIRTY_LO: usize = 0;
static mut DIRTY_HI: usize = SHADOW_MAX;

#[derive(Clone, Copy)]
struct Site {
    pc: u32,
    size: u32,
    write: bool,
    /// ldm/stm: the report gets a `range:` line
    multi: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ReportKey {
    pc: u32,
    kind: u8,
    write: bool,
}

/// runtime switch (`NN_ASAN=0` disables instrumentation entirely, for overhead baselines)
pub static mut ENABLED: bool = false;
static mut HALT: bool = false;
static mut VERBOSE: bool = false;
static mut SOFT_CRASH: bool = false;
/// `NN_ASAN_NOCOV=1`: no coverage feedback for violation sites (differential tests against an
/// uninstrumented run compare coverage hashes)
static mut NOCOV: bool = false;
static mut IGNORE: BTreeSet<u32> = BTreeSet::new();
static mut SITES: BTreeMap<u32, Site> = BTreeMap::new();
pub static mut CHECK_FN: u32 = 0;

static mut IN_ALLOC: u32 = 0;
static mut PENDING_POOL: u32 = 0;
static mut PENDING_REQ: u32 = 0;
static mut PENDING_FAMILY: usize = 0;
/// pool control block address -> allocator family index (one family per harness for now:
/// PENDING_FAMILY stays 0)
static mut POOLS: BTreeMap<u32, usize> = BTreeMap::new();
/// user pointer -> requested size
static mut REQ: BTreeMap<u32, u32> = BTreeMap::new();
/// harness regions applied at every reset: (start, len, kind)
static mut STATIC_REGIONS: Vec<(u32, u32, u8)> = Vec::new();

/// `NN_ASAN_ALLOC=replace` (wiki EMU-3076): alloc/free are served by `Arena` below instead of the
/// firmware's pool allocator
static mut REPLACE: bool = false;
/// `NN_ASAN_REDZONE`: redzone bytes on each side of a block (replace mode)
static mut REDZONE: u32 = 16;
/// `NN_ASAN_QUARANTINE`: bytes of freed blocks held back from reuse (replace mode)
static mut QUARANTINE: u32 = 4096;
/// pool control block address -> arena over the rest of that pool (replace mode)
static mut ARENAS: BTreeMap<u32, Arena> = BTreeMap::new();
/// live user pointer -> backend chunk (start, len) and its pool (replace mode)
static mut ALLOCS: BTreeMap<u32, (u32, u32, u32)> = BTreeMap::new();

/// Every block allocated in this execution, live or freed, in allocation order (report detail,
/// wiki EMU-3074). Capped at `MAX_BLOCKS`; later blocks are not recorded.
#[derive(Clone, Copy)]
struct Block {
    /// allocation number, from 1 per execution
    seq: u32,
    /// block range shown in reports: the usable bytes (pool mode: from the returned pointer to
    /// the end of the allocator block; replace mode: what the firmware allocator would give)
    a: u32,
    b: u32,
    /// pointer returned to the firmware
    user: u32,
    /// size the caller requested
    req: u32,
    /// guest return address of the alloc call
    lr: u32,
    /// free number (from 1 per execution) and caller; 0 while live
    free_seq: u32,
    free_lr: u32,
}
const MAX_BLOCKS: usize = 1 << 16;
static mut BLOCKS: Vec<Block> = Vec::new();
/// live user pointer -> index into BLOCKS
static mut LIVE: BTreeMap<u32, usize> = BTreeMap::new();
static mut ALLOC_SEQ: u32 = 0;
static mut FREE_SEQ: u32 = 0;
static mut PENDING_LR: u32 = 0;
/// rewritten-code return site of a bl/blx -> guest return address (filled by the rewriter)
static mut RET_SITES: BTreeMap<u32, u32> = BTreeMap::new();

static mut REPORTED: BTreeSet<ReportKey> = BTreeSet::new();
pub static mut HARD_HITS: u32 = 0;
pub static mut SOFT_HITS: u32 = 0;

// rewrite statistics
pub static mut N_INSTR: u32 = 0;
pub static mut N_SKIP_SP: u32 = 0;
pub static mut N_SKIP_PC: u32 = 0;
pub static mut N_SKIP_OTHER: u32 = 0;

/// `NN_<name>` (shared with the Khost fork, wiki EMU-3069), then the older `SF_<name>`
fn env_get(name: &str) -> Option<String> {
    std::env::var(format!("NN_{}", name))
        .or_else(|_| std::env::var(format!("SF_{}", name)))
        .ok()
}

fn env_on(name: &str) -> bool {
    env_get(name).map(|v| v == "1").unwrap_or(false)
}

/// Called by the harness from `set_hooks` (before `engine::init` assembles anything).
pub unsafe fn configure(cfg: Config) {
    ENABLED = env_get("ASAN").map(|v| v != "0").unwrap_or(true);
    HALT = env_on("ASAN_HALT");
    VERBOSE = env_on("ASAN_VERBOSE");
    SOFT_CRASH = env_on("ASAN_SOFT_CRASH");
    NOCOV = env_on("ASAN_NOCOV");
    REPLACE = env_get("ASAN_ALLOC").map(|v| v == "replace").unwrap_or(false);
    if let Some(v) = env_get("ASAN_REDZONE").and_then(|v| v.parse::<u32>().ok()) {
        REDZONE = (v + 3) & !3;
    }
    if let Some(v) = env_get("ASAN_QUARANTINE").and_then(|v| v.parse::<u32>().ok()) {
        QUARANTINE = v;
    }
    if let Some(list) = env_get("ASAN_IGNORE") {
        for s in list.split(',') {
            let s = s.trim().trim_start_matches("0x");
            if let Ok(v) = u32::from_str_radix(s, 16) {
                IGNORE.insert(v);
            }
        }
    }
    assert!(cfg.ram_size as usize + SHADOW_SLACK <= SHADOW_MAX, "asan: RAM too large for shadow");
    if ENABLED {
        for p in cfg.pools.iter().filter(|_| REPLACE) {
            // the hooks replace the whole function and return to the caller
            crate::utils::register_hook(p.alloc_entry, replace_alloc_shim as *const fn());
            crate::utils::register_hook(p.free_entry, replace_free_shim as *const fn());
        }
        for p in cfg.pools.iter().filter(|_| !REPLACE) {
            crate::utils::register_hook_noreturn(p.alloc_entry, alloc_entry_shim as *const fn());
            crate::utils::register_hook_noreturn(p.alloc_exit, alloc_exit_hook as *const fn());
            crate::utils::register_hook_noreturn(p.free_entry, free_entry_shim as *const fn());
            crate::utils::register_hook_noreturn(p.free_exit, free_exit_hook as *const fn());
        }
        for &f in &cfg.memcpy {
            crate::utils::register_hook_noreturn(f, memcpy_shim as *const fn());
        }
        for &f in &cfg.memset {
            crate::utils::register_hook_noreturn(f, memset_shim as *const fn());
        }
    }
    CFG = Some(cfg);
}

/// Add a region that is poisoned at every reset.
pub unsafe fn add_static_region(start: u32, len: u32, kind: u8) {
    STATIC_REGIONS.push((start, len, kind));
}

/// Per-execution reset; call from the harness's input-placement hook, after RAM is cleared.
pub unsafe fn reset() {
    if !ENABLED {
        return;
    }
    let cfg = CFG.as_ref().unwrap();
    let _ = cfg;
    if DIRTY_LO < DIRTY_HI {
        ptr::write_bytes(SHADOW.as_mut_ptr().add(DIRTY_LO), 0, DIRTY_HI - DIRTY_LO);
    }
    DIRTY_LO = usize::MAX;
    DIRTY_HI = 0;
    for i in 0..STATIC_REGIONS.len() {
        let (s, l, k) = STATIC_REGIONS[i];
        poison(s, l, k);
    }
    IN_ALLOC = 0;
    POOLS.clear();
    REQ.clear();
    BLOCKS.clear();
    LIVE.clear();
    ARENAS.clear();
    ALLOCS.clear();
    ALLOC_SEQ = 0;
    FREE_SEQ = 0;
    REPORTED.clear();
    HARD_HITS = 0;
    SOFT_HITS = 0;
}

#[inline(always)]
unsafe fn in_ram(a: u32) -> bool {
    let cfg = CFG.as_ref().unwrap_unchecked();
    a.wrapping_sub(cfg.ram_base) < cfg.ram_size
}

/// Set the shadow of [start, start+len) to `kind` (clipped to RAM).
pub unsafe fn poison(start: u32, len: u32, kind: u8) {
    if !ENABLED {
        return;
    }
    let cfg = CFG.as_ref().unwrap();
    let lo = start.max(cfg.ram_base);
    let hi = (start as u64 + len as u64).min(cfg.ram_base as u64 + cfg.ram_size as u64) as u32;
    if lo < hi {
        let off = (lo - cfg.ram_base) as usize;
        let n = (hi - lo) as usize;
        ptr::write_bytes(SHADOW.as_mut_ptr().add(off), kind, n);
        if kind != K_OK {
            DIRTY_LO = DIRTY_LO.min(off);
            DIRTY_HI = DIRTY_HI.max(off + n);
        }
    }
}

pub unsafe fn unpoison(start: u32, len: u32) {
    poison(start, len, K_OK);
}

// ---- reporting ----------------------------------------------------------------------------

unsafe fn report(
    write: bool,
    addr: u32,
    size: u32,
    pc: u32,
    kind: u8,
    note: &str,
    range: Option<(u32, u32)>,
) {
    if IN_ALLOC > 0 || IGNORE.contains(&pc) {
        return;
    }
    let soft = kind == K_SOFT && !SOFT_CRASH;
    if record(pc, kind, write, soft) {
        let region = owner_of(addr);
        eprintln!(
            "==ASAN== {} addr={:#010x} size={} pc={:#x} region={}{}{}{}",
            if kind == K_QUAR {
                "use-after-free"
            } else if write {
                "oob-write"
            } else {
                "oob-read"
            },
            addr,
            size,
            pc,
            kind_name(kind),
            region,
            if note.is_empty() { "" } else { " " },
            note
        );
        print_detail(addr, range);
    }
    if HALT && !soft {
        exit_hook_crash();
    }
}

/// Count a hit; true if (pc, kind, write) is new in this execution and verbose output is on.
unsafe fn record(pc: u32, kind: u8, write: bool, soft: bool) -> bool {
    if soft {
        SOFT_HITS += 1;
    } else {
        HARD_HITS += 1;
    }
    let key = ReportKey { pc, kind, write };
    if REPORTED.insert(key) {
        // a new (site, kind) in this execution: feed it back as coverage so the fuzzer keeps
        // inputs that reach new violation sites even when the edge map does not change
        if !NOCOV {
            let h = (pc ^ ((kind as u32) << 24) ^ ((write as u32) << 31)).wrapping_mul(0x9E3779B1);
            let idx = (h >> 19) as usize % crate::engine::COV_AREA_PTR.len();
            crate::engine::COV_AREA_PTR[idx] = crate::engine::COV_AREA_PTR[idx].wrapping_add(1);
        }
        return VERBOSE;
    }
    false
}

/// Watchdog oracle (wiki EMU-3077, `hang.rs`): `count` blocks without a WDT reload, hard.
pub unsafe fn report_wdt(count: u64, pc: u32) {
    if record(pc, R_WDT, false, false) {
        eprintln!("==ASAN== wdt-starve count={} pc={:#x} region=wdt", count, pc);
    }
}

/// Free checks (wiki EMU-3075), called before the firmware's free runs. `p` is not a live block:
/// double free if it is the pointer of a block freed earlier in this execution, else invalid.
/// Hard report; the run ends as a crash at its exit hook (or at once with `NN_ASAN_HALT=1`).
/// The firmware's own free ignores pointers that are not on its allocated list, so the call is
/// left to run.
unsafe fn report_bad_free(p: u32, lr: u32) {
    if IN_ALLOC > 0 || IGNORE.contains(&lr) {
        return;
    }
    let double = (0..BLOCKS.len()).rev().any(|i| BLOCKS[i].user == p && BLOCKS[i].free_seq != 0);
    let kind = if double { R_DOUBLE_FREE } else { R_INVALID_FREE };
    if record(lr, kind, true, false) {
        if double {
            eprintln!("==ASAN== double-free addr={:#010x} pc={:#x} region=freed", p, lr);
        } else {
            eprintln!(
                "==ASAN== invalid-free addr={:#010x} pc={:#x} region={}",
                p,
                lr,
                label_of(p, None).name()
            );
        }
        print_block(p);
    }
    if HALT {
        exit_hook_crash();
    }
}

/// For pool kinds: which pool and block the byte belongs to (report text only).
unsafe fn owner_of(addr: u32) -> String {
    let cfg = CFG.as_ref().unwrap();
    for (&pool, &fam) in POOLS.iter() {
        let a = cfg.pools[fam];
        let size = rd32(pool + a.size_off);
        if addr >= pool && addr < pool.wrapping_add(size) {
            return format!(" pool={:#x}+{:#x}", pool, addr - pool);
        }
    }
    String::new()
}

// ---- report detail (wiki EMU-3074) ---------------------------------------------------------

/// Region of one byte, for `range:` lists and free reports.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Label {
    Ok,
    Kind(u8),
    /// shadow-addressable byte of another live block
    Block(u32),
    /// free pool memory inside the range of a freed block
    Freed(u32),
}

fn region_name(k: u8) -> &'static str {
    match k {
        K_TAIL => "past-requested",
        _ => kind_name(k),
    }
}

impl Label {
    fn name(self) -> String {
        match self {
            Label::Ok => "ok".into(),
            Label::Kind(k) => region_name(k).into(),
            Label::Block(s) => format!("block#{}", s),
            Label::Freed(s) => format!("freed#{}", s),
        }
    }
}

unsafe fn shadow_at(b: u32) -> u8 {
    let cfg = CFG.as_ref().unwrap_unchecked();
    if in_ram(b) {
        SHADOW[(b - cfg.ram_base) as usize]
    } else {
        K_OK
    }
}

/// live block whose range contains `b`
unsafe fn live_containing(b: u32) -> Option<usize> {
    LIVE.values().copied().find(|&i| b >= BLOCKS[i].a && b < BLOCKS[i].b)
}

/// most recently freed block whose range contains `b` (a zero-size block contains its start)
unsafe fn freed_containing(b: u32) -> Option<usize> {
    (0..BLOCKS.len()).rev().find(|&i| {
        let k = BLOCKS[i];
        k.free_seq != 0 && b >= k.a && (b < k.b || b == k.a)
    })
}

/// `own` = the block the access belongs to (its bytes are `ok`, not `block#`)
unsafe fn label_of(b: u32, own: Option<usize>) -> Label {
    let k = shadow_at(b);
    if k == K_OK {
        match live_containing(b) {
            Some(i) if Some(i) != own => Label::Block(BLOCKS[i].seq),
            _ => Label::Ok,
        }
    } else if k == K_FREE {
        match freed_containing(b) {
            Some(i) => Label::Freed(BLOCKS[i].seq),
            None => Label::Kind(k),
        }
    } else {
        Label::Kind(k)
    }
}

/// The owning block if `addr` is inside one (live first, then the latest freed), else the
/// closest allocated-or-freed block (ties: the block below wins; then live, then latest).
unsafe fn nearest_block(addr: u32) -> Option<usize> {
    if let Some(i) = live_containing(addr) {
        return Some(i);
    }
    if let Some(i) = freed_containing(addr) {
        return Some(i);
    }
    let mut best: Option<(u32, u8, usize)> = None; // (distance, 0 = below / 1 = above, index)
    for (i, blk) in BLOCKS.iter().enumerate() {
        let (d, side) = if addr >= blk.b { (addr - blk.b, 0u8) } else { (blk.a - addr, 1u8) };
        let better = match best {
            None => true,
            Some((bd, bs, bi)) => {
                (d, side) < (bd, bs)
                    || ((d, side) == (bd, bs)
                        && ((blk.free_seq == 0) as u8, i) > ((BLOCKS[bi].free_seq == 0) as u8, bi))
            }
        };
        if better {
            best = Some((d, side, i));
        }
    }
    best.map(|(_, _, i)| i)
}

/// `block:` and `freed:` lines for the block nearest to `addr`
unsafe fn print_block(addr: u32) {
    let i = match nearest_block(addr) {
        Some(i) => i,
        None => return,
    };
    let blk = BLOCKS[i];
    let (n, rel) = if addr >= blk.b {
        (addr - blk.b, "past")
    } else if addr < blk.a {
        (blk.a - addr, "before")
    } else {
        (addr - blk.a, "inside")
    };
    eprintln!(
        "==ASAN==   block: {:#010x} is {} bytes {} the {}-byte block [{:#010x},{:#010x}) (requested {}) alloc #{} lr={:#x}",
        addr,
        n,
        rel,
        blk.b - blk.a,
        blk.a,
        blk.b,
        blk.req,
        blk.seq,
        blk.lr
    );
    if blk.free_seq != 0 {
        eprintln!("==ASAN==   freed: free #{} lr={:#x}", blk.free_seq, blk.free_lr);
    }
}

/// `range:` line: every region the access [start, start+n) crosses, in address order
unsafe fn print_range(start: u32, n: u32) {
    let own = live_containing(start);
    let mut parts: Vec<(Label, u32)> = Vec::new();
    let mut poisoned = 0u32;
    for j in 0..n {
        let b = start.wrapping_add(j);
        let l = label_of(b, own);
        if shadow_at(b) != K_OK {
            poisoned += 1;
        }
        match parts.last_mut() {
            Some((pl, c)) if *pl == l => *c += 1,
            _ => parts.push((l, 1)),
        }
    }
    let list: Vec<String> = parts.iter().map(|(l, c)| format!("{} {}", l.name(), c)).collect();
    eprintln!(
        "==ASAN==   range: [{:#010x},{:#010x}) {} bytes, {} poisoned: {}",
        start,
        start.wrapping_add(n),
        n,
        poisoned,
        list.join(", ")
    );
}

unsafe fn print_detail(addr: u32, range: Option<(u32, u32)>) {
    print_block(addr);
    if let Some((start, n)) = range {
        print_range(start, n);
    }
}

/// Called by the rewriter for every bl/blx it emits.
pub unsafe fn note_ret_site(rewritten: u32, guest_ret: u32) {
    if ENABLED {
        RET_SITES.insert(rewritten & !1, guest_ret);
    }
}

/// Guest return address (Thumb bit cleared) for a firmware LR value seen at a hook.
unsafe fn guest_lr(lr: u32) -> u32 {
    if let Some(&r) = RET_SITES.get(&(lr & !1)) {
        return r;
    }
    let rc = crate::engine::RECOMPILED_CODE;
    if (lr & !1) >= rc && rc != 0 {
        // fall back to the call site the rewriter logged, plus its length
        let site = caller_pc(lr);
        let hw = ptr::read_volatile(site as *const u16) as u32;
        site + if (hw >> 11) >= 0x1d { 4 } else { 2 }
    } else {
        lr & !1
    }
}

/// Called from the Thumb fast path when an access needs a full check.
pub unsafe extern "aapcs" fn slow_check(addr: u32, size: u32, site: u32) {
    let cfg = CFG.as_ref().unwrap_unchecked();
    let s = match SITES.get(&(site & !1)) {
        Some(s) => *s,
        None => Site { pc: site, size, write: false, multi: false },
    };
    if let Some(b) = first_bad(cfg, addr, size) {
        let range = if s.multi { Some((addr, size)) } else { None };
        report(s.write, b, size, s.pc, SHADOW[(b - cfg.ram_base) as usize], "", range);
    }
}

/// The byte to report in `[addr, addr+n)` clipped to RAM: the first byte of a hard kind, else
/// the first soft byte. A soft byte no longer hides a hard byte later in the same access
/// (wiki EMU-3508; same rule in the Khost fork's `first_bad`).
unsafe fn first_bad(cfg: &Config, addr: u32, n: u32) -> Option<u32> {
    let lo = addr.max(cfg.ram_base);
    let hi = (addr as u64 + n as u64).min(cfg.ram_base as u64 + cfg.ram_size as u64) as u32;
    if lo >= hi {
        return None;
    }
    let off = (lo - cfg.ram_base) as usize;
    let sh = &SHADOW[off..off + (hi - lo) as usize];
    sh.iter()
        .position(|&k| k != K_OK && k != K_SOFT)
        .or_else(|| sh.iter().position(|&k| k == K_SOFT))
        .map(|i| lo + i as u32)
}

/// Interceptor context, formatted only when a violation is reported.
#[derive(Clone, Copy)]
enum MemOp {
    Copy { dst: u32, src: u32, n: u32 },
    Set { dst: u32, n: u32 },
}

unsafe fn check_range(write: bool, addr: u32, n: u32, pc: u32, op: MemOp) {
    if n == 0 || IN_ALLOC > 0 {
        return;
    }
    let cfg = CFG.as_ref().unwrap_unchecked();
    let note = |op: MemOp| match op {
        MemOp::Copy { dst, src, n } => format!("(memcpy dst={:#x} src={:#x} n={})", dst, src, n),
        MemOp::Set { dst, n } => format!("(memset dst={:#x} n={})", dst, n),
    };
    // a length larger than RAM, or a range that starts in RAM and runs past its end, cannot be
    // a valid object: a hard wild-length report, same name and fields as the Khost fork
    let ram_end = cfg.ram_base as u64 + cfg.ram_size as u64;
    if n > cfg.ram_size || (in_ram(addr) && addr as u64 + n as u64 > ram_end) {
        report_wild(write, addr, n, pc, &note(op));
        return;
    }
    if let Some(b) = first_bad(cfg, addr, n) {
        let note = format!("{} off={:#x}", note(op), b - addr);
        report(write, b, n, pc, SHADOW[(b - cfg.ram_base) as usize], &note, Some((addr, n)));
    }
}

/// wild-length report (wiki EMU-3508): region `huge` = length larger than RAM, `ram-end` =
/// starts in RAM and runs past its end. Hard.
unsafe fn report_wild(write: bool, addr: u32, n: u32, pc: u32, note: &str) {
    if IN_ALLOC > 0 || IGNORE.contains(&pc) {
        return;
    }
    let cfg = CFG.as_ref().unwrap_unchecked();
    if record(pc, R_WILD, write, false) {
        eprintln!(
            "==ASAN== wild-length addr={:#010x} size={} pc={:#x} region={} {}",
            addr,
            n,
            pc,
            if n > cfg.ram_size { "huge" } else { "ram-end" },
            note
        );
    }
    if HALT {
        exit_hook_crash();
    }
}

// ---- interceptors -------------------------------------------------------------------------
// No-return hooks run with the firmware's r0-r3 as arguments; the hook shell has pushed
// {r0-r12, lr} and set r9 = sp + 48, so the firmware LR (the caller) is at [r9, #4].

#[naked]
unsafe extern "aapcs" fn memcpy_shim() {
    asm!("ldr r3, [r9, #4]", "b {f}", f = sym memcpy_hook, options(noreturn));
}

#[naked]
unsafe extern "aapcs" fn memset_shim() {
    asm!("ldr r3, [r9, #4]", "b {f}", f = sym memset_hook, options(noreturn));
}

/// Call site of the intercepted function. LR points into the rewritten code; the rewriter's BL
/// stub logs the original call-site PC at `RECOMPILED_CODE[0]` before every call, so use that.
#[inline(always)]
unsafe fn caller_pc(lr: u32) -> u32 {
    let rc = crate::engine::RECOMPILED_CODE;
    if (lr & !1) >= rc && rc != 0 {
        ptr::read_volatile(rc as *const u32)
    } else {
        (lr & !1).wrapping_sub(4)
    }
}

unsafe extern "aapcs" fn memcpy_hook(dst: u32, src: u32, n: u32, lr: u32) {
    let pc = caller_pc(lr);
    let op = MemOp::Copy { dst, src, n };
    // destination first: since EMU-3508 a source range that crosses from a soft into a hard
    // redzone is a hard read; checking dst first keeps a hard write as the first report
    check_range(true, dst, n, pc, op);
    check_range(false, src, n, pc, op);
}

unsafe extern "aapcs" fn memset_hook(dst: u32, _v: u32, n: u32, lr: u32) {
    check_range(true, dst, n, caller_pc(lr), MemOp::Set { dst, n });
}

// ---- pool allocator hooks -----------------------------------------------------------------

#[inline(always)]
unsafe fn rd32(a: u32) -> u32 {
    ptr::read_volatile(a as *const u32)
}

// no-return hook shell: the firmware LR is at [r9, #4] (see memcpy_shim)
#[naked]
unsafe extern "aapcs" fn alloc_entry_shim() {
    asm!("ldr r2, [r9, #4]", "b {f}", f = sym alloc_entry_hook, options(noreturn));
}

#[naked]
unsafe extern "aapcs" fn free_entry_shim() {
    asm!("ldr r2, [r9, #4]", "b {f}", f = sym free_entry_hook, options(noreturn));
}

unsafe extern "aapcs" fn alloc_entry_hook(pool: u32, n: u32, lr: u32) {
    IN_ALLOC += 1;
    PENDING_POOL = pool;
    PENDING_REQ = n;
    PENDING_LR = guest_lr(lr);
}

/// Record a block returned to the firmware (`a`, `b` = range shown in reports).
unsafe fn track_alloc(user: u32, a: u32, b: u32, req: u32, lr: u32) {
    ALLOC_SEQ += 1;
    if BLOCKS.len() < MAX_BLOCKS {
        LIVE.insert(user, BLOCKS.len());
        BLOCKS.push(Block { seq: ALLOC_SEQ, a, b, user, req, lr, free_seq: 0, free_lr: 0 });
    }
}

/// Mark a live block freed; false if `user` is not a live block.
unsafe fn track_free(user: u32, lr: u32) -> bool {
    match LIVE.remove(&user) {
        Some(i) => {
            FREE_SEQ += 1;
            BLOCKS[i].free_seq = FREE_SEQ;
            BLOCKS[i].free_lr = lr;
            true
        }
        None => false,
    }
}

unsafe extern "aapcs" fn alloc_exit_hook(ret: u32) {
    IN_ALLOC = IN_ALLOC.saturating_sub(1);
    if PENDING_POOL == 0 {
        return;
    }
    POOLS.entry(PENDING_POOL).or_insert(PENDING_FAMILY);
    if ret != 0 {
        REQ.insert(ret, PENDING_REQ);
        // the allocator's block header {size incl. header, next} sits right before the pointer;
        // the block shown in reports is its usable part [ret, header + size)
        let hdr = ret.wrapping_sub(8);
        let bsz = if in_ram(hdr) && ret % 4 == 0 { rd32(hdr) } else { 0 };
        let end = if bsz >= 8 && in_ram(hdr.wrapping_add(bsz - 1)) { hdr + bsz } else { ret };
        track_alloc(ret, ret, end, PENDING_REQ, PENDING_LR);
    }
    resync(PENDING_POOL, "alloc");
}

unsafe extern "aapcs" fn free_entry_hook(pool: u32, p: u32, lr: u32) {
    let lr = guest_lr(lr);
    if p != 0 {
        let valid = REQ.contains_key(&p);
        track_free(p, lr);
        if !valid {
            report_bad_free(p, lr);
        }
    }
    IN_ALLOC += 1;
    PENDING_POOL = pool;
    REQ.remove(&p);
}

unsafe extern "aapcs" fn free_exit_hook() {
    IN_ALLOC = IN_ALLOC.saturating_sub(1);
    if PENDING_POOL == 0 {
        return;
    }
    POOLS.entry(PENDING_POOL).or_insert(PENDING_FAMILY);
    resync(PENDING_POOL, "free");
}

// ---- replacement allocator (NN_ASAN_ALLOC=replace, wiki EMU-3076) --------------------------
// Frontend logic ported from LibAFL `crates/libafl_asan/src/allocator/frontend/default.rs`
// (MIT/Apache-2.0): every block gets `REDZONE` bytes on each side, metadata is out of band,
// freed blocks go through a FIFO quarantine of `QUARANTINE` bytes before their memory is reused.
// The backend is a first-fit free list over the firmware pool's own region (everything after
// its control block, as set up by the firmware's pool_create), so the arena lies in shadowed RAM.
// The firmware's size rules are kept: a request of 0 or on a NULL pool returns NULL; the usable
// size is (n + 3) & ~3 (wrapping) + 8, at least 8, minus the 8-byte header, as in `sub_45a64`
// / `sub_4bc48`; the usable bytes are zeroed like the firmware does. Pool statistics in the
// control block (used / low-water bytes) are not updated.

/// LibAFL's ALLOC_ALIGN_SIZE on a 32-bit guest
const ALLOC_ALIGN: u32 = 8;

struct Arena {
    /// free backend ranges: start -> len (coalesced)
    free: BTreeMap<u32, u32>,
    /// (backend start, backend len) in free order
    quarantine: VecDeque<(u32, u32)>,
    quarantine_used: u32,
}

impl Arena {
    unsafe fn new(pool: u32) -> Option<Arena> {
        let cfg = CFG.as_ref().unwrap();
        let a = cfg.pools[0];
        let size = rd32(pool + a.size_off);
        let end = pool.wrapping_add(size);
        if !in_ram(pool) || size < a.ctrl_size + 2 * ALLOC_ALIGN || !in_ram(end.wrapping_sub(1)) {
            return None;
        }
        let lo = (pool + a.ctrl_size + ALLOC_ALIGN - 1) & !(ALLOC_ALIGN - 1);
        let hi = end & !(ALLOC_ALIGN - 1);
        poison(pool, a.ctrl_size, K_HEADER);
        poison(pool + a.ctrl_size, size - a.ctrl_size, K_FREE);
        let mut free = BTreeMap::new();
        free.insert(lo, hi - lo);
        Some(Arena { free, quarantine: VecDeque::new(), quarantine_used: 0 })
    }

    fn backend_alloc(&mut self, len: u32) -> Option<u32> {
        let (&start, &flen) = self.free.iter().find(|(_, &l)| l >= len)?;
        self.free.remove(&start);
        if flen > len {
            self.free.insert(start + len, flen - len);
        }
        Some(start)
    }

    fn backend_dealloc(&mut self, start: u32, len: u32) {
        let (mut s, mut l) = (start, len);
        if let Some((&ps, &pl)) = self.free.range(..s).next_back() {
            if ps + pl == s {
                self.free.remove(&ps);
                s = ps;
                l += pl;
            }
        }
        if let Some(&nl) = self.free.get(&(s + l)) {
            self.free.remove(&(s + l));
            l += nl;
        }
        self.free.insert(s, l);
    }

    unsafe fn purge_quarantine(&mut self) {
        while self.quarantine_used > QUARANTINE {
            let (start, len) = match self.quarantine.pop_front() {
                Some(q) => q,
                None => break,
            };
            self.backend_dealloc(start, len);
            poison(start, len, K_FREE);
            self.quarantine_used -= len;
        }
    }
}

fn align_up(v: u32) -> u32 {
    v.wrapping_add(ALLOC_ALIGN - 1) & !(ALLOC_ALIGN - 1)
}

// does-return hook shell: push {r1-r11, lr}, r9 = sp + 48, so the firmware LR is at [r9, #-4]
#[naked]
unsafe extern "aapcs" fn replace_alloc_shim() {
    asm!("ldr r2, [r9, #-4]", "b {f}", f = sym replace_alloc, options(noreturn));
}

#[naked]
unsafe extern "aapcs" fn replace_free_shim() {
    asm!("ldr r2, [r9, #-4]", "b {f}", f = sym replace_free, options(noreturn));
}

unsafe extern "aapcs" fn replace_alloc(pool: u32, n: u32, lr: u32) -> u32 {
    let lr = guest_lr(lr);
    if pool == 0 || n == 0 {
        return 0;
    }
    if !ARENAS.contains_key(&pool) {
        match Arena::new(pool) {
            Some(a) => {
                ARENAS.insert(pool, a);
                POOLS.entry(pool).or_insert(0);
            }
            None => return 0,
        }
    }
    let arena = ARENAS.get_mut(&pool).unwrap();
    // firmware size rule: usable bytes of the block it would have returned
    let blk = (if n % 4 != 0 { n.wrapping_add(3) & !3 } else { n }).wrapping_add(8).max(8);
    let usable = blk - 8;
    let rz = REDZONE;
    let au = align_up(usable);
    let total = 2 * rz as u64 + au as u64;
    if au < usable || total > u32::MAX as u64 {
        return 0;
    }
    let total = total as u32;
    let orig = match arena.backend_alloc(total) {
        Some(o) => o,
        None => return 0,
    };
    let data = orig + rz;
    let req = n.min(usable);
    poison(orig, rz, K_REDZONE);
    unpoison(data, req);
    poison(data + req, total - rz - req, K_REDZONE);
    ptr::write_bytes(data as *mut u8, 0, usable as usize);
    ALLOCS.insert(data, (orig, total, pool));
    track_alloc(data, data, data + usable, n, lr);
    data
}

unsafe extern "aapcs" fn replace_free(_pool: u32, p: u32, lr: u32) -> u32 {
    let lr = guest_lr(lr);
    if p == 0 {
        return 0;
    }
    match ALLOCS.remove(&p) {
        Some((orig, total, pool)) => {
            track_free(p, lr);
            poison(orig, total, K_QUAR);
            if let Some(arena) = ARENAS.get_mut(&pool) {
                arena.quarantine.push_back((orig, total));
                arena.quarantine_used += total;
                arena.purge_quarantine();
            }
        }
        None => report_bad_free(p, lr),
    }
    0
}

/// Rebuild the pool's shadow from its own metadata, and check the metadata on the way
/// (EVAL-PLAN §4.1 free-list check). Returns false if the lists are corrupt.
unsafe fn resync(pool: u32, when: &str) -> bool {
    let cfg = CFG.as_ref().unwrap();
    let fam = *POOLS.get(&pool).unwrap_or(&0);
    let a = cfg.pools[fam];
    let size = rd32(pool + a.size_off);
    let end = pool.wrapping_add(size);
    if !in_ram(pool) || size < a.ctrl_size || !in_ram(end.wrapping_sub(1)) {
        corrupt(pool, pool + a.size_off, &format!("pool size {:#x} ({})", size, when));
        return false;
    }
    poison(pool, size, K_FREE);
    poison(pool, a.ctrl_size, K_HEADER);
    let mut ok = true;
    for (head_off, allocated) in [(a.free_head_off, false), (a.alloc_head_off, true)] {
        let mut link = pool + head_off;
        let mut p = rd32(link);
        let mut n = 0;
        while p != 0 {
            let bsz = if p % 4 == 0 && p >= pool + a.ctrl_size && p < end.saturating_sub(8) {
                rd32(p)
            } else {
                0
            };
            if bsz < 8 || bsz % 4 != 0 || (p as u64 + bsz as u64) > end as u64 || n > 4096 {
                corrupt(
                    pool,
                    link,
                    &format!(
                        "{} list node {:#x} size {:#x} via link {:#x} ({})",
                        if allocated { "alloc" } else { "free" },
                        p,
                        bsz,
                        link,
                        when
                    ),
                );
                ok = false;
                break;
            }
            poison(p, 8, K_HEADER);
            if allocated {
                let user = bsz - 8;
                let req = REQ.get(&(p + 8)).map(|&r| r.min(user)).unwrap_or(user);
                unpoison(p + 8, req);
                poison(p + 8 + req, user - req, K_TAIL);
            }
            link = p + 4;
            p = rd32(link);
            n += 1;
        }
    }
    ok
}

unsafe fn corrupt(pool: u32, at: u32, what: &str) {
    let saved = IN_ALLOC;
    IN_ALLOC = 0;
    let key = ReportKey { pc: at, kind: K_HEADER, write: true };
    HARD_HITS += 1;
    if REPORTED.insert(key) && VERBOSE {
        eprintln!("==ASAN== pool-corrupt pool={:#x} {}", pool, what);
    }
    IN_ALLOC = saved;
}

// ---- execution end ------------------------------------------------------------------------

/// Ends the execution as a crash (r0 = 1 -> ExitKind::Crash).
#[naked]
pub unsafe extern "aapcs" fn exit_hook_crash() {
    asm!(
        "mov r0, 1",
        "mov r7, #0x30000000",
        "ldr sp, [r7, #16]",
        "ldr pc, [r7, #24]",
        options(noreturn)
    )
}

/// Hard reports of the current execution (0 when the sanitizer is off).
pub unsafe fn hard_hits() -> u32 {
    if ENABLED {
        HARD_HITS
    } else {
        0
    }
}

/// Harness exit hook: final pool check, then crash if any hard violation was seen.
pub unsafe fn on_exit() {
    if ENABLED {
        let pools: Vec<u32> = if REPLACE { Vec::new() } else { POOLS.keys().copied().collect() };
        for p in pools {
            resync(p, "exit");
        }
        if VERBOSE {
            eprintln!(
                "==ASAN== end: hard={} soft={} sites={} instrumented={} skipped sp={} pc={} other={}",
                HARD_HITS, SOFT_HITS, REPORTED.len(), N_INSTR, N_SKIP_SP, N_SKIP_PC, N_SKIP_OTHER
            );
        }
        if HARD_HITS > 0 {
            exit_hook_crash();
        }
    }
    crate::utils::exit_hook_ok();
}

// ---- code generation ----------------------------------------------------------------------

#[inline(always)]
fn t16(out: &mut Vec<u8>, hw: u32) {
    out.extend_from_slice(&(hw as u16).to_le_bytes());
}

#[inline(always)]
fn t32(out: &mut Vec<u8>, hw1: u32, hw2: u32) {
    t16(out, hw1);
    t16(out, hw2);
}

fn enc_bl(src: u32, dst: u32) -> (u32, u32) {
    let off = dst.wrapping_sub(src + 4) as i32;
    let off = off as u32;
    let s = (off >> 24) & 1;
    let i1 = (off >> 23) & 1;
    let i2 = (off >> 22) & 1;
    let j1 = 1 - (i1 ^ s);
    let j2 = 1 - (i2 ^ s);
    (
        0xF000 | (s << 10) | ((off >> 12) & 0x3FF),
        0xD000 | (j1 << 13) | (j2 << 11) | ((off >> 1) & 0x7FF),
    )
}

/// capstone register id -> r0..r15 (13 = sp, 14 = lr, 15 = pc)
fn reg_num(id: u16) -> Option<u32> {
    match id {
        66..=78 => Some((id - 66) as u32),
        10 => Some(14),
        11 => Some(15),
        12 => Some(13),
        _ => None,
    }
}

fn cond_code(c: &str) -> u32 {
    match c {
        "eq" => 0,
        "ne" => 1,
        "hs" | "cs" => 2,
        "lo" | "cc" => 3,
        "mi" => 4,
        "pl" => 5,
        "vs" => 6,
        "vc" => 7,
        "hi" => 8,
        "ls" => 9,
        "ge" => 10,
        "lt" => 11,
        "gt" => 12,
        "le" => 13,
        _ => 14,
    }
}

unsafe fn skipped(addr: u32) -> bool {
    match CFG.as_ref() {
        Some(cfg) => cfg.skip.iter().any(|&(s, e)| addr >= s && addr < e),
        None => true,
    }
}

/// Address computation of one access: r0 = effective address, size in bytes.
enum Ea {
    /// r0 = Rb + disp
    Imm(u32, i32),
    /// r0 = Rb + (Ri << k)
    Reg(u32, u32, u32),
}

/// Emit the inline check for `insn` at `top` (the rewriter's current output position) and
/// return the number of bytes written; 0 if the instruction is not instrumented. `cond` is the
/// instruction's condition when it came from an IT block (the check is skipped when the
/// instruction would not execute).
pub unsafe fn emit_check(
    cs: &Capstone,
    insn: &capstone::Insn,
    detail: &capstone::InsnDetail,
    cond: Option<&str>,
    top: u32,
) -> u32 {
    if !ENABLED || CHECK_FN == 0 {
        return 0;
    }
    let addr = insn.address() as u32;
    if skipped(addr) {
        return 0;
    }
    let _ = cs;
    let id = insn.id().0;
    use ArmInsn::*;
    let is = |x: ArmInsn| id == x as u32;
    let arch = detail.arch_detail();
    let arm = arch.arm().unwrap();
    let ops: Vec<_> = arm.operands().collect();

    let write;
    let size;
    let ea;
    let multi = is(ARM_INS_LDM) || is(ARM_INS_LDMDB) || is(ARM_INS_STM) || is(ARM_INS_STMDB);
    if is(ARM_INS_LDM) || is(ARM_INS_LDMDB) || is(ARM_INS_STM) || is(ARM_INS_STMDB) {
        write = is(ARM_INS_STM) || is(ARM_INS_STMDB);
        let base = match ops.get(0).map(|o| o.op_type.clone()) {
            Some(ArmOperandType::Reg(r)) => reg_num(r.0),
            _ => None,
        };
        let base = match base {
            Some(b) => b,
            None => {
                N_SKIP_OTHER += 1;
                return 0;
            }
        };
        if base == 13 {
            N_SKIP_SP += 1;
            return 0;
        }
        let n = (ops.len() as u32).saturating_sub(1);
        size = 4 * n;
        ea = if is(ARM_INS_LDMDB) || is(ARM_INS_STMDB) {
            Ea::Imm(base, -(size as i32))
        } else {
            Ea::Imm(base, 0)
        };
    } else {
        let (sz, w) = if is(ARM_INS_LDRB) || is(ARM_INS_LDRSB) || is(ARM_INS_LDREXB)
            || is(ARM_INS_LDRBT) || is(ARM_INS_LDRSBT)
        {
            (1, false)
        } else if is(ARM_INS_STRB) || is(ARM_INS_STREXB) || is(ARM_INS_STRBT) {
            (1, true)
        } else if is(ARM_INS_LDRH) || is(ARM_INS_LDRSH) || is(ARM_INS_LDREXH)
            || is(ARM_INS_LDRHT) || is(ARM_INS_LDRSHT)
        {
            (2, false)
        } else if is(ARM_INS_STRH) || is(ARM_INS_STREXH) || is(ARM_INS_STRHT) {
            (2, true)
        } else if is(ARM_INS_LDR) || is(ARM_INS_LDREX) || is(ARM_INS_LDRT) {
            (4, false)
        } else if is(ARM_INS_STR) || is(ARM_INS_STREX) || is(ARM_INS_STRT) {
            (4, true)
        } else if is(ARM_INS_LDRD) || is(ARM_INS_LDREXD) {
            (8, false)
        } else if is(ARM_INS_STRD) || is(ARM_INS_STREXD) {
            (8, true)
        } else if is(ARM_INS_VLDR) || is(ARM_INS_VSTR) {
            let dreg = insn.op_str().map(|s| s.starts_with('d')).unwrap_or(false);
            (if dreg { 8 } else { 4 }, is(ARM_INS_VSTR))
        } else {
            return 0; // not a data access we instrument
        };
        size = sz;
        write = w;
        let mi = match ops.iter().position(|o| matches!(o.op_type, ArmOperandType::Mem(_))) {
            Some(i) => i,
            None => {
                N_SKIP_OTHER += 1;
                return 0;
            }
        };
        let op = &ops[mi];
        let mem = match op.op_type {
            ArmOperandType::Mem(m) => m,
            _ => unreachable!(),
        };
        let base = match reg_num(mem.base().0) {
            Some(b) => b,
            None => {
                N_SKIP_OTHER += 1;
                return 0;
            }
        };
        if base == 13 {
            N_SKIP_SP += 1;
            return 0;
        }
        if base == 15 {
            N_SKIP_PC += 1;
            return 0;
        }
        let post_index = mi + 1 < ops.len();
        if post_index {
            ea = Ea::Imm(base, 0);
        } else if mem.index().0 != 0 {
            let ri = match reg_num(mem.index().0) {
                Some(r) if r < 13 && mem.scale() >= 0 => r,
                _ => {
                    N_SKIP_OTHER += 1;
                    return 0;
                }
            };
            let k = match op.shift {
                ArmShift::Invalid => 0,
                ArmShift::Lsl(k) if k <= 3 => k,
                _ => {
                    N_SKIP_OTHER += 1;
                    return 0;
                }
            };
            ea = Ea::Reg(base, ri, k);
        } else {
            let mut d = mem.disp();
            if op.subtracted && d > 0 {
                d = -d;
            }
            if d.abs() > 4095 {
                N_SKIP_OTHER += 1;
                return 0;
            }
            ea = Ea::Imm(base, d);
        }
    }
    if size == 0 {
        return 0;
    }

    // stub: push {r0,r1,lr}; r0 = EA; movw r1,#size; bl check; pop.w {r0,r1,lr}
    let mut body: Vec<u8> = Vec::with_capacity(24);
    t16(&mut body, 0xB503);
    match ea {
        Ea::Imm(rb, 0) => t16(&mut body, 0x4600 | (rb << 3)), // mov r0, rb (no flags)
        Ea::Imm(rb, d) => {
            let imm = d.unsigned_abs();
            let base_op = if d < 0 { 0xF2A0 } else { 0xF200 }; // subw / addw
            t32(
                &mut body,
                base_op | (((imm >> 11) & 1) << 10) | rb,
                (((imm >> 8) & 7) << 12) | (imm & 0xff),
            );
        }
        Ea::Reg(rb, ri, k) => {
            // add.w r0, rb, ri, lsl #k
            t32(&mut body, 0xEB00 | rb, (((k >> 2) & 7) << 12) | ((k & 3) << 6) | ri);
        }
    }
    // movw r1, #size
    t32(
        &mut body,
        0xF240 | (((size >> 11) & 1) << 10) | ((size >> 12) & 0xF),
        (((size >> 8) & 7) << 12) | (1 << 8) | (size & 0xff),
    );
    let prefix = if cond.is_some() { 2 } else { 0 };
    let bl_at = top + prefix + body.len() as u32;
    let (h1, h2) = enc_bl(bl_at, CHECK_FN);
    t32(&mut body, h1, h2);
    t32(&mut body, 0xE8BD, 0x4003); // pop.w {r0, r1, lr}

    let mut out: Vec<u8> = Vec::with_capacity(28);
    if let Some(c) = cond {
        // b<inverse cond> over the stub
        let inv = cond_code(c) ^ 1;
        let imm8 = (body.len() as u32 - 2) / 2;
        t16(&mut out, 0xD000 | (inv << 8) | imm8);
    }
    out.extend_from_slice(&body);
    ptr::copy_nonoverlapping(out.as_ptr(), top as *mut u8, out.len());
    SITES.insert(bl_at + 4, Site { pc: addr, size, write, multi });
    N_INSTR += 1;
    out.len() as u32
}

/// Assemble the shared fast-path check routine at `top`; returns its size. Called once from
/// `engine::init` after the rewritten-code area is mapped.
pub unsafe fn install(ks: &keystone::Keystone, top: u32) -> u32 {
    if !ENABLED || CFG.is_none() {
        ENABLED = false;
        return 0;
    }
    let cfg = CFG.as_ref().unwrap();
    let sh = SHADOW.as_ptr() as u32;
    let slow = slow_check as *const fn() as u32;
    let src = format!(
        "push {{r2, r3, r4}}
        mrs r3, apsr
        movw r4, #{rl}
        movt r4, #{rh}
        subs r2, r0, r4
        movw r4, #{zl}
        movt r4, #{zh}
        cmp r2, r4
        bhs ok
        cmp r1, #4
        bhi slow
        movw r4, #{sl}
        movt r4, #{shh}
        add r4, r4, r2
        ldrb r2, [r4]
        cbnz r2, slow
        add r4, r4, r1
        subs r4, r4, #1
        ldrb r2, [r4]
        cbnz r2, slow
    ok:
        msr APSR_nzcvqg, r3
        pop {{r2, r3, r4}}
        bx lr
    slow:
        push {{r0, r1, r3, r5, r12, lr}}
        mov r2, lr
        mov r5, sp
        bic r12, r5, #7
        mov sp, r12
        movw r12, #{fl}
        movt r12, #{fh}
        blx r12
        mov sp, r5
        pop {{r0, r1, r3, r5, r12, lr}}
        b ok",
        rl = cfg.ram_base & 0xffff,
        rh = cfg.ram_base >> 16,
        zl = cfg.ram_size & 0xffff,
        zh = cfg.ram_size >> 16,
        sl = sh & 0xffff,
        shh = sh >> 16,
        fl = slow & 0xffff,
        fh = slow >> 16,
    );
    let code = ks.asm(src, top as u64).expect("asan: assembling check routine failed").bytes;
    ptr::copy_nonoverlapping(code.as_ptr(), top as *mut u8, code.len());
    CHECK_FN = top;
    let len = (code.len() as u32 + 3) & !3;
    if VERBOSE {
        eprintln!(
            "==ASAN== check routine at {:#x} ({} bytes), shadow at {:#x}, {} pool family(ies)",
            top,
            code.len(),
            sh,
            cfg.pools.len()
        );
    }
    len
}
