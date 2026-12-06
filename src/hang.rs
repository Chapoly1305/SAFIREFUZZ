//! Hang signature and watchdog oracle (wiki EMU-3077).
//!
//! * Counting unit: **translated basic-block entries**. With `NN_WDT_INSNS` > 0 (or in diagnosis
//!   mode) the rewriter puts a 44-byte prologue at the start of every rewritten block: it
//!   decrements a counter in host memory (no flags touched: `subw` + `cbnz`) and calls `tick` when
//!   the counter reaches 0. A SAFIREFUZZ block starts at a branch target, a fall-through successor
//!   of a conditional branch or a call target and runs on across `bl` calls, so every loop
//!   iteration enters at least one block. Off by default: without the switch no code changes.
//! * Watchdog: `tick` runs every `WDT_CHUNK` blocks (fewer near the limit), reads the eight nRF52
//!   `WDT->RR[n]` registers (`0x40010600 + 4n`, plain host memory in this engine) and treats the
//!   reload value `0x6E524635` there as a feed (then clears the register; it is write-only on the
//!   device). The count since the last feed is therefore exact in blocks but a feed is seen up to
//!   `WDT_CHUNK` blocks late. When the count exceeds the limit: hard report
//!   `==ASAN== wdt-starve count=<n> pc=<block> region=wdt` and the run ends as a crash.
//! * Hang signature: the run is re-executed once in a child process (`/proc/self/exe`, same
//!   image, the input in a temporary file, env `NN_HANG_DIAG`) whose rewriter also emits call
//!   tracking: a shadow call stack push of the callee entry before every `bl` (static target)
//!   and `blx` (target from the dynamic resolver), a pop at the call's return site. The child
//!   stops at the parent's exact block count (watchdog) or after the parent's timeout (time
//!   mode), sampling the shadow stack at block entries in the second half of the run, and prints
//!   `==HANG== sig=<fnv1a32> chain=<common callee entries> pcs=<block addresses in the innermost
//!   common frame>`; the parent relays that line. Only in single-input mode (`-i`): the fuzz
//!   loop's timeouts come from LibAFL's TimeoutExecutor and get no signature. In single-input
//!   mode an engine timeout exists only when `NN_TIMEOUT_MS` (or `SF_TIMEOUT_MS`) is set
//!   explicitly; without it the run is open-ended as before.
#![allow(dead_code)]

use core::ptr;
use std::collections::BTreeSet;
use std::time::Instant;

/// blocks between watchdog polls
const WDT_CHUNK: u32 = 1024;
/// blocks between ticks in time-mode diagnosis
const TIME_CHUNK: u32 = 4096;
const WDT_RR: u32 = 0x40010600;
const WDT_RELOAD: u32 = 0x6E52_4635;
const MAX_DEPTH: usize = 1 << 14;
const MAX_SAMPLES: usize = 4096;

/// `NN_WDT_INSNS`: limit in blocks (0 = off)
pub static mut WDT_LIMIT: u64 = 0;
/// `NN_HANG_SIG` (default 1)
pub static mut HANG_SIG: bool = true;
/// rewriter emits the counting prologue
pub static mut COUNTING: bool = false;
/// diagnosis child (`NN_HANG_DIAG` set): call tracking on, stops at `DIAG_BLOCKS` / `DIAG_MS`
pub static mut DIAG: bool = false;
static mut DIAG_BLOCKS: u64 = 0;
static mut DIAG_MS: u64 = 0;

/// decremented by every block prologue (address baked into the prologue)
static mut BB_LEFT: u32 = 0;
/// chunk the counter was last loaded with
static mut CUR: u32 = 0;
static mut TOTAL: u64 = 0;
static mut LAST_FEED: u64 = 0;
static mut T0: Option<Instant> = None;

static mut TICK_FN: u32 = 0;
static mut PUSH_FN: u32 = 0;
static mut POP_FN: u32 = 0;

static mut SSTACK: Vec<u32> = Vec::new();
static mut DEPTH: usize = 0;
static mut SAMPLES: Vec<(Vec<u32>, u32)> = Vec::new();
static mut SAMPLE_STRIDE: u32 = 1;
static mut SAMPLE_N: u32 = 0;
/// guest addresses of `blx rN` instructions (diagnosis mode)
static mut BLX_SITES: BTreeSet<u32> = BTreeSet::new();

/// parent: block count at which the watchdog ended the run (0 = none)
static mut PENDING_BLOCKS: u64 = 0;
/// single-input mode: image path and explicit timeout
static mut BIN_PATH: String = String::new();
static mut SINGLE: bool = false;
static mut TIMEOUT_MS: u64 = 0;
static mut TIMER_ARMED: bool = false;

fn env_get(name: &str) -> Option<String> {
    std::env::var(format!("NN_{}", name))
        .or_else(|_| std::env::var(format!("SF_{}", name)))
        .ok()
}

/// Read the switches; called from `engine::init` before anything is rewritten.
pub unsafe fn configure() {
    WDT_LIMIT = env_get("WDT_INSNS").and_then(|v| v.parse().ok()).unwrap_or(0);
    HANG_SIG = env_get("HANG_SIG").map(|v| v != "0").unwrap_or(true);
    if let Ok(v) = std::env::var("NN_HANG_DIAG") {
        DIAG = true;
        if let Some(ms) = v.strip_prefix('t') {
            DIAG_MS = ms.parse().unwrap_or(1000);
        } else {
            DIAG_BLOCKS = v.trim_start_matches('b').parse().unwrap_or(1);
        }
        SSTACK.reserve(256);
    }
    COUNTING = WDT_LIMIT > 0 || DIAG;
}

// ---- code generation ----------------------------------------------------------------------

fn t16(out: &mut Vec<u8>, hw: u32) {
    out.extend_from_slice(&(hw as u16).to_le_bytes());
}

fn mov16(out: &mut Vec<u8>, top: bool, rd: u32, imm: u32) {
    let base = if top { 0xF2C0 } else { 0xF240 };
    t16(out, base | (((imm >> 11) & 1) << 10) | ((imm >> 12) & 0xF));
    t16(out, (((imm >> 8) & 7) << 12) | (rd << 8) | (imm & 0xFF));
}

fn mov32(out: &mut Vec<u8>, rd: u32, imm: u32) {
    mov16(out, false, rd, imm & 0xFFFF);
    mov16(out, true, rd, imm >> 16);
}

fn bl(out: &mut Vec<u8>, at: u32, dst: u32) {
    let off = dst.wrapping_sub(at + 4);
    let s = (off >> 24) & 1;
    let j1 = 1 - (((off >> 23) & 1) ^ s);
    let j2 = 1 - (((off >> 22) & 1) ^ s);
    t16(out, 0xF000 | (s << 10) | ((off >> 12) & 0x3FF));
    t16(out, 0xD000 | (j1 << 13) | (j2 << 11) | ((off >> 1) & 0x7FF));
}

/// `push {r0, lr}; r0 = arg; bl f; pop.w {r0, lr}` (18 bytes; 10 without an argument)
fn call_stub(out: &mut Vec<u8>, top: u32, f: u32, arg: Option<u32>) {
    t16(out, 0xB501);
    if let Some(a) = arg {
        mov32(out, 0, a);
    }
    let at = top + out.len() as u32;
    bl(out, at, f);
    t16(out, 0xE8BD);
    t16(out, 0x4001);
}

unsafe fn put(top: u32, code: &[u8]) -> u32 {
    ptr::copy_nonoverlapping(code.as_ptr(), top as *mut u8, code.len());
    code.len() as u32
}

/// Block prologue (counting on): returns the bytes written at `top`.
pub unsafe fn emit_prologue(top: u32, orig: u32) -> u32 {
    if !COUNTING || TICK_FN == 0 {
        return 0;
    }
    let mut c: Vec<u8> = Vec::with_capacity(44);
    t16(&mut c, 0xB403); // push {r0, r1}
    mov32(&mut c, 0, ptr::addr_of!(BB_LEFT) as u32);
    t16(&mut c, 0x6801); // ldr r1, [r0]
    t16(&mut c, 0xF2A1); // subw r1, r1, #1
    t16(&mut c, 0x0101);
    t16(&mut c, 0x6001); // str r1, [r0]
    t16(&mut c, 0xB900 | (10 << 3) | 1); // cbnz r1, fast (+20)
    t16(&mut c, 0xBC03); // pop {r0, r1}
    let at = top + c.len() as u32;
    let mut s: Vec<u8> = Vec::new();
    call_stub(&mut s, at, TICK_FN, Some(orig));
    c.extend_from_slice(&s);
    t16(&mut c, 0xE000); // b done
    t16(&mut c, 0xBC03); // fast: pop {r0, r1}
    debug_assert_eq!(c.len(), 44);
    put(top, &c)
}

/// Before a `bl` (diagnosis mode): push the callee entry.
pub unsafe fn emit_call_push(top: u32, target: u32) -> u32 {
    if !DIAG || PUSH_FN == 0 {
        return 0;
    }
    let mut c = Vec::new();
    call_stub(&mut c, top, PUSH_FN, Some(target & !1));
    put(top, &c)
}

/// At a call's return site (diagnosis mode): pop.
pub unsafe fn emit_call_pop(top: u32) -> u32 {
    if !DIAG || POP_FN == 0 {
        return 0;
    }
    let mut c = Vec::new();
    call_stub(&mut c, top, POP_FN, None);
    put(top, &c)
}

/// The rewriter saw a `blx rN` at `orig`.
pub unsafe fn note_blx(orig: u32) {
    if DIAG {
        BLX_SITES.insert(orig);
    }
}

/// From the dynamic branch resolver: a `blx` at `orig` is about to call `target`.
pub unsafe fn on_dyn_branch(orig: u32, target: u32) {
    if DIAG && BLX_SITES.contains(&orig) {
        diag_push(target & !1);
    }
}

/// Assemble the three host-call routines at `top` (returns bytes used). Each one saves r0-r6,
/// r12, lr, the flags, FPSCR and d0-d7/d16-d31, calls the Rust function with r0, restores all.
pub unsafe fn install(ks: &keystone::Keystone, top: u32) -> u32 {
    if !COUNTING {
        return 0;
    }
    let mut at = top;
    for (slot, f) in [
        (ptr::addr_of_mut!(TICK_FN), tick as *const fn() as u32),
        (ptr::addr_of_mut!(PUSH_FN), diag_push as *const fn() as u32),
        (ptr::addr_of_mut!(POP_FN), diag_pop as *const fn() as u32),
    ] {
        let src = format!(
            "push {{r0, r1, r2, r3, r4, r5, r6, r12, lr}}
            mrs r4, apsr
            vmrs r6, fpscr
            vpush {{d0-d7}}
            vpush {{d16-d31}}
            mov r5, sp
            bic r12, r5, #7
            mov sp, r12
            movw r12, #{}
            movt r12, #{}
            blx r12
            mov sp, r5
            vpop {{d16-d31}}
            vpop {{d0-d7}}
            vmsr fpscr, r6
            msr APSR_nzcvqg, r4
            pop {{r0, r1, r2, r3, r4, r5, r6, r12, lr}}
            bx lr",
            f & 0xFFFF,
            f >> 16
        );
        let code = ks.asm(src, at as u64).expect("hang: assembling host-call routine failed").bytes;
        put(at, &code);
        *slot = at;
        at += (code.len() as u32 + 3) & !3;
    }
    at - top
}

// ---- runtime ------------------------------------------------------------------------------

/// Per-execution reset (from `engine::start_execution`).
pub unsafe fn reset() {
    PENDING_BLOCKS = 0;
    if !COUNTING {
        return;
    }
    TOTAL = 0;
    LAST_FEED = 0;
    SSTACK.clear();
    DEPTH = 0;
    SAMPLES.clear();
    SAMPLE_STRIDE = 1;
    SAMPLE_N = 0;
    T0 = Some(Instant::now());
    if WDT_LIMIT > 0 && !DIAG {
        for n in 0..8 {
            ptr::write_volatile((WDT_RR + 4 * n) as *mut u32, 0);
        }
    }
    CUR = next_chunk();
    BB_LEFT = CUR;
}

unsafe fn next_chunk() -> u32 {
    if DIAG {
        if DIAG_MS > 0 {
            TIME_CHUNK
        } else {
            let stride = (DIAG_BLOCKS / 128).max(1);
            stride.min(DIAG_BLOCKS.saturating_sub(TOTAL).max(1)) as u32
        }
    } else {
        let since = TOTAL - LAST_FEED;
        (WDT_CHUNK as u64).min(WDT_LIMIT + 1 - since.min(WDT_LIMIT)).max(1) as u32
    }
}

/// Called by a block prologue when the counter reaches 0; `orig` = the block's guest address.
unsafe extern "aapcs" fn tick(orig: u32) {
    TOTAL += CUR as u64;
    if DIAG {
        let (half, done) = if DIAG_MS > 0 {
            let el = T0.map(|t| t.elapsed().as_millis() as u64).unwrap_or(0);
            (el * 2 > DIAG_MS, el >= DIAG_MS)
        } else {
            (TOTAL * 2 > DIAG_BLOCKS, TOTAL >= DIAG_BLOCKS)
        };
        if half {
            sample(orig);
        }
        if done {
            finish_diag();
        }
    } else {
        let mut fed = false;
        for n in 0..8 {
            let r = (WDT_RR + 4 * n) as *mut u32;
            if ptr::read_volatile(r) == WDT_RELOAD {
                ptr::write_volatile(r, 0);
                fed = true;
            }
        }
        if fed {
            LAST_FEED = TOTAL;
        }
        let since = TOTAL - LAST_FEED;
        if since > WDT_LIMIT {
            PENDING_BLOCKS = TOTAL;
            crate::asan::report_wdt(since, orig);
            crate::asan::exit_hook_crash();
        }
    }
    CUR = next_chunk();
    BB_LEFT = CUR;
}

unsafe extern "aapcs" fn diag_push(target: u32) {
    DEPTH += 1;
    if SSTACK.len() < MAX_DEPTH {
        SSTACK.push(target);
    }
}

unsafe extern "aapcs" fn diag_pop(_: u32) {
    if DEPTH > 0 {
        DEPTH -= 1;
        if SSTACK.len() > DEPTH {
            SSTACK.pop();
        }
    }
}

unsafe fn sample(pc: u32) {
    SAMPLE_N += 1;
    if SAMPLE_N % SAMPLE_STRIDE != 0 {
        return;
    }
    if SAMPLES.len() >= MAX_SAMPLES {
        // keep every other sample, halve the rate
        let kept: Vec<_> = SAMPLES.iter().step_by(2).cloned().collect();
        SAMPLES = kept;
        SAMPLE_STRIDE *= 2;
    }
    SAMPLES.push((SSTACK.clone(), pc));
}

/// FNV-1a 32 over the chain entries as u32 LE (reference: `t3_unicorn_replay.py` `hang_sig`)
fn fnv1a(chain: &[u32]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for e in chain {
        for b in (e & !1).to_le_bytes() {
            h = (h ^ b as u32).wrapping_mul(0x0100_0193);
        }
    }
    h
}

unsafe fn hang_line() -> String {
    let mut common: Vec<u32> = match SAMPLES.first() {
        Some((s, _)) => s.clone(),
        None => Vec::new(),
    };
    for (s, _) in SAMPLES.iter().skip(1) {
        let k = common.iter().zip(s.iter()).take_while(|(a, b)| a == b).count();
        common.truncate(k);
    }
    let pcs: BTreeSet<u32> =
        SAMPLES.iter().filter(|(s, _)| s.len() == common.len()).map(|(_, pc)| *pc).collect();
    let pcs: Vec<String> = pcs.iter().take(8).map(|p| format!("{:#x}", p)).collect();
    let chain: Vec<String> = common.iter().map(|e| format!("{:#x}", e & !1)).collect();
    format!("==HANG== sig={:08x} chain={} pcs={}", fnv1a(&common), chain.join(">"), pcs.join(","))
}

unsafe fn finish_diag() -> ! {
    eprintln!("{}", hang_line());
    libc::_exit(0);
}

// ---- single-input mode (main.rs) ----------------------------------------------------------

const UC_PC: usize = 92; // ucontext_t: uc_mcontext (offset 20) + arm_pc (offset 72)
const UC_CPSR: usize = 96;

extern "C" fn on_alarm(_sig: libc::c_int, _info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    unsafe {
        if !TIMER_ARMED {
            return;
        }
        let pcp = (ctx as usize + UC_PC) as *mut u32;
        let cpsrp = (ctx as usize + UC_CPSR) as *mut u32;
        let pc = *pcp;
        let rc = crate::engine::RECOMPILED_CODE;
        let lo = rc;
        let hi = rc + (crate::engine::BINARY.len() * 10) as u32;
        if pc >= lo && pc < hi {
            // in rewritten guest code (no host state held): leave through the timeout exit
            TIMER_ARMED = false;
            // the host code is A32 unless the function pointer has the Thumb bit; IT state cleared
            let f = crate::utils::exit_hook_timeout as *const fn() as u32;
            *pcp = f & !1;
            *cpsrp = ((*cpsrp & !(1 << 5)) | ((f & 1) << 5)) & !0x0600_FC00;
        } else {
            // in host code (rewriter, hook): retry in 1 ms
            set_timer(1);
        }
    }
}

extern "C" {
    // not exported by the pinned libc crate for this target
    fn setitimer(which: libc::c_int, new: *const libc::itimerval, old: *mut libc::itimerval) -> libc::c_int;
}

unsafe fn set_timer(ms: u64) {
    let t = libc::itimerval {
        it_interval: libc::timeval { tv_sec: 0, tv_usec: 0 },
        it_value: libc::timeval { tv_sec: (ms / 1000) as _, tv_usec: ((ms % 1000) * 1000) as _ },
    };
    setitimer(libc::ITIMER_REAL, &t, ptr::null_mut());
}

/// Single-input mode setup: image path for the diagnosis child; engine timeout only if
/// `NN_TIMEOUT_MS` / `SF_TIMEOUT_MS` is set.
pub unsafe fn init_single_input(bin: &str) {
    SINGLE = true;
    BIN_PATH = bin.to_string();
    if DIAG {
        return;
    }
    if let Some(ms) = env_get("TIMEOUT_MS").and_then(|v| v.parse::<u64>().ok()) {
        TIMEOUT_MS = ms;
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_sigaction = on_alarm as usize;
        sa.sa_flags = libc::SA_SIGINFO;
        libc::sigaction(libc::SIGALRM, &sa, ptr::null_mut());
    }
}

pub unsafe fn arm_timer() {
    if TIMEOUT_MS > 0 && !DIAG {
        TIMER_ARMED = true;
        set_timer(TIMEOUT_MS);
    }
}

pub unsafe fn disarm_timer() {
    if TIMEOUT_MS > 0 {
        TIMER_ARMED = false;
        set_timer(0);
    }
}

/// After one single-input execution (`ret` = engine return code): in the diagnosis child, print
/// what was sampled and exit (the run ended before the stop point); in the parent, if the
/// watchdog or the engine timeout ended the run, re-execute once in diagnosis mode and relay the
/// `==HANG==` line.
pub unsafe fn after_run(ret: u32, input: &[u8]) {
    if DIAG {
        eprintln!("{} ended-early", hang_line());
        libc::_exit(0);
    }
    if !SINGLE || !HANG_SIG {
        return;
    }
    let mode = if PENDING_BLOCKS > 0 {
        format!("b{}", PENDING_BLOCKS)
    } else if ret == 3 && TIMEOUT_MS > 0 {
        format!("t{}", TIMEOUT_MS)
    } else {
        return;
    };
    let tmp = format!("/tmp/nn_hang_{}.bin", std::process::id());
    if std::fs::write(&tmp, input).is_err() {
        eprintln!("==HANG== diagnosis failed: cannot write {}", tmp);
        return;
    }
    let out = std::process::Command::new("/proc/self/exe")
        .args(["-b", BIN_PATH.as_str(), "-i", tmp.as_str()])
        .env("NN_HANG_DIAG", &mode)
        .env_remove("NN_TIMEOUT_MS")
        .env_remove("SF_TIMEOUT_MS")
        .output();
    let _ = std::fs::remove_file(&tmp);
    match out {
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr);
            match err.lines().find(|l| l.starts_with("==HANG== ")) {
                Some(l) => eprintln!("{}", l),
                None => eprintln!("==HANG== diagnosis produced no signature ({})", o.status),
            }
        }
        Err(e) => eprintln!("==HANG== diagnosis failed: {}", e),
    }
}
