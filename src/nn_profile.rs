//! Near-native fuzz profile (wiki EMU-3069), byte-identical in the SAFIREFUZZ and Khost forks.
//!
//! Both engines run the same LibAFL 0.7.1 fuzz client, built by `nn_fuzz_client!`. Only the
//! coverage map (the engine's own instrumentation) and the harness closure (the engine's own
//! run call) differ.
//! * mutation: `StdScheduledMutator(havoc_mutations + tokens_mutations)` in one
//!   `StdMutationalStage`; tokens from `-t` when given;
//! * scheduler: `IndexesLenTimeMinimizerScheduler(QueueScheduler)`;
//! * observer: `HitcountsMapObserver` over the engine map, plus `TimeObserver`;
//! * corpus feedback: `MaxMapFeedback` (tracking indexes) or `TimeFeedback`;
//! * objective: a crash that sets a new entry in its own `crash_edges` map, or a timeout that
//!   sets a new entry in its own `timeout_edges` map (AFL-style deduplication with one virgin map
//!   per class; nn-profile-1 shared one map, so a hang saved first hid every later crash on the
//!   same path, wiki EMU-3506). Hard sanitizer reports end the run as a crash, also when the run
//!   then times out. New sanitizer sites are added to the coverage map by both runtimes, so a new
//!   report site is a new crash edge;
//! * timeout: `NN_TIMEOUT_MS` (default 1000) for both the engine's own timer and the
//!   `TimeoutExecutor`;
//! * RNG: `NN_SEED` + core id; without `NN_SEED`, `current_nanos()` (printed either way).
//!
//! Sanitizer switches, read by each engine's runtime with the same names and defaults:
//! `NN_ASAN` (default 1), `NN_ASAN_HALT`, `NN_ASAN_SOFT_CRASH`, `NN_ASAN_NOCOV` (default 0),
//! `NN_ASAN_IGNORE` (comma-separated hex PCs). Older `SF_*` / `KHOST_*` names are still read as
//! fallbacks.
//!
//! Added by wiki EMU-3074..3077 (same names and defaults in both runtimes):
//! * `NN_ASAN_ALLOC` = `pool` (default: keep the firmware's own pool allocator, shadow rebuilt in
//!   the alloc/free hooks) or `replace` (the hooks serve requests from a sanitizer-owned arena with
//!   left/right redzones and a FIFO quarantine; changes the memory layout relative to the device,
//!   for bug finding only, not for reproducing layout-dependent exploit chains);
//! * `NN_ASAN_REDZONE` = redzone bytes on each side of a block in `replace` mode (default 16);
//! * `NN_ASAN_QUARANTINE` = quarantine size in bytes in `replace` mode (default 4096);
//! * `NN_HANG_SIG` (default 1): on a timeout, print a stable hang signature (stuck-loop PCs and
//!   the call stack) so hangs cluster;
//! * `NN_WDT_INSNS` (default 0 = off): watchdog oracle; a run that executes this many guest
//!   instructions (or basic blocks, per engine; disclosed in the wiki) without a write of the
//!   reload value to an nRF52 `WDT->RR[n]` register is reported as `wdt-starve`.

use libafl::executors::ExitKind;

/// sha256 of this file is recorded in the wiki: both forks must carry the same bytes
pub const PROFILE_ID: &str = "nn-profile-2";

fn env_any(names: &[&str]) -> Option<String> {
    names.iter().find_map(|n| std::env::var(n).ok())
}

/// `NN_TIMEOUT_MS`, then SAFIREFUZZ's older `SF_TIMEOUT_MS`, else 1000 ms
pub fn timeout_ms() -> u64 {
    env_any(&["NN_TIMEOUT_MS", "SF_TIMEOUT_MS"])
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000)
}

/// RNG seed of one client: `NN_SEED` + core id, else the clock
pub fn seed(core: usize) -> u64 {
    let s = match std::env::var("NN_SEED").ok().and_then(|v| v.parse::<u64>().ok()) {
        Some(v) => v.wrapping_add(core as u64),
        None => libafl::bolts::current_nanos(),
    };
    println!("[nn] {} core {} seed {}", PROFILE_ID, core, s);
    s
}

/// Client stdout for the Launcher: `NN_CLIENT_STDOUT` unset = /dev/null, "-" = inherit, else path
pub fn client_stdout() -> Option<&'static str> {
    match std::env::var("NN_CLIENT_STDOUT") {
        Err(_) => Some("/dev/null"),
        Ok(v) if v == "-" => None,
        Ok(v) => Some(Box::leak(v.into_boxed_str())),
    }
}

/// Engine return code -> ExitKind, same in both engines: 0 ok, 3 timeout, anything else a crash
pub fn exit_kind(ret: i32) -> ExitKind {
    match ret {
        0 => ExitKind::Ok,
        3 => ExitKind::Timeout,
        _ => ExitKind::Crash,
    }
}

/// The shared fuzz client. Arguments: restarted state, event manager, core id, the engine's
/// coverage map slice (`&'static mut [u8]`), its length as a const, the harness closure
/// `|&BytesInput| -> ExitKind`, the initial-corpus dir, the work dir (queue/ and crashes/ are
/// created in it), the optional token file, and a block run once before the corpus is loaded
/// (engine init).
#[macro_export]
macro_rules! nn_fuzz_client {
    ($state:expr, $mgr:expr, $core:expr, $map:expr, $map_size:expr, $harness:expr,
     $corpus_dir:expr, $work_dir:expr, $token_file:expr, $init:block) => {{
        use ::libafl::bolts::tuples::{tuple_list, Merge};
        // libafl's feedback_* macros recurse through their unqualified names
        use ::libafl::{feedback_and_fast, feedback_or, feedback_or_fast};
        use ::libafl::corpus::Corpus;
        use ::libafl::fuzzer::Fuzzer;
        use ::libafl::state::{HasCorpus, HasMetadata};
        let mut mgr = $mgr;
        let work_dir: ::std::path::PathBuf = $work_dir;
        let edges_observer = ::libafl::observers::HitcountsMapObserver::new(
            ::libafl::observers::ConstMapObserver::<_, { $map_size }>::new("edges", $map),
        );
        let time_observer = ::libafl::observers::TimeObserver::new("time");
        let feedback_state = ::libafl::feedbacks::MapFeedbackState::with_observer(&edges_observer);
        let feedback = feedback_or!(
            ::libafl::feedbacks::MaxMapFeedback::new_tracking(&feedback_state, &edges_observer, true, false),
            ::libafl::feedbacks::TimeFeedback::new_with_observer(&time_observer)
        );
        // one dedup map per objective class (nn-profile-2, wiki EMU-3506)
        let crash_state = ::libafl::feedbacks::MapFeedbackState::new("crash_edges", $map_size);
        let timeout_state = ::libafl::feedbacks::MapFeedbackState::new("timeout_edges", $map_size);
        let objective = feedback_or_fast!(
            feedback_and_fast!(
                ::libafl::feedbacks::CrashFeedback::new(),
                ::libafl::feedbacks::MaxMapFeedback::new(&crash_state, &edges_observer)
            ),
            feedback_and_fast!(
                ::libafl::feedbacks::TimeoutFeedback::new(),
                ::libafl::feedbacks::MaxMapFeedback::new(&timeout_state, &edges_observer)
            )
        );
        let mut state = $state.unwrap_or_else(|| {
            ::libafl::state::StdState::new(
                ::libafl::bolts::rands::StdRand::with_seed($crate::nn_profile::seed($core)),
                ::libafl::corpus::OnDiskCorpus::new(work_dir.join("queue")).unwrap(),
                ::libafl::corpus::OnDiskCorpus::new(work_dir.join("crashes")).unwrap(),
                tuple_list!(feedback_state, crash_state, timeout_state),
            )
        });
        let token_file: Option<&str> = $token_file;
        if let Some(t) = token_file {
            if state.metadata().get::<::libafl::mutators::Tokens>().is_none() {
                println!("[nn] tokens from {}", t);
                state.add_metadata(::libafl::mutators::Tokens::from_file(::std::path::Path::new(t))?);
            }
        }
        let mutator = ::libafl::mutators::scheduled::StdScheduledMutator::new(
            ::libafl::mutators::scheduled::havoc_mutations()
                .merge(::libafl::mutators::scheduled::tokens_mutations()),
        );
        let mut stages = tuple_list!(::libafl::stages::mutational::StdMutationalStage::new(mutator));
        let scheduler = ::libafl::schedulers::IndexesLenTimeMinimizerScheduler::new(
            ::libafl::schedulers::QueueScheduler::new(),
        );
        let mut fuzzer = ::libafl::fuzzer::StdFuzzer::new(scheduler, feedback, objective);
        let mut harness = $harness;
        let timeout_ms = $crate::nn_profile::timeout_ms();
        let mut executor = ::libafl::executors::TimeoutExecutor::new(
            ::libafl::executors::inprocess::InProcessExecutor::new(
                &mut harness,
                tuple_list!(edges_observer, time_observer),
                &mut fuzzer,
                &mut state,
                &mut mgr,
            )?,
            ::core::time::Duration::from_millis(timeout_ms),
        );
        $init
        if state.corpus().count() < 1 {
            let dirs = [::std::path::PathBuf::from($corpus_dir)];
            state
                .load_initial_inputs_forced(&mut fuzzer, &mut executor, &mut mgr, &dirs)
                .unwrap_or_else(|_| panic!("Failed to load initial corpus at {:?}", dirs));
            println!("[nn] imported {} inputs", state.corpus().count());
        }
        println!("[nn] {} timeout {} ms: fuzzing", $crate::nn_profile::PROFILE_ID, timeout_ms);
        fuzzer.fuzz_loop(&mut stages, &mut executor, &mut state, &mut mgr)?;
        Ok(())
    }};
}
