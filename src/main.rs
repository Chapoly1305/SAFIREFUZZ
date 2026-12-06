#![allow(clippy::missing_safety_doc)]
#![feature(core_intrinsics)]
#![feature(start)]
#![feature(const_btree_new)]
#![feature(unchecked_math)]
#![feature(naked_functions)]
#![feature(map_first_last)]
#![feature(asm_sym)]
#![feature(asm_const)]
#![feature(slice_internals)]

pub mod asan;
#[macro_use]
pub mod nn_profile;
pub mod engine;
pub mod handlers;
pub mod hang;
pub mod harness;
pub mod signals;
#[macro_use]
pub mod utils;

use clap::{App, Arg};
use std::fs::metadata;
use std::fs::File;
use std::io::Read;
#[cfg(feature = "full_trace")]
use std::io::Write;
use std::time::SystemTime;
use std::{env, fs, path::PathBuf};
use svd_parser as svd;

use libafl::{
    bolts::{
        launcher::Launcher,
        os::Cores,
        shmem::{ShMemProvider, StdShMemProvider},
        AsSlice,
    },
    events::EventConfig,
    inputs::{BytesInput, HasTargetBytes},
    monitors::MultiMonitor,
    state::StdState,
    Error,
};

#[start]
pub fn main(_: isize, _: *const *const u8) -> isize {
    let options = App::new("SAFIREFUZZ")
        .version("1.0.0")
        .author("Lukas S. <@pr0me>")
        .about("efficient ARM firmware rehosting and fuzzing.")
        .arg(
            Arg::with_name("binary")
                .short("b")
                .long("binary")
                .value_name("BIN")
                .help("Sets path firmware binary to be loaded")
                .required(true)
                .takes_value(true),
        )
        .arg(
            Arg::with_name("input")
                .short("i")
                .long("input_file")
                .value_name("INPUT")
                .help("Specifies path to input file/directory")
                .required(false)
                .takes_value(true),
        )
        .arg(
            Arg::with_name("svd-file")
                .short("svd")
                .long("svd-file")
                .value_name("SVD")
                .help("Specifies path to svd profile")
                .required(false)
                .takes_value(true),
        )
        .arg(
            Arg::with_name("token-file")
                .short("t")
                .long("token-file")
                .value_name("TOKENS")
                .help("Specifies path to file with token dictionary")
                .required(false)
                .takes_value(true),
        )
        .arg(
            Arg::with_name("broker-port")
                .short("p")
                .long("broker-port")
                .value_name("PORT")
                .help("Specifies the port the LibAFL broker is running on (default: 1337)")
                .required(false)
                .takes_value(true),
        )
        .arg(
            Arg::with_name("cores")
                .short("c")
                .long("cores")
                .value_name("CORES")
                .help("Specifies the CPU IDs used for fuzzing, e.g., '1,2-4,6' or 'all'")
                .required(false)
                .takes_value(true),
        )
        .arg(
            Arg::with_name("executions")
                .short("n")
                .long("num_executions")
                .value_name("N")
                .help("Number of Executions in File mode")
                .required(false)
                .takes_value(true),
        )
        .arg(
            Arg::with_name("fuzz")
                .short("f")
                .long("fuzz")
                .help("Starts as fuzzer")
                .required(false),
        )
        .get_matches();

    let bin_path = options.value_of("binary").unwrap();
    let mut f_bin = File::open(bin_path).expect("Failed to open input file");

    let svd_opt = options.value_of("svd-file");
    if let Some(svd_val) = svd_opt {
        let svd_path = svd_val;
        let xml = &mut String::new();
        File::open(svd_path)
            .expect("Failed to open svd file")
            .read_to_string(xml)
            .expect("Failed to read svd file.");
        println!("{:#x?}", svd::parse(xml));
    }

    unsafe {
        f_bin
            .read_to_end(&mut engine::BINARY)
            .expect("Failed to read input file");

        // executes single runs on specified input
        if !options.is_present("fuzz") {
            let input_opt = options.value_of("input");
            let num_execs =
                // usize::from_str_radix(options.value_of("executions").unwrap_or("1"), 10).unwrap();
                options.value_of("executions").unwrap_or("1").parse::<usize>().unwrap();

            if let Some(input_val) = input_opt {
                engine::init(&engine::BINARY).unwrap();
                // hang signature / engine timeout in single-input mode (wiki EMU-3077)
                hang::init_single_input(bin_path);

                let input_path = input_val;
                let md = metadata(input_path).unwrap();

                if md.is_file() {
                    engine::FUZZ_INPUT.clear();
                    let mut f_in = File::open(input_path).expect("Failed to open input file");
                    f_in.read_to_end(&mut engine::FUZZ_INPUT)
                        .expect("Failed to read corpus file");
                    engine::FUZZ_LEN = engine::FUZZ_INPUT.len() as _;

                    println!(
                        "[*] Accepted fuzz input from file (len: {})",
                        engine::FUZZ_LEN
                    );

                    #[cfg(feature = "full_trace")]
                    let mut cov = engine::COV_AREA_PTR[0..512].to_owned();

                    engine::START_TIME = SystemTime::now();
                    for n in 0..num_execs {
                        if n % 8192 == 0 {
                            println!(
                                "exec/s: {}",
                                engine::NUM_EXECS as f32
                                    / engine::START_TIME.elapsed().unwrap().as_secs_f32()
                            );
                            engine::START_TIME = SystemTime::now();
                            engine::NUM_EXECS = 0;
                        }

                        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                        hang::arm_timer();
                        let ret = engine::start_execution(engine::ENTRY, &engine::FUZZ_INPUT[..]);
                        hang::disarm_timer();
                        if ret == 3 {
                            println!("[!] Timeout reported");
                        } else if ret == 1 {
                            println!("[!] Crash reported");
                        }
                        hang::after_run(ret, &engine::FUZZ_INPUT[..]);
                        engine::NUM_EXECS += 1;

                        #[cfg(feature = "full_trace")]
                        if n > 0 {
                            if &engine::COV_AREA_PTR[0..512] != cov {
                                println!("MISMATCH");
                                // panic!();
                            }
                            if engine::TRACE != engine::LAST_TRACE {
                                let mut f = File::create("mismatch_trace.dump")
                                    .expect("Unable to create file");
                                for i in &engine::TRACE {
                                    writeln!(f, "{:#x}", i).unwrap();
                                }
                                let mut f =
                                    File::create("last_trace.dump").expect("Unable to create file");
                                for i in &engine::LAST_TRACE {
                                    writeln!(f, "{:#x}", i).unwrap();
                                }
                                std::process::abort();
                            }
                        } else {
                            // save coverage data from first execution
                            cov = engine::COV_AREA_PTR[0..512].to_vec();
                        }
                    }
                    println!(
                        "exec/s: {}",
                        engine::NUM_EXECS as f32
                            / engine::START_TIME.elapsed().unwrap().as_secs_f32()
                    );
                    println!(
                        "[i] COV HASH: {:#x}",
                        utils::calculate_hash(&engine::COV_AREA_PTR)
                    );
                } else {
                    let paths = fs::read_dir(input_path).unwrap();
                    println!("[+] Executing Inputs from Directory {}", input_path);
                    let mut curr_path: PathBuf;
                    for p in paths {
                        curr_path = p.unwrap().path();
                        let md = metadata(&curr_path).unwrap();
                        if md.is_dir() {
                            println!(
                                "[!] Skipping directory {}: This function does not recurse.",
                                curr_path.display()
                            );
                            continue;
                        }

                        engine::FUZZ_INPUT.clear();
                        let mut f_in = File::open(&curr_path).expect("Failed to open input file");
                        f_in.read_to_end(&mut engine::FUZZ_INPUT)
                            .expect("Failed to read corpus file");
                        engine::FUZZ_LEN = engine::FUZZ_INPUT.len() as _;
                        println!(
                            "[+] Accepted fuzz input from file {:?} (len: {})",
                            curr_path,
                            engine::FUZZ_LEN
                        );
                        engine::START_TIME = SystemTime::now();
                        for _ in 0..num_execs {
                            if engine::NUM_EXECS % 8192 == 0 {
                                println!(
                                    "exec/s: {}",
                                    engine::NUM_EXECS as f32
                                        / engine::START_TIME.elapsed().unwrap().as_secs_f32()
                                );
                                engine::START_TIME = SystemTime::now();
                                engine::NUM_EXECS = 0;
                            }
                            hang::arm_timer();
                            let ret =
                                engine::start_execution(engine::ENTRY, &engine::FUZZ_INPUT[..]);
                            hang::disarm_timer();
                            if ret == 3 {
                                println!("[!] Timeout reported");
                            } else if ret == 1 {
                                println!("[!] Crash reported");
                            }
                            hang::after_run(ret, &engine::FUZZ_INPUT[..]);
                            engine::NUM_EXECS += 1;
                        }
                        println!(
                            "exec/s: {}",
                            engine::NUM_EXECS as f32
                                / engine::START_TIME.elapsed().unwrap().as_secs_f32()
                        );
                        println!(
                            "[i] COV HASH: {:#x}",
                            utils::calculate_hash(&engine::COV_AREA_PTR)
                        );
                    }
                }
            }

            return 0;
        }
    }

    let broker_port: u16 = if options.is_present("broker-port") {
        options
            .value_of("broker-port")
            .unwrap()
            .parse::<u16>()
            .unwrap()
    } else {
        1337
    };

    let cores: Cores = if options.is_present("cores") {
        println!("{:?}", options.value_of("cores"));
        Cores::from_cmdline(options.value_of("cores").unwrap()).unwrap()
    } else {
        Cores::from(vec![2_usize, 3_usize])
    };

    println!(
        "Workdir: {:?}",
        env::current_dir().unwrap().to_string_lossy().to_string()
    );

    let shmem_provider = StdShMemProvider::new().expect("Failed to init shared memory");
    let monitor = MultiMonitor::new(|s| println!("{}", s));

    let input_opt = options.value_of("input");
    let input_dir: &str;
    if let Some(input_val) = input_opt {
        input_dir = input_val;
        let md = metadata(input_dir).expect("Failed to read specified Input directory");
        if !md.is_dir() {
            panic!("Specified Input Option does not seem to be a directory")
        }
        println!("[!] {}", input_dir);
    } else {
        input_dir = "./corpus";
    }

    // shared near-native fuzz client (nn_profile.rs, identical in the Khost fork, wiki EMU-3069)
    let token_file = options.value_of("token-file");
    let mut run_client = |state: Option<StdState<_, _, _, _, _>>, restarting_mgr, core: usize| {
        nn_fuzz_client!(
            state,
            restarting_mgr,
            core,
            unsafe { &mut engine::COV_AREA_PTR[..] },
            engine::MAP_SIZE,
            |input: &BytesInput| {
                let target = input.target_bytes();
                let buf = target.as_slice();
                nn_profile::exit_kind(unsafe { engine::start_execution(engine::ENTRY, buf) } as i32)
            },
            input_dir,
            env::current_dir().unwrap(),
            token_file,
            {
                println!("[*] STARTING FUZZER");
                unsafe {
                    engine::init(&engine::BINARY).unwrap();
                }
            }
        )
    };

    match Launcher::builder()
        .shmem_provider(shmem_provider)
        .configuration(EventConfig::from_name("default"))
        .monitor(monitor)
        .run_client(&mut run_client)
        .cores(&cores)
        .broker_port(broker_port)
        .stdout_file(nn_profile::client_stdout())
        .build()
        .launch()
    {
        Ok(()) => (),
        Err(Error::ShuttingDown) => println!("Fuzzing stopped by user. Good bye."),
        Err(err) => panic!("Failed to run launcher: {:?}", err),
    }

    0
}
