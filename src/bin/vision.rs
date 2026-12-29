#![no_std]
#![no_main]

use esp_hal::{clock::CpuClock, time::Instant, usb_serial_jtag::UsbSerialJtag};
use tinyml_mcunet::{
    input_buffer, model_bytes, run_dispatched, run_preloaded, run_profiled, Dot, Scalar,
    ARENA_BYTES, CLASSES, OPERATOR_COUNT, WEIGHT_BYTES,
};
#[path = "vision/measure.rs"]
mod measure;
#[cfg(feature = "vision-polygeist")]
mod compiled_add {
    include!(concat!(env!("OUT_DIR"), "/residual.rs"));
}
use esp_hal::system::{CpuControl, Stack};
static mut APP_STACK: Stack<16384> = Stack::new();
const PROFILE_LEN: usize = 8 + CLASSES + 5 * OPERATOR_COUNT;
const BENCH_LEN: usize = PROFILE_LEN + 4 * measure::COUNTERS;

// 4 normal, P profile, S scalar, F flash weights, D dual Rust,
// V single-core mixed ESP-NN/Rust, B dual-core mixed ESP-NN/Rust.
const MODES: &[u8] = if cfg!(feature = "vision-rust-mlir") {
    b"4PSFDVBHLREMUWT"
} else if cfg!(feature = "vision-polygeist") {
    b"4PSFDVBHL"
} else {
    b"4PSFDVB"
};

// The S3 HAL/linker leaves 0x3fcf0000..0x3fd00000 out of the application's
// static RAM, so this experiment can grow D-cache without moving app data.
// Run only at boot, before PSRAM is populated or the second core is started.
#[cfg(feature = "vision-cache64")]
#[esp_hal::ram]
fn cache64() {
    unsafe extern "C" {
        fn Cache_Suspend_DCache();
        fn rom_config_data_cache_mode(size: u32, ways: u8, line: u8);
        fn Cache_Invalidate_DCache_All();
        fn Cache_Resume_DCache(param: u32);
    }
    unsafe {
        Cache_Suspend_DCache();
        rom_config_data_cache_mode(
            0x10000,
            8,
            if cfg!(feature = "vision-cacheline64") {
                64
            } else {
                32
            },
        );
        Cache_Invalidate_DCache_All();
        Cache_Resume_DCache(0);
    }
}

fn sample_read(bytes: &[u8]) -> u32 {
    let mut buf = [0u8; 4096];
    let start = Instant::now();
    for chunk in bytes.chunks(buf.len()) {
        buf[..chunk.len()].copy_from_slice(chunk);
        core::hint::black_box(&buf[..chunk.len()]);
    }
    start.elapsed().as_micros() as u32
}

fn hardware_info(psram_bytes: usize, model: &[u8]) -> [u8; 28] {
    use esp_hal::xtensa_lx::timer::get_cycle_count;
    let wall = Instant::now();
    let cycles = get_cycle_count();
    while wall.elapsed().as_micros() < 2000 {
        core::hint::spin_loop();
    }
    let mhz = get_cycle_count().wrapping_sub(cycles) / wall.elapsed().as_micros() as u32;
    // EXTMEM_DCACHE_CTRL_REG: size bit 2 and block-size bits 3..4.
    let ctrl = unsafe { core::ptr::read_volatile(0x600c_4000 as *const u32) };
    let cache_bytes = if ctrl & 4 == 0 { 32768 } else { 65536 };
    let cache_line = 16 << ((ctrl >> 3) & 3);
    let info = [
        mhz,
        psram_bytes as u32,
        cache_bytes,
        cache_line,
        sample_read(model),
        sample_read(model_bytes()),
    ];
    let mut response = [0; 28];
    response[..4].copy_from_slice(b"MCUI");
    for (dst, val) in response[4..].chunks_exact_mut(4).zip(info) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
    response
}

esp_bootloader_esp_idf::esp_app_desc!();

struct Vector;
impl Dot for Vector {
    fn dot(w: &[u8], x: &[i8]) -> i32 {
        esp32_crnn::s3_dot(w, x).unwrap_or_else(|| Scalar::dot(w, x))
    }
}

#[esp_hal::main]
fn main() -> ! {
    let p = esp_hal::init(
        esp_hal::Config::default()
            .with_cpu_clock(CpuClock::max())
            .with_psram(esp_hal::psram::PsramConfig {
                ram_frequency: esp_hal::psram::SpiRamFreq::Freq80m,
                core_clock: esp_hal::psram::SpiTimingConfigCoreClock::SpiTimingConfigCoreClock160m,
                ..Default::default()
            }),
    );
    #[cfg(feature = "vision-cache64")]
    cache64();
    let (ptr, size) = esp_hal::psram::psram_raw_parts(&p.PSRAM);
    assert!(size >= ARENA_BYTES + WEIGHT_BYTES);
    // These are the only allocations from PSRAM. Both regions start on 16-byte boundaries.
    let (tmp, model) = unsafe {
        (
            core::slice::from_raw_parts_mut(ptr.cast::<i8>(), ARENA_BYTES),
            &mut *ptr.add(ARENA_BYTES).cast::<[u8; WEIGHT_BYTES]>(),
        )
    };
    model.copy_from_slice(model_bytes());
    let mut usb = UsbSerialJtag::new(p.USB_DEVICE);
    let mut i = 0;
    let mut empty_since: Option<Instant> = None;
    const MAGIC: &[u8; 4] = b"MCU4";
    let mut mode = b'4';
    let mut cpu = CpuControl::new(p.CPU_CTRL);
    let mut worker = None;
    loop {
        if let Ok(b) = usb.read_byte() {
            if let Some(empty) = empty_since.take() {
                if empty.elapsed().as_millis() > 2000 {
                    i = 0;
                }
            }
            if i < MAGIC.len() {
                if i == 3 && b == b'I' {
                    i = 0;
                    let _ = usb.write(&hardware_info(size, model));
                    continue;
                }
                if i == 3 {
                    mode = b;
                }
                i = if b == MAGIC[i] || (i == 3 && MODES.contains(&mode)) {
                    i + 1
                } else {
                    usize::from(b == MAGIC[0])
                };
                continue;
            }
            let buf = input_buffer(tmp).unwrap();
            buf[i - MAGIC.len()] = (i16::from(b) - 128) as i8;
            i += 1;
            if i != MAGIC.len() + buf.len() {
                continue;
            }
            i = 0;
            let fast_default = mode == b'4' && cfg!(feature = "vision-vendor");
            let compiled = matches!(mode, b'H' | b'L' | b'R' | b'E' | b'M' | b'U' | b'W' | b'T');
            let dual = matches!(mode, b'D' | b'B') || compiled || fast_default;
            let vendor = matches!(mode, b'V' | b'B') || compiled || fast_default;
            if dual && worker.is_none() {
                // The worker is launched once and the guard lives as long as main.
                let stack = unsafe { &mut *core::ptr::addr_of_mut!(APP_STACK) };
                worker = Some(cpu.start_app_core(stack, || measure::worker()).unwrap());
            }
            measure::clear();
            let start = Instant::now();
            let mut out = [0; BENCH_LEN];
            let mut last = start;
            let trace = |index, kind| {
                let now = Instant::now();
                let offset = 8 + CLASSES + 5 * index;
                out[offset] = kind as u8;
                out[offset + 1..offset + 5]
                    .copy_from_slice(&(last.elapsed().as_micros() as u32).to_le_bytes());
                last = now;
            };
            let scores = match mode {
                b'4' if !fast_default => run_preloaded::<Vector>(tmp, model),
                b'P' => run_profiled::<Vector>(tmp, model, trace),
                b'S' => run_profiled::<Scalar>(tmp, model, trace),
                b'F' => run_profiled::<Vector>(tmp, model_bytes(), trace),
                b'4' => {
                    run_dispatched(tmp, model, |w| measure::execute(w, dual, vendor), |_, _| {})
                }
                #[cfg(feature = "vision-polygeist")]
                _ if compiled => tinyml_mcunet::run_with_residual(
                    tmp,
                    model,
                    |w| measure::execute(w, dual, vendor),
                    |a| {
                        assert!(compiled_add::residual(mode, a));
                        true
                    },
                    trace,
                ),
                _ => run_dispatched(tmp, model, |w| measure::execute(w, dual, vendor), trace),
            }
            .unwrap();
            out[..3].copy_from_slice(b"MCU");
            out[3] = mode;
            out[4..8].copy_from_slice(&(start.elapsed().as_micros() as u32).to_le_bytes());
            for (dst, &x) in out[8..8 + CLASSES].iter_mut().zip(scores) {
                *dst = x as u8;
            }
            for (dst, val) in out[PROFILE_LEN..].chunks_exact_mut(4).zip(measure::read()) {
                dst.copy_from_slice(&val.to_le_bytes());
            }
            let len = match mode {
                b'4' => 8 + CLASSES,
                b'P' => PROFILE_LEN,
                _ => BENCH_LEN,
            };
            let _ = usb.write(&out[..len]);
        } else if i != 0 && empty_since.is_none() {
            // Infer inter-packet gaps without sampling the wall clock on every byte.
            empty_since = Some(Instant::now());
        }
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
