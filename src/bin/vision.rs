#![no_std]
#![no_main]

use esp_hal::{clock::CpuClock, time::Instant, usb_serial_jtag::UsbSerialJtag};
use tinyml_mcunet::{
    input_buffer, model_bytes, run_preloaded, run_profiled, Dot, Scalar, ARENA_BYTES, CLASSES,
    OPERATOR_COUNT, WEIGHT_BYTES,
};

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
    let mut last = Instant::now();
    const MAGIC: &[u8; 4] = b"MCU4";
    let mut profile = false;
    loop {
        if let Ok(b) = usb.read_byte() {
            if last.elapsed().as_millis() > 2000 {
                i = 0;
            }
            last = Instant::now();
            if i < MAGIC.len() {
                if i == 3 {
                    profile = b == b'P';
                }
                i = if b == MAGIC[i] || (i == 3 && profile) {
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
            let start = Instant::now();
            let mut out = [0; 8 + CLASSES + 5 * OPERATOR_COUNT];
            let scores = if profile {
                let mut last = start;
                run_profiled::<Vector>(tmp, model, |index, kind| {
                    let now = Instant::now();
                    let offset = 8 + CLASSES + 5 * index;
                    out[offset] = kind as u8;
                    out[offset + 1..offset + 5]
                        .copy_from_slice(&(last.elapsed().as_micros() as u32).to_le_bytes());
                    last = now;
                })
                .unwrap()
            } else {
                run_preloaded::<Vector>(tmp, model).unwrap()
            };
            out[..4].copy_from_slice(if profile { b"MCUP" } else { MAGIC });
            out[4..8].copy_from_slice(&(start.elapsed().as_micros() as u32).to_le_bytes());
            for (dst, &x) in out[8..8 + CLASSES].iter_mut().zip(scores) {
                *dst = x as u8;
            }
            let _ = usb.write(if profile { &out } else { &out[..8 + CLASSES] });
        }
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
