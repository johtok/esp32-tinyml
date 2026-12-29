#![no_std]
#![no_main]

use core::fmt::Write;
use esp32_crnn::{audio, INPUT, PARAMETERS};
use esp_hal::{clock::CpuClock, time::Instant, usb_serial_jtag::UsbSerialJtag, Blocking};

esp_bootloader_esp_idf::esp_app_desc!();
type Usb = UsbSerialJtag<'static, Blocking>;

#[cfg(feature = "c3")]
fn initialize() -> Usb {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    UsbSerialJtag::new(p.USB_DEVICE)
}

#[cfg(feature = "c3")]
fn infer(packet: &Packet) -> ([i32; 3], u64) {
    let start = Instant::now();
    let logits = esp32_crnn::classify(&packet.features());
    (logits, start.elapsed().as_micros())
}

fn reply(usb: &mut Usb, ([a, b, c], us): ([i32; 3], u64)) {
    let class = if a >= b && a >= c {
        0
    } else if b >= c {
        1
    } else {
        2
    };
    let chip = if cfg!(feature = "c3") {
        "c3-rtic"
    } else {
        "s3-hal"
    };
    struct Line {
        data: [u8; 96],
        n: usize,
    }
    impl Write for Line {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            let end = self.n + s.len();
            self.data
                .get_mut(self.n..end)
                .ok_or(core::fmt::Error)?
                .copy_from_slice(s.as_bytes());
            self.n = end;
            Ok(())
        }
    }
    let mut line = Line {
        data: [0; 96],
        n: 0,
    };
    if writeln!(line, "CRNN {chip} {PARAMETERS} {class} {a} {b} {c} {us}").is_ok() {
        let _ = usb.write(&line.data[..line.n]);
    }
}

struct Packet {
    data: [u8; audio::PCM_BYTES],
    kind: u8,
}

impl Packet {
    fn features(&self) -> [i8; INPUT] {
        if self.kind == b'P' {
            audio::features(&self.data)
        } else {
            core::array::from_fn(|i| self.data[i] as i8)
        }
    }
}

struct Parser {
    packet: Packet,
    pos: usize,
    last: Option<Instant>,
}

impl Parser {
    fn new() -> Self {
        Self {
            packet: Packet {
                data: [0; audio::PCM_BYTES],
                kind: b'N',
            },
            pos: 0,
            last: None,
        }
    }

    fn byte(&mut self, b: u8) -> Option<&Packet> {
        const MAGIC: &[u8] = b"CRNN";
        let now = Instant::now();
        if self.last.is_none_or(|t| t.elapsed().as_millis() > 500) {
            self.pos = 0;
        }
        self.last = Some(now);
        if self.pos < MAGIC.len() {
            let suffix = self.pos == 3 && matches!(b, b'N' | b'F' | b'P');
            if suffix {
                self.packet.kind = b;
            }
            self.pos = if b == MAGIC[self.pos] || suffix {
                self.pos + 1
            } else {
                usize::from(b == MAGIC[0])
            };
        } else if self.packet.kind != b'P' && b > 127 {
            self.pos = 0;
        } else {
            self.packet.data[self.pos - MAGIC.len()] = b;
            self.pos += 1;
            let len = if self.packet.kind == b'P' {
                audio::PCM_BYTES
            } else {
                INPUT
            };
            if self.pos == MAGIC.len() + len {
                self.pos = 0;
                return Some(&self.packet);
            }
        }
        None
    }
}

#[cfg(feature = "c3")]
#[rtic::app(device = esp32c3, dispatchers = [FROM_CPU_INTR0])]
mod app {
    use super::*;

    #[shared]
    struct Shared {
        usb: Usb,
    }
    #[local]
    struct Local {}

    #[init]
    fn init(_: init::Context) -> (Shared, Local) {
        (Shared { usb: initialize() }, Local {})
    }

    #[idle(shared = [usb])]
    fn idle(mut cx: idle::Context) -> ! {
        let mut parser = Parser::new();
        loop {
            if let Some(packet) = cx
                .shared
                .usb
                .lock(|usb| usb.read_byte().ok())
                .and_then(|b| parser.byte(b))
            {
                let _ = run::spawn(Packet {
                    data: packet.data,
                    kind: packet.kind,
                });
            }
        }
    }

    #[task(priority = 1, shared = [usb])]
    async fn run(mut cx: run::Context, packet: Packet) {
        let result = infer(&packet);
        cx.shared.usb.lock(|usb| reply(usb, result));
    }
}

#[cfg(feature = "s3")]
#[esp_hal::main]
fn main() -> ! {
    use esp32_crnn::dual;
    use esp_hal::system::{CpuControl, Stack};
    static mut APP_STACK: Stack<8192> = Stack::new();
    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    #[cfg(feature = "s3-psram")]
    let config = config.with_psram(esp_hal::psram::PsramConfig {
        ram_frequency: esp_hal::psram::SpiRamFreq::Freq80m,
        core_clock: esp_hal::psram::SpiTimingConfigCoreClock::SpiTimingConfigCoreClock160m,
        ..Default::default()
    });
    let p = esp_hal::init(config);
    #[cfg(not(feature = "s3-psram"))]
    let staged = None;
    #[cfg(feature = "s3-psram")]
    let staged = {
        let (ptr, size) = esp_hal::psram::psram_raw_parts(&p.PSRAM);
        if size >= esp32_crnn::WEIGHTS_BYTES {
            // No other consumer owns PSRAM in this firmware.
            dual::stage_weights(unsafe {
                core::slice::from_raw_parts_mut(ptr, esp32_crnn::WEIGHTS_BYTES)
            })
        } else {
            None
        }
    };
    let mut cpu = CpuControl::new(p.CPU_CTRL);
    let _core = cpu
        .start_app_core(unsafe { &mut *core::ptr::addr_of_mut!(APP_STACK) }, || {
            dual::worker()
        })
        .unwrap();
    let mut usb = UsbSerialJtag::new(p.USB_DEVICE);
    let mut parser = Parser::new();
    loop {
        if let Some(packet) = usb.read_byte().ok().and_then(|b| parser.byte(b)) {
            let start = Instant::now();
            let logits = dual::classify(
                &packet.features(),
                if packet.kind == b'F' { None } else { staged },
            );
            reply(&mut usb, (logits, start.elapsed().as_micros()));
        }
    }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
