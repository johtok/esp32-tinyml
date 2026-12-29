use super::Vector;
use core::{
    hint::spin_loop,
    ptr,
    sync::atomic::{AtomicPtr, AtomicU32, Ordering},
};
use esp_hal::time::Instant;
use tinyml_mcunet::ConvWork;

struct Job<'a> {
    work: Option<ConvWork<'a>>,
    vendor: bool,
}
static MAIL: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static C0: AtomicU32 = AtomicU32::new(0);
static C1: AtomicU32 = AtomicU32::new(0);
static PW: AtomicU32 = AtomicU32::new(0);
static DW: AtomicU32 = AtomicU32::new(0);
static SPLIT: AtomicU32 = AtomicU32::new(0);
static RGB: AtomicU32 = AtomicU32::new(0);
pub const COUNTERS: usize = 6;

pub fn clear() {
    for c in [&C0, &C1, &PW, &DW, &SPLIT, &RGB] {
        c.store(0, Ordering::Relaxed);
    }
}

pub fn read() -> [u32; COUNTERS] {
    [&C0, &C1, &PW, &DW, &SPLIT, &RGB].map(|c| c.load(Ordering::Relaxed))
}

pub fn worker() -> ! {
    loop {
        let p = MAIL.load(Ordering::Acquire).cast::<Job<'_>>();
        if p.is_null() {
            spin_loop();
            continue;
        }
        // The producer waits for the release before dropping the job and never
        // accesses it after submission. Both output halves are disjoint.
        unsafe {
            let j = &mut *p;
            run(j.work.take().unwrap(), j.vendor, 1);
        }
        MAIL.store(ptr::null_mut(), Ordering::Release);
    }
}

pub fn execute(work: ConvWork<'_>, dual: bool, vendor: bool) {
    if dual && work.rows() >= 4 {
        SPLIT.fetch_add(1, Ordering::Relaxed);
        let cut = work.rows() / 2;
        let (top, bottom) = work.split_at(cut);
        let mut job = Job {
            work: Some(bottom),
            vendor,
        };
        MAIL.store(ptr::from_mut(&mut job).cast::<()>(), Ordering::Release);
        run(top, vendor, 0);
        while !MAIL.load(Ordering::Acquire).is_null() {
            spin_loop();
        }
    } else {
        run(work, vendor, 0);
    }
}

fn run(mut work: ConvWork<'_>, vendor: bool, core: u32) {
    let t = Instant::now();
    let done = vendor && try_vendor(&mut work, core);
    if !done {
        work.run::<Vector>();
    }
    let c = if core == 0 { &C0 } else { &C1 };
    c.fetch_add(t.elapsed().as_micros() as u32, Ordering::Relaxed);
}

#[cfg(not(feature = "vision-vendor"))]
fn try_vendor(_: &mut ConvWork<'_>, _: u32) -> bool {
    false
}

#[cfg(feature = "vision-vendor")]
fn try_vendor(work: &mut ConvWork<'_>, core: u32) -> bool {
    unsafe extern "C" {
        fn vision_nn_pointwise(
            core: u32,
            n: usize,
            ic: usize,
            oc: usize,
            row: usize,
            input: *const i8,
            output: *mut i8,
            filter: *const u8,
            q: *const u8,
            zero: i32,
            min: i32,
            max: i32,
        ) -> bool;
        fn vision_nn_rgb3x3(
            core: u32,
            ihw: *const usize,
            ohw: *const usize,
            shw: *const usize,
            oc: usize,
            input: *const i8,
            output: *mut i8,
            filter: *const u8,
            q: *const u8,
            zero: i32,
            min: i32,
            max: i32,
        ) -> bool;
        fn vision_nn_depthwise(
            core: u32,
            ihw: *const usize,
            ohw: *const usize,
            khw: *const usize,
            shw: *const usize,
            ch: usize,
            input: *const i8,
            output: *mut i8,
            filter: *const u8,
            q: *const u8,
            zero: i32,
            min: i32,
            max: i32,
        ) -> bool;
    }
    if work.pointwise8(|x| unsafe {
        vision_nn_pointwise(
            core,
            x.positions,
            x.in_channels,
            x.out_channels,
            x.filter_stride,
            x.input.as_ptr(),
            x.output.as_mut_ptr(),
            x.filter.as_ptr(),
            x.quant.as_ptr(),
            x.zero,
            x.min,
            x.max,
        )
    }) {
        PW.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    if work.depthwise(|x| unsafe {
        vision_nn_depthwise(
            core,
            x.input_hw.as_ptr(),
            x.output_hw.as_ptr(),
            x.kernel_hw.as_ptr(),
            x.stride_hw.as_ptr(),
            x.channels,
            x.input.as_ptr(),
            x.output.as_mut_ptr(),
            x.filter.as_ptr(),
            x.quant.as_ptr(),
            x.zero,
            x.min,
            x.max,
        )
    }) {
        DW.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    if work.rgb3x3(|x| unsafe {
        vision_nn_rgb3x3(
            core,
            x.input_hw.as_ptr(),
            x.output_hw.as_ptr(),
            x.stride_hw.as_ptr(),
            x.out_channels,
            x.input.as_ptr(),
            x.output.as_mut_ptr(),
            x.filter.as_ptr(),
            x.quant.as_ptr(),
            x.zero,
            x.min,
            x.max,
        )
    }) {
        RGB.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}
