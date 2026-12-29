//! Disjoint recurrent rows on the S3's two Xtensa cores.
use super::*;
use core::{
    hint::spin_loop,
    ptr,
    sync::atomic::{AtomicBool, AtomicPtr, Ordering},
};

struct Job<'a> {
    c: &'a Aligned<[i8; FLAT]>,
    h: &'a Aligned<[i8; PADDED_H]>,
    weights: &'a [u8; WEIGHTS],
    out: *mut i8,
}

static MAIL: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());
static STARTED: AtomicBool = AtomicBool::new(false);
static BUSY: AtomicBool = AtomicBool::new(false);

/// Start on APP CPU. The worker claims tasks posted by the PRO CPU.
pub fn worker() -> ! {
    if STARTED.swap(true, Ordering::AcqRel) {
        loop {
            spin_loop();
        }
    }
    loop {
        let ptr = MAIL.load(Ordering::Acquire).cast::<Job<'_>>();
        if ptr.is_null() {
            spin_loop();
            continue;
        }
        // The producer waits for this job to finish before invalidating it.
        unsafe {
            let job = &*ptr;
            let out = core::slice::from_raw_parts_mut(job.out, H - H / 2);
            recurrent(job.c, job.h, job.weights, H / 2, out);
        }
        MAIL.store(ptr::null_mut(), Ordering::Release);
    }
}

pub(super) fn layer(
    c: &Aligned<[i8; FLAT]>,
    h: &Aligned<[i8; PADDED_H]>,
    weights: &[u8; WEIGHTS],
    output: &mut [i8],
) {
    let (own, other) = output.split_at_mut(H / 2);
    let mut job = Job {
        c,
        h,
        weights,
        out: other.as_mut_ptr(),
    };
    MAIL.store(ptr::from_mut(&mut job).cast::<()>(), Ordering::Release);
    recurrent(c, h, weights, 0, own);
    while !MAIL.load(Ordering::Acquire).is_null() {
        spin_loop();
    }
}

/// Copy the flash weights into a caller-provided aligned PSRAM region.
pub fn stage_weights(dst: &mut [u8]) -> Option<&[u8; WEIGHTS]> {
    if dst.as_ptr() as usize % 16 != 0 {
        return None;
    }
    let dst: &mut [u8; WEIGHTS] = dst.get_mut(..WEIGHTS)?.try_into().ok()?;
    dst.copy_from_slice(&W.0);
    Some(dst)
}

pub fn classify(input: &[i8; INPUT], staged: Option<&[u8; WEIGHTS]>) -> [i32; CLASSES] {
    let weights = staged
        .filter(|w| w.as_ptr() as usize % 16 == 0)
        .unwrap_or(&W.0);
    let parallel = STARTED.load(Ordering::Acquire) && !BUSY.swap(true, Ordering::AcqRel);
    let result = classify_inner(input, weights, parallel);
    if parallel {
        BUSY.store(false, Ordering::Release);
    }
    result
}
