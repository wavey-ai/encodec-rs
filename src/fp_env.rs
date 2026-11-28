//! Ensures deterministic IEEE-754 floating-point execution across host threads.
//!
//! Audio threads on macOS/iOS (CoreAudio, AU/VST) and Linux DSP libraries
//! commonly set Flush-To-Zero (FTZ), Denormals-Are-Zero (DAZ), or non-default
//! rounding modes in the thread's FP control register (`FPCR` on AArch64,
//! `MXCSR` on x86-64). Any subnormal value flushed on one platform and kept on
//! another can shift an LM logit across a quantization boundary and desync
//! arithmetic decoding.
//!
//! [`Ieee754Guard`] clears FTZ/DAZ and enforces Round-to-Nearest-Even (RNE)
//! for the lifetime of the guard, restoring the caller's original control
//! register on drop. When the thread is already in standard IEEE-754 mode,
//! entering and leaving the guard performs only a single register read and no
//! control-register write.

#[cfg(target_arch = "aarch64")]
const AARCH64_NON_STANDARD_MASK: u64 =
    (1 << 24) // FZ: flush-to-zero
    | (0b11 << 22) // RMode: non-zero means not round-to-nearest-even
    | (1 << 19) // FZ16: fp16 flush-to-zero
    | (1 << 1); // AH: alternate floating-point behavior (FEAT_AFP)

#[cfg(target_arch = "x86_64")]
const X86_64_NON_STANDARD_MASK: u32 =
    (1 << 15) // FTZ: flush-to-zero
    | (0b11 << 13) // RC: non-zero means not round-to-nearest-even
    | (1 << 6); // DAZ: denormals-are-zero

pub(crate) struct Ieee754Guard {
    #[cfg(target_arch = "aarch64")]
    previous: Option<u64>,
    #[cfg(target_arch = "x86_64")]
    previous: Option<u32>,
}

impl Ieee754Guard {
    #[inline]
    pub(crate) fn enter() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            let current = read_fpcr();
            if (current & AARCH64_NON_STANDARD_MASK) != 0 {
                write_fpcr(current & !AARCH64_NON_STANDARD_MASK);
                return Self {
                    previous: Some(current),
                };
            }
            Self { previous: None }
        }

        #[cfg(target_arch = "x86_64")]
        {
            let current = read_mxcsr();
            if (current & X86_64_NON_STANDARD_MASK) != 0 {
                write_mxcsr(current & !X86_64_NON_STANDARD_MASK);
                return Self {
                    previous: Some(current),
                };
            }
            Self { previous: None }
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self {}
        }
    }
}

impl Drop for Ieee754Guard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        if let Some(previous) = self.previous {
            write_fpcr(previous);
        }

        #[cfg(target_arch = "x86_64")]
        if let Some(previous) = self.previous {
            write_mxcsr(previous);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn read_fpcr() -> u64 {
    let value: u64;
    // SAFETY: reading the thread-local FPCR register has no memory side effects.
    unsafe {
        core::arch::asm!("mrs {value}, fpcr", value = out(reg) value, options(nomem, nostack, preserves_flags));
    }
    value
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn write_fpcr(value: u64) {
    // SAFETY: writing the thread-local FPCR register configures IEEE-754 mode.
    unsafe {
        core::arch::asm!("msr fpcr, {value}", value = in(reg) value, options(nomem, nostack, preserves_flags));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn read_mxcsr() -> u32 {
    let mut value: u32 = 0;
    // SAFETY: SSE2 (and thus `stmxcsr`) is mandatory on every x86_64 CPU.
    unsafe {
        core::arch::asm!("stmxcsr [{ptr}]", ptr = in(reg) &mut value, options(nostack, preserves_flags));
    }
    value
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn write_mxcsr(value: u32) {
    // SAFETY: SSE2 (and thus `ldmxcsr`) is mandatory on every x86_64 CPU.
    unsafe {
        core::arch::asm!("ldmxcsr [{ptr}]", ptr = in(reg) &value, options(nostack, preserves_flags));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_clears_ftz_and_restores_original_state() {
        // A subnormal f64 that flushes to zero under FTZ.
        let subnormal = f64::from_bits(1);
        let tiny_mul = |x: f64| std::hint::black_box(x) * std::hint::black_box(1.0_f64);

        #[cfg(target_arch = "aarch64")]
        {
            let original = read_fpcr();
            write_fpcr(original | (1 << 24));
            assert_eq!(tiny_mul(subnormal), 0.0, "FTZ should flush subnormals");
            {
                let _guard = Ieee754Guard::enter();
                assert_eq!(
                    tiny_mul(subnormal).to_bits(),
                    subnormal.to_bits(),
                    "guard must preserve subnormals"
                );
            }
            assert_eq!(read_fpcr(), original | (1 << 24), "guard must restore FPCR");
            write_fpcr(original);
        }

        #[cfg(target_arch = "x86_64")]
        {
            let original = read_mxcsr();
            write_mxcsr(original | (1 << 15) | (1 << 6));
            assert_eq!(tiny_mul(subnormal), 0.0, "FTZ/DAZ should flush subnormals");
            {
                let _guard = Ieee754Guard::enter();
                assert_eq!(
                    tiny_mul(subnormal).to_bits(),
                    subnormal.to_bits(),
                    "guard must preserve subnormals"
                );
            }
            assert_eq!(read_mxcsr(), original | (1 << 15) | (1 << 6));
            write_mxcsr(original);
        }

        let _guard = Ieee754Guard::enter();
        assert_eq!(tiny_mul(subnormal).to_bits(), subnormal.to_bits());
    }
}
