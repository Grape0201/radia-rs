//! Portable 4-wide SIMD float vector and high-accuracy fast transcendental math.
//! Uses NEON intrinsics on `aarch64`, SSE2 on `x86_64`, and a scalar fallback elsewhere.

#[cfg(target_arch = "aarch64")]
mod imp {
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x4(pub(crate) float32x4_t);

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct Mask4(pub(crate) uint32x4_t);

    impl std::fmt::Debug for F32x4 {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "F32x4({:?})", self.to_array())
        }
    }

    impl F32x4 {
        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            unsafe { Self(vdupq_n_f32(v)) }
        }

        #[inline(always)]
        pub fn load(slice: &[f32]) -> Self {
            debug_assert!(slice.len() >= 4);
            unsafe { Self(vld1q_f32(slice.as_ptr())) }
        }

        #[inline(always)]
        pub fn store(self, slice: &mut [f32]) {
            debug_assert!(slice.len() >= 4);
            unsafe { vst1q_f32(slice.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline(always)]
        pub fn from_array(a: [f32; 4]) -> Self {
            unsafe { Self(vld1q_f32(a.as_ptr())) }
        }

        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            unsafe { Self(vaddq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            unsafe { Self(vsubq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            unsafe { Self(vmulq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            unsafe { Self(vdivq_f32(self.0, rhs.0)) }
        }

        /// Computes `self * a + b` using fused multiply-add.
        #[inline(always)]
        pub fn mul_add(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmaq_f32(b.0, self.0, a.0)) }
        }

        #[inline(always)]
        pub fn neg(self) -> Self {
            unsafe { Self(vnegq_f32(self.0)) }
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            unsafe { Self(vabsq_f32(self.0)) }
        }

        /// NaN-ignoring min (matches IEEE-754 `f32::min` / Rust `min`).
        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            unsafe { Self(vminnmq_f32(self.0, rhs.0)) }
        }

        /// NaN-ignoring max (matches IEEE-754 `f32::max` / Rust `max`).
        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            unsafe { Self(vmaxnmq_f32(self.0, rhs.0)) }
        }

        /// Horizontal minimum across all 4 lanes (NaN-ignoring).
        #[inline(always)]
        pub fn horizontal_min(self) -> f32 {
            unsafe { vminnmvq_f32(self.0) }
        }

        /// Horizontal maximum across all 4 lanes (NaN-ignoring).
        #[inline(always)]
        pub fn horizontal_max(self) -> f32 {
            unsafe { vmaxnmvq_f32(self.0) }
        }

        #[inline(always)]
        pub fn sqrt(self) -> Self {
            unsafe { Self(vsqrtq_f32(self.0)) }
        }

        #[inline(always)]
        pub fn round_ties_even(self) -> Self {
            unsafe { Self(vrndnq_f32(self.0)) }
        }

        #[inline(always)]
        pub fn cmp_gt(self, rhs: Self) -> Mask4 {
            unsafe { Mask4(vcgtq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn cmp_ge(self, rhs: Self) -> Mask4 {
            unsafe { Mask4(vcgeq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn cmp_lt(self, rhs: Self) -> Mask4 {
            unsafe { Mask4(vcltq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn cmp_le(self, rhs: Self) -> Mask4 {
            unsafe { Mask4(vcleq_f32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn select(mask: Mask4, if_true: Self, if_false: Self) -> Self {
            unsafe { Self(vbslq_f32(mask.0, if_true.0, if_false.0)) }
        }

        #[cfg(test)]
        #[inline(always)]
        pub fn copysign_from(self, sign_src: Self) -> Self {
            unsafe {
                let sign_mask = vdupq_n_u32(0x8000_0000);
                let mag = vbicq_u32(vreinterpretq_u32_f32(self.0), sign_mask);
                let sgn = vandq_u32(vreinterpretq_u32_f32(sign_src.0), sign_mask);
                Self(vreinterpretq_f32_u32(vorrq_u32(mag, sgn)))
            }
        }

        /// Computes `2^k` where `k` is an already-rounded integral float in `[-126, 127]`.
        #[inline(always)]
        pub(crate) fn pow2_int(k: Self) -> Self {
            unsafe {
                let ki = vcvtq_s32_f32(k.0);
                let biased = vaddq_s32(ki, vdupq_n_s32(127));
                let bits = vshlq_n_s32::<23>(biased);
                Self(vreinterpretq_f32_s32(bits))
            }
        }

        /// Splits positive finite `x` into `(exponent_as_f32, mantissa_in_1_2)`.
        #[inline(always)]
        pub(crate) fn frexp_pos(self) -> (Self, Self) {
            unsafe {
                let bits = vreinterpretq_u32_f32(self.0);
                let exp_raw = vreinterpretq_s32_u32(vshrq_n_u32::<23>(bits));
                let exp_unbiased = vsubq_s32(exp_raw, vdupq_n_s32(127));
                let exp_f = vcvtq_f32_s32(exp_unbiased);
                let mant_bits = vorrq_u32(
                    vandq_u32(bits, vdupq_n_u32(0x007F_FFFF)),
                    vdupq_n_u32(0x3F80_0000),
                );
                (Self(exp_f), Self(vreinterpretq_f32_u32(mant_bits)))
            }
        }

        /// For non-negative finite `x < 2^23`, returns `(floor as [u32; 4], floor as F32x4)`.
        #[inline(always)]
        pub(crate) fn floor_u32_and_f32(self) -> ([u32; 4], Self) {
            unsafe {
                let u = vcvtq_u32_f32(self.0);
                let mut arr = [0u32; 4];
                vst1q_u32(arr.as_mut_ptr(), u);
                (arr, Self(vcvtq_f32_u32(u)))
            }
        }

        /// Loads 4 interleaved 4-float structs (e.g. `PointSource`) directly into 4 SoA vectors.
        ///
        /// # Safety
        /// `ptr` must be valid for reading 16 contiguous `f32` values.
        #[inline(always)]
        pub(crate) unsafe fn load_deinterleave_4(ptr: *const f32) -> (Self, Self, Self, Self) {
            unsafe {
                let q = vld4q_f32(ptr);
                (Self(q.0), Self(q.1), Self(q.2), Self(q.3))
            }
        }

        /// Transposes four 4-lane vectors (rows -> columns).
        #[inline(always)]
        pub(crate) fn transpose4(r0: Self, r1: Self, r2: Self, r3: Self) -> (Self, Self, Self, Self) {
            unsafe {
                let t0 = vtrn1q_f32(r0.0, r1.0);
                let t1 = vtrn2q_f32(r0.0, r1.0);
                let t2 = vtrn1q_f32(r2.0, r3.0);
                let t3 = vtrn2q_f32(r2.0, r3.0);
                let c0 = vreinterpretq_f32_f64(vtrn1q_f64(
                    vreinterpretq_f64_f32(t0),
                    vreinterpretq_f64_f32(t2),
                ));
                let c2 = vreinterpretq_f32_f64(vtrn2q_f64(
                    vreinterpretq_f64_f32(t0),
                    vreinterpretq_f64_f32(t2),
                ));
                let c1 = vreinterpretq_f32_f64(vtrn1q_f64(
                    vreinterpretq_f64_f32(t1),
                    vreinterpretq_f64_f32(t3),
                ));
                let c3 = vreinterpretq_f32_f64(vtrn2q_f64(
                    vreinterpretq_f64_f32(t1),
                    vreinterpretq_f64_f32(t3),
                ));
                (Self(c0), Self(c1), Self(c2), Self(c3))
            }
        }
    }

#[allow(dead_code)]
impl Mask4 {
        #[inline(always)]
        pub fn and(self, rhs: Self) -> Self {
            unsafe { Self(vandq_u32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn or(self, rhs: Self) -> Self {
            unsafe { Self(vorrq_u32(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn any(self) -> bool {
            unsafe { vmaxvq_u32(self.0) != 0 }
        }

        #[inline(always)]
        pub fn all(self) -> bool {
            unsafe { vminvq_u32(self.0) != 0 }
        }

        #[inline(always)]
        pub fn bitmask(self) -> u32 {
            unsafe {
                let shifts = vld1q_u32([1u32, 2, 4, 8].as_ptr());
                let masked = vandq_u32(self.0, shifts);
                vaddvq_u32(masked)
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct F32x4(pub(crate) __m128);

    #[derive(Clone, Copy)]
    #[repr(transparent)]
    pub struct Mask4(pub(crate) __m128);

    impl std::fmt::Debug for F32x4 {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "F32x4({:?})", self.to_array())
        }
    }

    impl F32x4 {
        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            unsafe { Self(_mm_set1_ps(v)) }
        }

        #[inline(always)]
        pub fn load(slice: &[f32]) -> Self {
            debug_assert!(slice.len() >= 4);
            unsafe { Self(_mm_loadu_ps(slice.as_ptr())) }
        }

        #[inline(always)]
        pub fn store(self, slice: &mut [f32]) {
            debug_assert!(slice.len() >= 4);
            unsafe { _mm_storeu_ps(slice.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            unsafe { _mm_storeu_ps(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline(always)]
        pub fn from_array(a: [f32; 4]) -> Self {
            unsafe { Self(_mm_loadu_ps(a.as_ptr())) }
        }

        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            unsafe { Self(_mm_add_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            unsafe { Self(_mm_sub_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            unsafe { Self(_mm_mul_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            unsafe { Self(_mm_div_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn mul_add(self, a: Self, b: Self) -> Self {
            unsafe { Self(_mm_add_ps(_mm_mul_ps(self.0, a.0), b.0)) }
        }

        #[inline(always)]
        pub fn neg(self) -> Self {
            unsafe { Self(_mm_xor_ps(self.0, _mm_set1_ps(-0.0))) }
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            unsafe {
                let mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF));
                Self(_mm_and_ps(self.0, mask))
            }
        }

        /// NaN-ignoring min (matches Rust `f32::min` when one operand is NaN).
        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            unsafe {
                let a = self.0;
                let b = rhs.0;
                // `_mm_min_ps(a, b)` returns `b` if either operand is NaN.
                // Handle `b` NaN by keeping `a`.
                let b_is_nan = _mm_cmpunord_ps(b, b);
                let m = _mm_min_ps(a, b);
                Self(_mm_or_ps(_mm_and_ps(b_is_nan, a), _mm_andnot_ps(b_is_nan, m)))
            }
        }

        /// NaN-ignoring max (matches Rust `f32::max` when one operand is NaN).
        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            unsafe {
                let a = self.0;
                let b = rhs.0;
                let b_is_nan = _mm_cmpunord_ps(b, b);
                let m = _mm_max_ps(a, b);
                Self(_mm_or_ps(_mm_and_ps(b_is_nan, a), _mm_andnot_ps(b_is_nan, m)))
            }
        }

        /// Horizontal minimum across all 4 lanes (NaN-ignoring).
        #[inline(always)]
        pub fn horizontal_min(self) -> f32 {
            let a = self.to_array();
            a[0].min(a[1]).min(a[2].min(a[3]))
        }

        /// Horizontal maximum across all 4 lanes (NaN-ignoring).
        #[inline(always)]
        pub fn horizontal_max(self) -> f32 {
            let a = self.to_array();
            a[0].max(a[1]).max(a[2].max(a[3]))
        }

        #[inline(always)]
        pub fn sqrt(self) -> Self {
            unsafe { Self(_mm_sqrt_ps(self.0)) }
        }

        #[inline(always)]
        pub fn round_ties_even(self) -> Self {
            unsafe {
                // Magic number rounding works on SSE2 without SSE4.1 for |x| < 2^23
                let magic = _mm_set1_ps(12582912.0); // 2^23 + 2^22
                let sign_mask = _mm_set1_ps(-0.0);
                let sign = _mm_and_ps(self.0, sign_mask);
                let smagic = _mm_or_ps(magic, sign);
                Self(_mm_sub_ps(_mm_add_ps(self.0, smagic), smagic))
            }
        }

        #[inline(always)]
        pub fn cmp_gt(self, rhs: Self) -> Mask4 {
            unsafe { Mask4(_mm_cmpgt_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn cmp_ge(self, rhs: Self) -> Mask4 {
            unsafe { Mask4(_mm_cmpge_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn cmp_lt(self, rhs: Self) -> Mask4 {
            unsafe { Mask4(_mm_cmplt_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn cmp_le(self, rhs: Self) -> Mask4 {
            unsafe { Mask4(_mm_cmple_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn select(mask: Mask4, if_true: Self, if_false: Self) -> Self {
            unsafe {
                Self(_mm_or_ps(
                    _mm_and_ps(mask.0, if_true.0),
                    _mm_andnot_ps(mask.0, if_false.0),
                ))
            }
        }

        #[cfg(test)]
        #[inline(always)]
        pub fn copysign_from(self, sign_src: Self) -> Self {
            unsafe {
                let sign_mask = _mm_set1_ps(-0.0);
                let mag = _mm_andnot_ps(sign_mask, self.0);
                let sgn = _mm_and_ps(sign_mask, sign_src.0);
                Self(_mm_or_ps(mag, sgn))
            }
        }

        #[inline(always)]
        pub(crate) fn pow2_int(k: Self) -> Self {
            unsafe {
                let ki = _mm_cvtps_epi32(k.0);
                let biased = _mm_add_epi32(ki, _mm_set1_epi32(127));
                let bits = _mm_slli_epi32(biased, 23);
                Self(_mm_castsi128_ps(bits))
            }
        }

        #[inline(always)]
        pub(crate) fn frexp_pos(self) -> (Self, Self) {
            unsafe {
                let bits = _mm_castps_si128(self.0);
                let exp_raw = _mm_srli_epi32(bits, 23);
                let exp_unbiased = _mm_sub_epi32(exp_raw, _mm_set1_epi32(127));
                let exp_f = _mm_cvtepi32_ps(exp_unbiased);
                let mant_bits = _mm_or_si128(
                    _mm_and_si128(bits, _mm_set1_epi32(0x007F_FFFF)),
                    _mm_set1_epi32(0x3F80_0000),
                );
                (Self(exp_f), Self(_mm_castsi128_ps(mant_bits)))
            }
        }

        #[inline(always)]
        pub(crate) fn floor_u32_and_f32(self) -> ([u32; 4], Self) {
            unsafe {
                let i = _mm_cvttps_epi32(self.0);
                let mut arr = [0i32; 4];
                _mm_storeu_si128(arr.as_mut_ptr() as *mut __m128i, i);
                (
                    [arr[0] as u32, arr[1] as u32, arr[2] as u32, arr[3] as u32],
                    Self(_mm_cvtepi32_ps(i)),
                )
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn load_deinterleave_4(ptr: *const f32) -> (Self, Self, Self, Self) {
            unsafe {
                let r0 = Self(_mm_loadu_ps(ptr));
                let r1 = Self(_mm_loadu_ps(ptr.add(4)));
                let r2 = Self(_mm_loadu_ps(ptr.add(8)));
                let r3 = Self(_mm_loadu_ps(ptr.add(12)));
                Self::transpose4(r0, r1, r2, r3)
            }
        }

        #[inline(always)]
        pub(crate) fn transpose4(r0: Self, r1: Self, r2: Self, r3: Self) -> (Self, Self, Self, Self) {
            unsafe {
                let t0 = _mm_unpacklo_ps(r0.0, r1.0);
                let t1 = _mm_unpackhi_ps(r0.0, r1.0);
                let t2 = _mm_unpacklo_ps(r2.0, r3.0);
                let t3 = _mm_unpackhi_ps(r2.0, r3.0);
                let c0 = _mm_movelh_ps(t0, t2);
                let c1 = _mm_movehl_ps(t2, t0);
                let c2 = _mm_movelh_ps(t1, t3);
                let c3 = _mm_movehl_ps(t3, t1);
                (Self(c0), Self(c1), Self(c2), Self(c3))
            }
        }
    }

#[allow(dead_code)]
impl Mask4 {
        #[inline(always)]
        pub fn and(self, rhs: Self) -> Self {
            unsafe { Self(_mm_and_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn or(self, rhs: Self) -> Self {
            unsafe { Self(_mm_or_ps(self.0, rhs.0)) }
        }

        #[inline(always)]
        pub fn any(self) -> bool {
            self.bitmask() != 0
        }

        #[inline(always)]
        pub fn all(self) -> bool {
            self.bitmask() == 0xF
        }

        #[inline(always)]
        pub fn bitmask(self) -> u32 {
            unsafe { _mm_movemask_ps(self.0) as u32 }
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod imp {
    #[derive(Clone, Copy, Debug)]
    #[repr(C, align(16))]
    pub struct F32x4(pub(crate) [f32; 4]);

    #[derive(Clone, Copy, Debug)]
    #[repr(C, align(16))]
    pub struct Mask4(pub(crate) [bool; 4]);

    impl F32x4 {
        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            Self([v; 4])
        }
        #[inline(always)]
        pub fn load(slice: &[f32]) -> Self {
            Self([slice[0], slice[1], slice[2], slice[3]])
        }
        #[inline(always)]
        pub fn store(self, slice: &mut [f32]) {
            slice[..4].copy_from_slice(&self.0);
        }
        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            self.0
        }
        #[inline(always)]
        pub fn from_array(a: [f32; 4]) -> Self {
            Self(a)
        }
        #[inline(always)]
        pub fn add(self, rhs: Self) -> Self {
            Self([
                self.0[0] + rhs.0[0],
                self.0[1] + rhs.0[1],
                self.0[2] + rhs.0[2],
                self.0[3] + rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn sub(self, rhs: Self) -> Self {
            Self([
                self.0[0] - rhs.0[0],
                self.0[1] - rhs.0[1],
                self.0[2] - rhs.0[2],
                self.0[3] - rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn mul(self, rhs: Self) -> Self {
            Self([
                self.0[0] * rhs.0[0],
                self.0[1] * rhs.0[1],
                self.0[2] * rhs.0[2],
                self.0[3] * rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn div(self, rhs: Self) -> Self {
            Self([
                self.0[0] / rhs.0[0],
                self.0[1] / rhs.0[1],
                self.0[2] / rhs.0[2],
                self.0[3] / rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn mul_add(self, a: Self, b: Self) -> Self {
            Self([
                self.0[0].mul_add(a.0[0], b.0[0]),
                self.0[1].mul_add(a.0[1], b.0[1]),
                self.0[2].mul_add(a.0[2], b.0[2]),
                self.0[3].mul_add(a.0[3], b.0[3]),
            ])
        }
        #[inline(always)]
        pub fn neg(self) -> Self {
            Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
        }
        #[inline(always)]
        pub fn abs(self) -> Self {
            Self([
                self.0[0].abs(),
                self.0[1].abs(),
                self.0[2].abs(),
                self.0[3].abs(),
            ])
        }
        #[inline(always)]
        pub fn min(self, rhs: Self) -> Self {
            Self([
                self.0[0].min(rhs.0[0]),
                self.0[1].min(rhs.0[1]),
                self.0[2].min(rhs.0[2]),
                self.0[3].min(rhs.0[3]),
            ])
        }
        #[inline(always)]
        pub fn max(self, rhs: Self) -> Self {
            Self([
                self.0[0].max(rhs.0[0]),
                self.0[1].max(rhs.0[1]),
                self.0[2].max(rhs.0[2]),
                self.0[3].max(rhs.0[3]),
            ])
        }
        #[inline(always)]
        pub fn horizontal_min(self) -> f32 {
            self.0[0].min(self.0[1]).min(self.0[2].min(self.0[3]))
        }
        #[inline(always)]
        pub fn horizontal_max(self) -> f32 {
            self.0[0].max(self.0[1]).max(self.0[2].max(self.0[3]))
        }
        #[inline(always)]
        pub fn sqrt(self) -> Self {
            Self([
                self.0[0].sqrt(),
                self.0[1].sqrt(),
                self.0[2].sqrt(),
                self.0[3].sqrt(),
            ])
        }
        #[inline(always)]
        pub fn round_ties_even(self) -> Self {
            Self([
                self.0[0].round_ties_even(),
                self.0[1].round_ties_even(),
                self.0[2].round_ties_even(),
                self.0[3].round_ties_even(),
            ])
        }
        #[inline(always)]
        pub fn cmp_gt(self, rhs: Self) -> Mask4 {
            Mask4([
                self.0[0] > rhs.0[0],
                self.0[1] > rhs.0[1],
                self.0[2] > rhs.0[2],
                self.0[3] > rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn cmp_ge(self, rhs: Self) -> Mask4 {
            Mask4([
                self.0[0] >= rhs.0[0],
                self.0[1] >= rhs.0[1],
                self.0[2] >= rhs.0[2],
                self.0[3] >= rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn cmp_lt(self, rhs: Self) -> Mask4 {
            Mask4([
                self.0[0] < rhs.0[0],
                self.0[1] < rhs.0[1],
                self.0[2] < rhs.0[2],
                self.0[3] < rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn cmp_le(self, rhs: Self) -> Mask4 {
            Mask4([
                self.0[0] <= rhs.0[0],
                self.0[1] <= rhs.0[1],
                self.0[2] <= rhs.0[2],
                self.0[3] <= rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn select(mask: Mask4, if_true: Self, if_false: Self) -> Self {
            Self([
                if mask.0[0] { if_true.0[0] } else { if_false.0[0] },
                if mask.0[1] { if_true.0[1] } else { if_false.0[1] },
                if mask.0[2] { if_true.0[2] } else { if_false.0[2] },
                if mask.0[3] { if_true.0[3] } else { if_false.0[3] },
            ])
        }
        #[cfg(test)]
        #[inline(always)]
        pub fn copysign_from(self, sign_src: Self) -> Self {
            Self([
                self.0[0].copysign(sign_src.0[0]),
                self.0[1].copysign(sign_src.0[1]),
                self.0[2].copysign(sign_src.0[2]),
                self.0[3].copysign(sign_src.0[3]),
            ])
        }
        #[inline(always)]
        pub(crate) fn pow2_int(k: Self) -> Self {
            Self([
                f32::from_bits((((k.0[0] as i32) + 127) as u32) << 23),
                f32::from_bits((((k.0[1] as i32) + 127) as u32) << 23),
                f32::from_bits((((k.0[2] as i32) + 127) as u32) << 23),
                f32::from_bits((((k.0[3] as i32) + 127) as u32) << 23),
            ])
        }
        #[inline(always)]
        pub(crate) fn frexp_pos(self) -> (Self, Self) {
            let mut e = [0.0f32; 4];
            let mut m = [0.0f32; 4];
            for i in 0..4 {
                let bits = self.0[i].to_bits();
                e[i] = ((bits >> 23) as i32 - 127) as f32;
                m[i] = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
            }
            (Self(e), Self(m))
        }
        #[inline(always)]
        pub(crate) fn floor_u32_and_f32(self) -> ([u32; 4], Self) {
            let arr = [
                self.0[0] as u32,
                self.0[1] as u32,
                self.0[2] as u32,
                self.0[3] as u32,
            ];
            (
                arr,
                Self([arr[0] as f32, arr[1] as f32, arr[2] as f32, arr[3] as f32]),
            )
        }
        #[inline(always)]
        pub(crate) unsafe fn load_deinterleave_4(ptr: *const f32) -> (Self, Self, Self, Self) {
            unsafe {
                let s = std::slice::from_raw_parts(ptr, 16);
                let r0 = Self([s[0], s[1], s[2], s[3]]);
                let r1 = Self([s[4], s[5], s[6], s[7]]);
                let r2 = Self([s[8], s[9], s[10], s[11]]);
                let r3 = Self([s[12], s[13], s[14], s[15]]);
                Self::transpose4(r0, r1, r2, r3)
            }
        }
        #[inline(always)]
        pub(crate) fn transpose4(r0: Self, r1: Self, r2: Self, r3: Self) -> (Self, Self, Self, Self) {
            (
                Self([r0.0[0], r1.0[0], r2.0[0], r3.0[0]]),
                Self([r0.0[1], r1.0[1], r2.0[1], r3.0[1]]),
                Self([r0.0[2], r1.0[2], r2.0[2], r3.0[2]]),
                Self([r0.0[3], r1.0[3], r2.0[3], r3.0[3]]),
            )
        }
    }

#[allow(dead_code)]
impl Mask4 {
        #[inline(always)]
        pub fn and(self, rhs: Self) -> Self {
            Self([
                self.0[0] && rhs.0[0],
                self.0[1] && rhs.0[1],
                self.0[2] && rhs.0[2],
                self.0[3] && rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn or(self, rhs: Self) -> Self {
            Self([
                self.0[0] || rhs.0[0],
                self.0[1] || rhs.0[1],
                self.0[2] || rhs.0[2],
                self.0[3] || rhs.0[3],
            ])
        }
        #[inline(always)]
        pub fn any(self) -> bool {
            self.0[0] || self.0[1] || self.0[2] || self.0[3]
        }
        #[inline(always)]
        pub fn all(self) -> bool {
            self.0[0] && self.0[1] && self.0[2] && self.0[3]
        }
        #[inline(always)]
        pub fn bitmask(self) -> u32 {
            (self.0[0] as u32)
                | ((self.0[1] as u32) << 1)
                | ((self.0[2] as u32) << 2)
                | ((self.0[3] as u32) << 3)
        }
    }
}

pub use imp::{F32x4, Mask4};

impl F32x4 {
    /// Horizontal sum of all 4 lanes promoted to `f64` to preserve precision across batches.
    #[inline(always)]
    pub fn horizontal_sum_f64(self) -> f64 {
        let a = self.to_array();
        (a[0] as f64 + a[1] as f64) + (a[2] as f64 + a[3] as f64)
    }
}

/// Portable 8-wide SIMD float vector built from two 4-wide vectors to expose 2× ILP
/// on 128-bit SIMD targets (e.g. Apple Silicon NEON with 4 FP pipes).
#[derive(Clone, Copy, Debug)]
pub struct F32x8(pub F32x4, pub F32x4);

impl F32x8 {
    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        let s = F32x4::splat(v);
        Self(s, s)
    }

    #[inline(always)]
    pub fn load(slice: &[f32]) -> Self {
        debug_assert!(slice.len() >= 8);
        Self(F32x4::load(slice), F32x4::load(&slice[4..]))
    }

    #[inline(always)]
    pub fn store(self, slice: &mut [f32]) {
        debug_assert!(slice.len() >= 8);
        self.0.store(slice);
        self.1.store(&mut slice[4..]);
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        Self(self.0.add(rhs.0), self.1.add(rhs.1))
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        Self(self.0.sub(rhs.0), self.1.sub(rhs.1))
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        Self(self.0.mul(rhs.0), self.1.mul(rhs.1))
    }

    #[inline(always)]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        Self(self.0.mul_add(a.0, b.0), self.1.mul_add(a.1, b.1))
    }

    #[inline(always)]
    pub fn min(self, rhs: Self) -> Self {
        Self(self.0.min(rhs.0), self.1.min(rhs.1))
    }

    #[inline(always)]
    pub fn max(self, rhs: Self) -> Self {
        Self(self.0.max(rhs.0), self.1.max(rhs.1))
    }

    #[inline(always)]
    pub fn horizontal_sum_f64(self) -> f64 {
        self.0.horizontal_sum_f64() + self.1.horizontal_sum_f64()
    }

    #[inline(always)]
    pub fn horizontal_min(self) -> f32 {
        self.0.min(self.1).horizontal_min()
    }

    #[inline(always)]
    pub fn horizontal_max(self) -> f32 {
        self.0.max(self.1).horizontal_max()
    }
}

/// High-accuracy SIMD `exp2(x)` using Estrin's scheme with overflow/underflow clamping.
#[inline(always)]
pub fn exp2_f32x4(x: F32x4) -> F32x4 {
    let under = x.cmp_lt(F32x4::splat(-126.0));
    let over = x.cmp_ge(F32x4::splat(128.0));
    let xc = x.max(F32x4::splat(-126.0)).min(F32x4::splat(127.0));
    let k = xc.round_ties_even();
    let f = xc.sub(k);

    // Degree-6 Taylor polynomial for 2^f on [-0.5, 0.5] evaluated via Estrin's scheme (3-FMA depth).
    let f2 = f.mul(f);
    let f4 = f2.mul(f2);
    let p01 = F32x4::splat(std::f32::consts::LN_2).mul_add(f, F32x4::splat(1.0));
    let p23 = F32x4::splat(0.05550410866482158).mul_add(f, F32x4::splat(0.2402265069591007));
    let p45 = F32x4::splat(0.0013333558146428443).mul_add(f, F32x4::splat(0.009618129107628477));
    let lo = p23.mul_add(f2, p01);
    let hi = F32x4::splat(0.00015403530393381608).mul_add(f2, p45);
    let p = hi.mul_add(f4, lo);

    let res = F32x4::pow2_int(k).mul(p);
    let res = F32x4::select(under, F32x4::splat(0.0), res);
    F32x4::select(over, F32x4::splat(f32::INFINITY), res)
}

/// High-accuracy SIMD `exp(x)` using Cody-Waite range reduction and Estrin's scheme (~1-2 ULP).
#[inline(always)]
pub fn exp_f32x4(x: F32x4) -> F32x4 {
    // exp(-87.3365) == min normal f32; exp(88.7228) == max finite f32.
    let under = x.cmp_lt(F32x4::splat(-87.33));
    let over = x.cmp_ge(F32x4::splat(88.72));
    let xc = x.max(F32x4::splat(-87.33)).min(F32x4::splat(88.0));

    let k = xc.mul(F32x4::splat(std::f32::consts::LOG2_E)).round_ties_even();
    // Cody-Waite split of ln(2): LN2_HI has bottom 13 bits zero for exact k * LN2_HI.
    let ln2_hi = F32x4::splat(0.693145751953125);
    let ln2_lo = F32x4::splat(1.428606765330187e-6);
    let r = k.mul_add(ln2_hi.neg(), xc);
    let r = k.mul_add(ln2_lo.neg(), r);

    // Degree-6 Taylor polynomial for exp(r) on [-ln(2)/2, ln(2)/2] via Estrin's scheme.
    let r2 = r.mul(r);
    let r4 = r2.mul(r2);
    let p01 = r.add(F32x4::splat(1.0));
    let p23 = F32x4::splat(1.0 / 6.0).mul_add(r, F32x4::splat(0.5));
    let p45 = F32x4::splat(1.0 / 120.0).mul_add(r, F32x4::splat(1.0 / 24.0));
    let lo = p23.mul_add(r2, p01);
    let hi = F32x4::splat(1.0 / 720.0).mul_add(r2, p45);
    let p = hi.mul_add(r4, lo);

    let res = F32x4::pow2_int(k).mul(p);
    let res = F32x4::select(under, F32x4::splat(0.0), res);
    F32x4::select(over, F32x4::splat(f32::INFINITY), res)
}

/// Fast SIMD `exp(-ot)` specialized for non-negative optical thicknesses (`ot >= 0`).
/// Skips upper overflow check and clamping since `-ot <= 0` can never overflow.
#[inline(always)]
pub fn exp_neg_f32x4(ot: F32x4) -> F32x4 {
    let x = ot.neg();
    let under = x.cmp_lt(F32x4::splat(-87.33));
    let xc = x.max(F32x4::splat(-87.33));

    let k = xc.mul(F32x4::splat(std::f32::consts::LOG2_E)).round_ties_even();
    let ln2_hi = F32x4::splat(0.693145751953125);
    let ln2_lo = F32x4::splat(1.428606765330187e-6);
    let r = k.mul_add(ln2_hi.neg(), xc);
    let r = k.mul_add(ln2_lo.neg(), r);

    let r2 = r.mul(r);
    let r4 = r2.mul(r2);
    let p01 = r.add(F32x4::splat(1.0));
    let p23 = F32x4::splat(1.0 / 6.0).mul_add(r, F32x4::splat(0.5));
    let p45 = F32x4::splat(1.0 / 120.0).mul_add(r, F32x4::splat(1.0 / 24.0));
    let lo = p23.mul_add(r2, p01);
    let hi = F32x4::splat(1.0 / 720.0).mul_add(r2, p45);
    let p = hi.mul_add(r4, lo);

    let res = F32x4::pow2_int(k).mul(p);
    F32x4::select(under, F32x4::splat(0.0), res)
}

/// 8-wide SIMD `exp(x)` executing two independent 4-wide lanes in lockstep for high ILP.
#[inline(always)]
pub fn exp_f32x8(x: F32x8) -> F32x8 {
    F32x8(exp_f32x4(x.0), exp_f32x4(x.1))
}

/// 8-wide SIMD `exp(-ot)` for non-negative optical thicknesses (`ot >= 0`).
#[inline(always)]
pub fn exp_neg_f32x8(ot: F32x8) -> F32x8 {
    F32x8(exp_neg_f32x4(ot.0), exp_neg_f32x4(ot.1))
}

/// Computes `(exp(-ot), exp(+ot))` simultaneously for `0 <= ot <= 80` without division,
/// reusing the even/odd polynomial decomposition of `exp(±r)`.
#[inline(always)]
pub fn exp_neg_and_pos_f32x4(ot: F32x4) -> (F32x4, F32x4) {
    let k = ot.mul(F32x4::splat(std::f32::consts::LOG2_E)).round_ties_even();
    let ln2_hi = F32x4::splat(0.693145751953125);
    let ln2_lo = F32x4::splat(1.428606765330187e-6);
    let r = k.mul_add(ln2_hi.neg(), ot);
    let r = k.mul_add(ln2_lo.neg(), r);

    let r2 = r.mul(r);
    // even(r^2) = 1 + r^2/2 + r^4/24 + r^6/720
    let even = F32x4::splat(1.0 / 720.0)
        .mul_add(r2, F32x4::splat(1.0 / 24.0))
        .mul_add(r2, F32x4::splat(0.5))
        .mul_add(r2, F32x4::splat(1.0));
    // odd(r^2) = 1 + r^2/6 + r^4/120
    let odd = F32x4::splat(1.0 / 120.0)
        .mul_add(r2, F32x4::splat(1.0 / 6.0))
        .mul_add(r2, F32x4::splat(1.0));
    let r_odd = r.mul(odd);

    let p_pos = even.add(r_odd);
    let p_neg = even.sub(r_odd);
    let exp_pos = F32x4::pow2_int(k).mul(p_pos);
    let exp_neg = F32x4::pow2_int(k.neg()).mul(p_neg);
    (exp_neg, exp_pos)
}

/// High-accuracy SIMD `ln(x)` for positive finite normal `x`.
#[cfg(test)]
#[inline(always)]
pub fn ln_f32x4(x: F32x4) -> F32x4 {
    let (mut e, mut m) = x.frexp_pos();
    let gt = m.cmp_ge(F32x4::splat(std::f32::consts::SQRT_2));
    m = F32x4::select(gt, m.mul(F32x4::splat(0.5)), m);
    e = F32x4::select(gt, e.add(F32x4::splat(1.0)), e);

    // u = (m - 1) / (m + 1), |u| <= 0.17157
    let u = m.sub(F32x4::splat(1.0)).div(m.add(F32x4::splat(1.0)));
    let u2 = u.mul(u);
    let mut p = F32x4::splat(1.0 / 9.0);
    p = p.mul_add(u2, F32x4::splat(1.0 / 7.0));
    p = p.mul_add(u2, F32x4::splat(1.0 / 5.0));
    p = p.mul_add(u2, F32x4::splat(1.0 / 3.0));
    p = p.mul_add(u2, F32x4::splat(1.0));
    let ln_m = u.mul(F32x4::splat(2.0)).mul(p);

    // Split ln(2) to keep e * ln(2) + ln(m) accurate across large exponents.
    let ln2_hi = F32x4::splat(0.693145751953125);
    let ln2_lo = F32x4::splat(1.428606765330187e-6);
    e.mul_add(ln2_lo, e.mul_add(ln2_hi, ln_m))
}

/// High-accuracy division-free SIMD `log2(x)` for positive finite normal `x`.
/// Uses a degree-7 Chebyshev polynomial for `log2(1 + t) / t` on `[sqrt(2)/2 - 1, sqrt(2) - 1]`
/// evaluated via Estrin's scheme (max error `< 1e-7`, zero division).
#[inline(always)]
pub fn log2_f32x4(x: F32x4) -> F32x4 {
    let (mut e, mut m) = x.frexp_pos();
    let gt = m.cmp_ge(F32x4::splat(std::f32::consts::SQRT_2));
    m = F32x4::select(gt, m.mul(F32x4::splat(0.5)), m);
    e = F32x4::select(gt, e.add(F32x4::splat(1.0)), e);

    let t = m.sub(F32x4::splat(1.0));
    let t2 = t.mul(t);
    let t4 = t2.mul(t2);
    let p01 = F32x4::splat(-7.2135293136e-01).mul_add(t, F32x4::splat(1.4426949949e+00));
    let p23 = F32x4::splat(-3.6022518246e-01).mul_add(t, F32x4::splat(4.8091670800e-01));
    let p45 = F32x4::splat(-2.4927182207e-01).mul_add(t, F32x4::splat(2.8728888237e-01));
    let p67 = F32x4::splat(-1.4275973436e-01).mul_add(t, F32x4::splat(2.3265257882e-01));
    let p03 = p23.mul_add(t2, p01);
    let p47 = p67.mul_add(t2, p45);
    let p = p47.mul_add(t4, p03);
    t.mul_add(p, e)
}

/// Native 256-bit AVX2 + FMA hot-loop kernels on `x86_64`, dispatched at runtime.
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    pub(crate) fn is_available() -> bool {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn exp_neg_m256(ot: __m256) -> __m256 {
        let neg_zero = _mm256_set1_ps(-0.0);
        let x = _mm256_xor_ps(ot, neg_zero);
        let min_x = _mm256_set1_ps(-87.33);
        let under = _mm256_cmp_ps::<_CMP_LT_OQ>(x, min_x);
        let xc = _mm256_max_ps(x, min_x);

        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(xc, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125), xc);
        let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.428606765330187e-6), r);

        let r2 = _mm256_mul_ps(r, r);
        let r4 = _mm256_mul_ps(r2, r2);
        let p01 = _mm256_add_ps(r, _mm256_set1_ps(1.0));
        let p23 = _mm256_fmadd_ps(_mm256_set1_ps(1.0 / 6.0), r, _mm256_set1_ps(0.5));
        let p45 = _mm256_fmadd_ps(_mm256_set1_ps(1.0 / 120.0), r, _mm256_set1_ps(1.0 / 24.0));
        let lo = _mm256_fmadd_ps(p23, r2, p01);
        let hi = _mm256_fmadd_ps(_mm256_set1_ps(1.0 / 720.0), r2, p45);
        let p = _mm256_fmadd_ps(hi, r4, lo);

        let ki = _mm256_cvtps_epi32(k);
        let bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
        let pow2k = _mm256_castsi256_ps(bits);
        let res = _mm256_mul_ps(pow2k, p);
        _mm256_andnot_ps(under, res)
    }

    /// Accumulates `source_doses[i] += pf * exp(-ot[i])` for `i in 0..padded8` using AVX2+FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn accum_exp_neg_batch(
        ot: &[f32; 64],
        padded8: usize,
        pf: f32,
        source_doses: &mut [f32; 64],
    ) {
        let pref = _mm256_set1_ps(pf);
        let mut i = 0;
        while i < padded8 {
            let ot8 = _mm256_loadu_ps(ot.as_ptr().add(i));
            let att8 = exp_neg_m256(ot8);
            let cur = _mm256_loadu_ps(source_doses.as_ptr().add(i));
            let next = _mm256_fmadd_ps(pref, att8, cur);
            _mm256_storeu_ps(source_doses.as_mut_ptr().add(i), next);
            i += 8;
        }
    }
}

/// High-accuracy SIMD `pow(x, y)` for positive finite normal `x`.
#[inline(always)]
pub fn pow_f32x4(x: F32x4, y: F32x4) -> F32x4 {
    exp2_f32x4(y.mul(log2_f32x4(x)))
}

/// High-accuracy SIMD `tanh(x)`.
#[cfg(test)]
#[inline(always)]
pub fn tanh_f32x4(x: F32x4) -> F32x4 {
    let ax = x.abs();
    let small = ax.cmp_lt(F32x4::splat(0.1));
    // Degree-5 Maclaurin polynomial for |x| < 0.1 (max error < 1e-8).
    let x2 = x.mul(x);
    let t_small = x.mul(x2.mul_add(
        x2.mul_add(F32x4::splat(2.0 / 15.0), F32x4::splat(-1.0 / 3.0)),
        F32x4::splat(1.0),
    ));
    // For |x| >= 0.1, exp(-2|x|) <= 0.819 so 1 - e has no catastrophic cancellation.
    let e = exp_f32x4(ax.mul(F32x4::splat(-2.0)));
    let abs_res = F32x4::splat(1.0).sub(e).div(F32x4::splat(1.0).add(e));
    let t_large = abs_res.copysign_from(x);
    F32x4::select(small, t_small, t_large)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_rel_or_abs(got: f32, expected: f32, max_rel: f32, max_abs: f32, label: &str) {
        let diff = (got - expected).abs();
        let tol = max_abs.max(expected.abs() * max_rel);
        assert!(
            diff <= tol,
            "{label}: got {got:e}, expected {expected:e}, diff {diff:e}, tol {tol:e}"
        );
    }

    #[test]
    fn test_exp_accuracy() {
        let n = 4000;
        for i in (0..n).step_by(4) {
            let mut xs = [0.0f32; 4];
            for k in 0..4 {
                let t = (i + k) as f32 / n as f32;
                xs[k] = -80.0 + t * 160.0;
            }
            let got = exp_f32x4(F32x4::from_array(xs)).to_array();
            for k in 0..4 {
                let exp = xs[k].exp();
                assert_rel_or_abs(got[k], exp, 1e-5, 1e-37, &format!("exp({})", xs[k]));
            }
        }
        // Extreme underflow / overflow clamping
        let ext = exp_f32x4(F32x4::from_array([-100.0, -87.3, 0.0, 90.0])).to_array();
        assert_eq!(ext[0], 0.0);
        assert!((ext[2] - 1.0).abs() < 1e-6);
        assert!(ext[3].is_infinite() && ext[3] > 0.0);
    }

    #[test]
    fn test_exp2_accuracy() {
        let n = 4000;
        for i in (0..n).step_by(4) {
            let mut xs = [0.0f32; 4];
            for k in 0..4 {
                let t = (i + k) as f32 / n as f32;
                xs[k] = -120.0 + t * 240.0;
            }
            let got = exp2_f32x4(F32x4::from_array(xs)).to_array();
            for k in 0..4 {
                let exp = xs[k].exp2();
                assert_rel_or_abs(got[k], exp, 1e-5, 1e-37, &format!("exp2({})", xs[k]));
            }
        }
    }

    #[test]
    fn test_ln_log2_accuracy() {
        let n = 4000;
        for i in (0..n).step_by(4) {
            let mut xs = [0.0f32; 4];
            for k in 0..4 {
                let t = (i + k) as f32 / n as f32;
                xs[k] = 10.0f32.powf(-10.0 + t * 20.0);
            }
            let got_ln = ln_f32x4(F32x4::from_array(xs)).to_array();
            let got_log2 = log2_f32x4(F32x4::from_array(xs)).to_array();
            for k in 0..4 {
                assert_rel_or_abs(got_ln[k], xs[k].ln(), 1e-5, 1e-6, &format!("ln({})", xs[k]));
                assert_rel_or_abs(
                    got_log2[k],
                    xs[k].log2(),
                    1e-5,
                    1e-6,
                    &format!("log2({})", xs[k]),
                );
            }
        }
    }

    #[test]
    fn test_pow_accuracy() {
        let bases = [1e-4f32, 0.05, 0.5, 0.99, 1.0, 1.01, 1.5, 2.5, 10.0, 40.0];
        let exps = [0.0f32, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0];
        let mut pairs = Vec::new();
        for &b in &bases {
            for &e in &exps {
                if b.powf(e) < 1e35 && b.powf(e) > 1e-35 {
                    pairs.push((b, e));
                }
            }
        }
        while pairs.len() % 4 != 0 {
            pairs.push((1.5, 2.0));
        }
        for chunk in pairs.chunks_exact(4) {
            let b = F32x4::from_array([chunk[0].0, chunk[1].0, chunk[2].0, chunk[3].0]);
            let e = F32x4::from_array([chunk[0].1, chunk[1].1, chunk[2].1, chunk[3].1]);
            let got = pow_f32x4(b, e).to_array();
            for k in 0..4 {
                let expected = chunk[k].0.powf(chunk[k].1);
                assert_rel_or_abs(
                    got[k],
                    expected,
                    1e-5,
                    1e-6,
                    &format!("pow({}, {})", chunk[k].0, chunk[k].1),
                );
            }
        }
    }

    #[test]
    fn test_tanh_accuracy() {
        let mut xs = Vec::new();
        for i in 0..4000 {
            let t = i as f32 / 3999.0;
            xs.push(-20.0 + t * 40.0);
        }
        // Extra dense coverage around 0 and the 0.1 transition
        for i in -200..200 {
            xs.push(i as f32 * 0.001);
        }
        while xs.len() % 4 != 0 {
            xs.push(0.0);
        }
        for chunk in xs.chunks_exact(4) {
            let got = tanh_f32x4(F32x4::from_array([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .to_array();
            for k in 0..4 {
                let expected = chunk[k].tanh();
                assert_rel_or_abs(got[k], expected, 1e-5, 1e-6, &format!("tanh({})", chunk[k]));
            }
        }
    }

    #[test]
    fn test_horizontal_reductions() {
        let v = F32x4::from_array([-3.5, 2.0, 10.25, -0.5]);
        assert!((v.horizontal_sum_f64() - 8.25).abs() < 1e-12);
        assert_eq!(v.horizontal_min(), -3.5);
        assert_eq!(v.horizontal_max(), 10.25);

        let infs = F32x4::from_array([f32::INFINITY, 4.0, f32::INFINITY, 1.5]);
        assert_eq!(infs.horizontal_min(), 1.5);

        let neginfs = F32x4::from_array([f32::NEG_INFINITY, -2.0, f32::NEG_INFINITY, -5.0]);
        assert_eq!(neginfs.horizontal_max(), -2.0);
    }

    #[test]
    fn test_exp_neg_and_f32x8() {
        let mut ots = Vec::new();
        for i in 0..4000 {
            ots.push(i as f32 * 0.025); // 0..100
        }
        for chunk in ots.chunks_exact(8) {
            let v = F32x8::load(chunk);
            let got = exp_neg_f32x8(v);
            let a0 = got.0.to_array();
            let a1 = got.1.to_array();
            for k in 0..4 {
                assert_rel_or_abs(
                    a0[k],
                    (-chunk[k]).exp(),
                    1e-5,
                    1e-37,
                    &format!("exp_neg({})", chunk[k]),
                );
                assert_rel_or_abs(
                    a1[k],
                    (-chunk[k + 4]).exp(),
                    1e-5,
                    1e-37,
                    &format!("exp_neg({})", chunk[k + 4]),
                );
            }
        }

        let v8 = F32x8::load(&[1.0, -3.5, 2.0, 10.25, -0.5, 4.0, -7.0, 3.25]);
        assert!((v8.horizontal_sum_f64() - 9.5).abs() < 1e-12);
        assert_eq!(v8.horizontal_min(), -7.0);
        assert_eq!(v8.horizontal_max(), 10.25);
    }
}
