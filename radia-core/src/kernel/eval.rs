//! Batched SIMD optical-thickness computation and dose/statistics evaluation kernels.

use glam::Vec3A;

use crate::csg::{CsgEvaluator, World};
use crate::kernel::KernelScratch;
use crate::kernel::buildup_select::{LastTwoBlocks, NONE_MAT, select_buildup_u32};
use crate::physics::MaterialPhysicsTable;
use crate::primitive::BATCH_SIZE;
use crate::simd_math::{F32x4, F32x8, exp_neg_f32x4, exp_neg_f32x8};
use crate::source::PointSource;
use crate::stats::{DetectorStats, SegStats};

/// Shared per-batch geometric and buildup-selection state produced by ray tracing.
struct TracedBatch {
    batch_len: usize,
    padded8: usize,
    all_valid: bool,
    uniform_pair: bool,
    seen_valid: bool,
    first_lm: u32,
    first_pm: u32,
    last_mats: [u32; BATCH_SIZE],
    last_lens: [f32; BATCH_SIZE],
    prev_mats: [u32; BATCH_SIZE],
    prev_lens: [f32; BATCH_SIZE],
}

/// Computes per-ray optical thickness for energy group `ig` into a stack-resident
/// `[f32; BATCH_SIZE]` buffer using contiguous 8-wide SIMD FMA over touched materials.
#[inline(always)]
fn fill_ot_group(
    touched_mats: &[usize],
    mat_len: &[f32],
    mu_data: &[f32],
    num_groups: usize,
    ig: usize,
    padded8: usize,
    ot_out: &mut [f32; BATCH_SIZE],
) {
    match touched_mats {
        [] => {
            ot_out[..padded8].fill(0.0);
        }
        [m0] => {
            let mu0 = F32x8::splat(mu_data[*m0 * num_groups + ig]);
            let s0: &[f32; BATCH_SIZE] = (&mat_len[*m0 * BATCH_SIZE..(*m0 + 1) * BATCH_SIZE])
                .try_into()
                .unwrap();
            for i in (0..padded8).step_by(8) {
                F32x8::load(&s0[i..]).mul(mu0).store(&mut ot_out[i..]);
            }
        }
        [m0, m1] => {
            let mu0 = F32x8::splat(mu_data[*m0 * num_groups + ig]);
            let mu1 = F32x8::splat(mu_data[*m1 * num_groups + ig]);
            let s0: &[f32; BATCH_SIZE] = (&mat_len[*m0 * BATCH_SIZE..(*m0 + 1) * BATCH_SIZE])
                .try_into()
                .unwrap();
            let s1: &[f32; BATCH_SIZE] = (&mat_len[*m1 * BATCH_SIZE..(*m1 + 1) * BATCH_SIZE])
                .try_into()
                .unwrap();
            for i in (0..padded8).step_by(8) {
                let v0 = F32x8::load(&s0[i..]).mul(mu0);
                F32x8::load(&s1[i..])
                    .mul_add(mu1, v0)
                    .store(&mut ot_out[i..]);
            }
        }
        [m0, m1, m2] => {
            let mu0 = F32x8::splat(mu_data[*m0 * num_groups + ig]);
            let mu1 = F32x8::splat(mu_data[*m1 * num_groups + ig]);
            let mu2 = F32x8::splat(mu_data[*m2 * num_groups + ig]);
            let s0: &[f32; BATCH_SIZE] = (&mat_len[*m0 * BATCH_SIZE..(*m0 + 1) * BATCH_SIZE])
                .try_into()
                .unwrap();
            let s1: &[f32; BATCH_SIZE] = (&mat_len[*m1 * BATCH_SIZE..(*m1 + 1) * BATCH_SIZE])
                .try_into()
                .unwrap();
            let s2: &[f32; BATCH_SIZE] = (&mat_len[*m2 * BATCH_SIZE..(*m2 + 1) * BATCH_SIZE])
                .try_into()
                .unwrap();
            for i in (0..padded8).step_by(8) {
                let v0 = F32x8::load(&s0[i..]).mul(mu0);
                let v1 = F32x8::load(&s1[i..]).mul_add(mu1, v0);
                F32x8::load(&s2[i..])
                    .mul_add(mu2, v1)
                    .store(&mut ot_out[i..]);
            }
        }
        _ => {
            let m0 = touched_mats[0];
            let mu0 = F32x8::splat(mu_data[m0 * num_groups + ig]);
            let s0: &[f32; BATCH_SIZE] = (&mat_len[m0 * BATCH_SIZE..(m0 + 1) * BATCH_SIZE])
                .try_into()
                .unwrap();
            for i in (0..padded8).step_by(8) {
                F32x8::load(&s0[i..]).mul(mu0).store(&mut ot_out[i..]);
            }
            for &m in &touched_mats[1..] {
                let mu = F32x8::splat(mu_data[m * num_groups + ig]);
                let sm: &[f32; BATCH_SIZE] = (&mat_len[m * BATCH_SIZE..(m + 1) * BATCH_SIZE])
                    .try_into()
                    .unwrap();
                for i in (0..padded8).step_by(8) {
                    let cur = F32x8::load(&ot_out[i..]);
                    F32x8::load(&sm[i..])
                        .mul_add(mu, cur)
                        .store(&mut ot_out[i..]);
                }
            }
        }
    }
}

/// Evaluates the fast dose-only path (`COLLECT_STATS == false`) for one traced ray batch.
#[inline(always)]
fn eval_batch_fast(
    physics: &MaterialPhysicsTable,
    prefactors: &[f32],
    mu_data: &[f32],
    no_buildup: bool,
    traced: &TracedBatch,
    scratch: &KernelScratch,
    ot_group: &mut [f32; BATCH_SIZE],
) -> f64 {
    let num_groups = prefactors.len();
    let padded8 = traced.padded8;
    let batch_len = traced.batch_len;
    let mut source_doses = [0.0f32; BATCH_SIZE];

    if no_buildup {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = crate::simd_math::avx2::is_available();

        for (ig, &pf) in prefactors.iter().enumerate() {
            fill_ot_group(
                &scratch.touched_mats,
                &scratch.mat_len,
                mu_data,
                num_groups,
                ig,
                padded8,
                ot_group,
            );
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    crate::simd_math::avx2::accum_exp_neg_batch(
                        ot_group,
                        padded8,
                        pf,
                        &mut source_doses,
                    );
                }
                continue;
            }
            let pref = F32x8::splat(pf);
            for i in (0..padded8).step_by(8) {
                let ot8 = F32x8::load(&ot_group[i..]);
                let att8 = exp_neg_f32x8(ot8);
                let cur = F32x8::load(&source_doses[i..]);
                pref.mul_add(att8, cur).store(&mut source_doses[i..]);
            }
        }
    } else if traced.uniform_pair && traced.all_valid && traced.seen_valid {
        for (ig, &pf) in prefactors.iter().enumerate() {
            fill_ot_group(
                &scratch.touched_mats,
                &scratch.mat_len,
                mu_data,
                num_groups,
                ig,
                padded8,
                ot_group,
            );
            let pref8 = F32x8::splat(pf);

            if traced.first_lm == NONE_MAT {
                for i in (0..padded8).step_by(8) {
                    let ot8 = F32x8::load(&ot_group[i..]);
                    let val8 = exp_neg_f32x8(ot8);
                    let cur = F32x8::load(&source_doses[i..]);
                    pref8.mul_add(val8, cur).store(&mut source_doses[i..]);
                }
            } else if traced.first_pm == NONE_MAT {
                let lm = traced.first_lm as usize;
                for i in (0..padded8).step_by(8) {
                    let ot8 = F32x8::load(&ot_group[i..]);
                    let val8 = physics.eval_attenuated_buildup_x8(lm, ig, ot8);
                    let cur = F32x8::load(&source_doses[i..]);
                    pref8.mul_add(val8, cur).store(&mut source_doses[i..]);
                }
            } else {
                let lm = traced.first_lm as usize;
                let pm = traced.first_pm as usize;
                let mu_l = F32x4::splat(mu_data[lm * num_groups + ig]);
                let mu_p = F32x4::splat(mu_data[pm * num_groups + ig]);
                for i in (0..padded8).step_by(8) {
                    let l0 = F32x4::load(&traced.last_lens[i..]).mul(mu_l);
                    let p0 = F32x4::load(&traced.prev_lens[i..]).mul(mu_p);
                    let l1 = F32x4::load(&traced.last_lens[i + 4..]).mul(mu_l);
                    let p1 = F32x4::load(&traced.prev_lens[i + 4..]).mul(mu_p);
                    let u0 = p0.cmp_gt(l0);
                    let u1 = p1.cmp_gt(l1);
                    let m0 = u0.bitmask();
                    let m1 = u1.bitmask();
                    let ot8 = F32x8::load(&ot_group[i..]);

                    let val8 = if m0 == 0 && m1 == 0 {
                        physics.eval_attenuated_buildup_x8(lm, ig, ot8)
                    } else if m0 == 0xF && m1 == 0xF {
                        physics.eval_attenuated_buildup_x8(pm, ig, ot8)
                    } else {
                        let v0 = if m0 == 0 {
                            physics.eval_attenuated_buildup_x4(lm, ig, ot8.0)
                        } else if m0 == 0xF {
                            physics.eval_attenuated_buildup_x4(pm, ig, ot8.0)
                        } else {
                            let vl = physics.eval_attenuated_buildup_x4(lm, ig, ot8.0);
                            let vp = physics.eval_attenuated_buildup_x4(pm, ig, ot8.0);
                            F32x4::select(u0, vp, vl)
                        };
                        let v1 = if m1 == 0 {
                            physics.eval_attenuated_buildup_x4(lm, ig, ot8.1)
                        } else if m1 == 0xF {
                            physics.eval_attenuated_buildup_x4(pm, ig, ot8.1)
                        } else {
                            let vl = physics.eval_attenuated_buildup_x4(lm, ig, ot8.1);
                            let vp = physics.eval_attenuated_buildup_x4(pm, ig, ot8.1);
                            F32x4::select(u1, vp, vl)
                        };
                        F32x8(v0, v1)
                    };
                    let cur = F32x8::load(&source_doses[i..]);
                    pref8.mul_add(val8, cur).store(&mut source_doses[i..]);
                }
            }
        }
    } else {
        let mut bmat = [NONE_MAT; BATCH_SIZE];
        for (ig, &pf) in prefactors.iter().enumerate() {
            fill_ot_group(
                &scratch.touched_mats,
                &scratch.mat_len,
                mu_data,
                num_groups,
                ig,
                padded8,
                ot_group,
            );
            let pref = F32x4::splat(pf);

            for i in 0..batch_len {
                bmat[i] = select_buildup_u32(
                    traced.last_mats[i],
                    traced.last_lens[i],
                    traced.prev_mats[i],
                    traced.prev_lens[i],
                    mu_data,
                    num_groups,
                    ig,
                );
            }

            for i in (0..batch_len).step_by(4) {
                if i + 4 <= batch_len
                    && bmat[i] == bmat[i + 1]
                    && bmat[i] == bmat[i + 2]
                    && bmat[i] == bmat[i + 3]
                {
                    let ot4 = F32x4::load(&ot_group[i..]);
                    let val4 = if bmat[i] != NONE_MAT {
                        physics.eval_attenuated_buildup_x4(bmat[i] as usize, ig, ot4)
                    } else {
                        exp_neg_f32x4(ot4)
                    };
                    let cur = F32x4::load(&source_doses[i..]);
                    pref.mul_add(val4, cur).store(&mut source_doses[i..]);
                } else {
                    let end = (i + 4).min(batch_len);
                    for k in i..end {
                        let total_ot = ot_group[k];
                        let buildup = if bmat[k] != NONE_MAT {
                            physics.get_buildup(bmat[k] as usize, ig, total_ot)
                        } else {
                            1.0
                        };
                        source_doses[k] += pf * (-total_ot).exp() * buildup;
                    }
                }
            }
        }
    }

    // Note: invalid/padded lanes have `inv_4pi_dist2[i] == 0.0`, so SIMD summation is exact.
    let mut batch_dose8 = F32x8::splat(0.0);
    for i in (0..padded8).step_by(8) {
        let geo8 = F32x8::load(&scratch.batch.inv_4pi_dist2[i..]);
        let sd8 = F32x8::load(&source_doses[i..]);
        batch_dose8 = geo8.mul_add(sd8, batch_dose8);
    }
    batch_dose8.horizontal_sum_f64()
}

/// Evaluates dose rate and detailed statistics (`COLLECT_STATS == true`) for one traced ray batch.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_batch_with_stats(
    physics: &MaterialPhysicsTable,
    prefactors: &[f32],
    mu_data: &[f32],
    no_buildup: bool,
    traced: &TracedBatch,
    scratch: &KernelScratch,
    ot_group: &mut [f32; BATCH_SIZE],
    st: &mut DetectorStats,
) -> f64 {
    let mut batch_dose = 0.0f64;
    let num_groups = prefactors.len();
    let padded8 = traced.padded8;
    let batch_len = traced.batch_len;
    let all_valid = traced.all_valid;
    let geo_slice = &scratch.batch.inv_4pi_dist2;
    let valid_slice = &scratch.batch.valid;
    let full_valid = all_valid && batch_len == BATCH_SIZE;

    if no_buildup {
        for (ig, &pf) in prefactors.iter().enumerate() {
            fill_ot_group(
                &scratch.touched_mats,
                &scratch.mat_len,
                mu_data,
                num_groups,
                ig,
                padded8,
                ot_group,
            );

            if traced.uniform_pair && full_valid {
                if traced.first_lm == NONE_MAT {
                    st.buildup_freq[0] += BATCH_SIZE;
                } else if traced.first_pm == NONE_MAT {
                    st.buildup_freq[traced.first_lm as usize + 1] += BATCH_SIZE;
                } else {
                    let mu_l = F32x4::splat(mu_data[traced.first_lm as usize * num_groups + ig]);
                    let mu_p = F32x4::splat(mu_data[traced.first_pm as usize * num_groups + ig]);
                    let mut prev_cnt = 0usize;
                    for i in (0..BATCH_SIZE).step_by(4) {
                        let l_ot = F32x4::load(&traced.last_lens[i..]).mul(mu_l);
                        let p_ot = F32x4::load(&traced.prev_lens[i..]).mul(mu_p);
                        prev_cnt += p_ot.cmp_gt(l_ot).bitmask().count_ones() as usize;
                    }
                    st.buildup_freq[traced.first_pm as usize + 1] += prev_cnt;
                    st.buildup_freq[traced.first_lm as usize + 1] += BATCH_SIZE - prev_cnt;
                }
            } else {
                for i in 0..batch_len {
                    if all_valid || valid_slice[i] {
                        let bm = select_buildup_u32(
                            traced.last_mats[i],
                            traced.last_lens[i],
                            traced.prev_mats[i],
                            traced.prev_lens[i],
                            mu_data,
                            num_groups,
                            ig,
                        );
                        st.buildup_freq[if bm == NONE_MAT { 0 } else { bm as usize + 1 }] += 1;
                    }
                }
            }

            if full_valid {
                let mut ga_sum8 = F32x8::splat(0.0);
                let mut ga_min8 = F32x8::splat(f32::INFINITY);
                let mut ga_max8 = F32x8::splat(f32::NEG_INFINITY);
                for i in (0..BATCH_SIZE).step_by(8) {
                    let ot8 = F32x8::load(&ot_group[i..]);
                    let att8 = exp_neg_f32x8(ot8);
                    let geo8 = F32x8::load(&geo_slice[i..]);
                    let ga8 = att8.mul(geo8);
                    ga_sum8 = ga_sum8.add(ga8);
                    ga_min8 = ga_min8.min(ga8);
                    ga_max8 = ga_max8.max(ga8);
                }
                let batch_ga_sum = ga_sum8.horizontal_sum_f64();
                let batch_ga_min = ga_min8.horizontal_min();
                let batch_ga_max = ga_max8.horizontal_max();

                let g = &mut st.groups[ig];
                g.count += BATCH_SIZE;
                g.geo_att_sum += batch_ga_sum;
                g.geo_att_min = g.geo_att_min.min(batch_ga_min);
                g.geo_att_max = g.geo_att_max.max(batch_ga_max);
                g.buildup_sum += BATCH_SIZE as f64;
                g.buildup_min = g.buildup_min.min(1.0);
                g.buildup_max = g.buildup_max.max(1.0);
                g.geo_tot_sum += batch_ga_sum;
                g.geo_tot_min = g.geo_tot_min.min(batch_ga_min);
                g.geo_tot_max = g.geo_tot_max.max(batch_ga_max);
                batch_dose += (pf as f64) * batch_ga_sum;
            } else {
                let mut ga_sum4 = F32x4::splat(0.0);
                let mut ga_min4 = F32x4::splat(f32::INFINITY);
                let mut ga_max4 = F32x4::splat(f32::NEG_INFINITY);
                let mut s_ga_sum = 0.0f64;
                let mut s_ga_min = f32::INFINITY;
                let mut s_ga_max = f32::NEG_INFINITY;
                let mut valid_count = 0usize;

                for i in (0..batch_len).step_by(4) {
                    if i + 4 <= batch_len
                        && (all_valid
                            || (valid_slice[i]
                                && valid_slice[i + 1]
                                && valid_slice[i + 2]
                                && valid_slice[i + 3]))
                    {
                        let ot4 = F32x4::load(&ot_group[i..]);
                        let att4 = exp_neg_f32x4(ot4);
                        let geo4 = F32x4::load(&geo_slice[i..]);
                        let ga4 = att4.mul(geo4);
                        ga_sum4 = ga_sum4.add(ga4);
                        ga_min4 = ga_min4.min(ga4);
                        ga_max4 = ga_max4.max(ga4);
                        valid_count += 4;
                    } else {
                        let end = (i + 4).min(batch_len);
                        for k in i..end {
                            if !all_valid && !valid_slice[k] {
                                continue;
                            }
                            let ga = (-ot_group[k]).exp() * geo_slice[k];
                            s_ga_sum += ga as f64;
                            s_ga_min = s_ga_min.min(ga);
                            s_ga_max = s_ga_max.max(ga);
                            valid_count += 1;
                        }
                    }
                }

                if valid_count > 0 {
                    let batch_ga_sum = ga_sum4.horizontal_sum_f64() + s_ga_sum;
                    let batch_ga_min = ga_min4.horizontal_min().min(s_ga_min);
                    let batch_ga_max = ga_max4.horizontal_max().max(s_ga_max);

                    let g = &mut st.groups[ig];
                    g.count += valid_count;
                    g.geo_att_sum += batch_ga_sum;
                    g.geo_att_min = g.geo_att_min.min(batch_ga_min);
                    g.geo_att_max = g.geo_att_max.max(batch_ga_max);
                    g.buildup_sum += valid_count as f64;
                    g.buildup_min = g.buildup_min.min(1.0);
                    g.buildup_max = g.buildup_max.max(1.0);
                    g.geo_tot_sum += batch_ga_sum;
                    g.geo_tot_min = g.geo_tot_min.min(batch_ga_min);
                    g.geo_tot_max = g.geo_tot_max.max(batch_ga_max);

                    batch_dose += (pf as f64) * batch_ga_sum;
                }
            }
        }
    } else if traced.uniform_pair && full_valid {
        for (ig, &pf) in prefactors.iter().enumerate() {
            fill_ot_group(
                &scratch.touched_mats,
                &scratch.mat_len,
                mu_data,
                num_groups,
                ig,
                BATCH_SIZE,
                ot_group,
            );

            let mut ga_sum8 = F32x8::splat(0.0);
            let mut ga_min8 = F32x8::splat(f32::INFINITY);
            let mut ga_max8 = F32x8::splat(f32::NEG_INFINITY);
            let mut b_sum8 = F32x8::splat(0.0);
            let mut b_min8 = F32x8::splat(f32::INFINITY);
            let mut b_max8 = F32x8::splat(f32::NEG_INFINITY);
            let mut gt_sum8 = F32x8::splat(0.0);
            let mut gt_min8 = F32x8::splat(f32::INFINITY);
            let mut gt_max8 = F32x8::splat(f32::NEG_INFINITY);

            if traced.first_lm == NONE_MAT {
                let one = F32x8::splat(1.0);
                for i in (0..BATCH_SIZE).step_by(8) {
                    let ot8 = F32x8::load(&ot_group[i..]);
                    let att8 = exp_neg_f32x8(ot8);
                    let geo8 = F32x8::load(&geo_slice[i..]);
                    let ga8 = att8.mul(geo8);
                    ga_sum8 = ga_sum8.add(ga8);
                    ga_min8 = ga_min8.min(ga8);
                    ga_max8 = ga_max8.max(ga8);
                    b_sum8 = b_sum8.add(one);
                    b_min8 = b_min8.min(one);
                    b_max8 = b_max8.max(one);
                    gt_sum8 = gt_sum8.add(ga8);
                    gt_min8 = gt_min8.min(ga8);
                    gt_max8 = gt_max8.max(ga8);
                }
                st.buildup_freq[0] += BATCH_SIZE;
            } else if traced.first_pm == NONE_MAT {
                let lm = traced.first_lm as usize;
                for i in (0..BATCH_SIZE).step_by(8) {
                    let ot8 = F32x8::load(&ot_group[i..]);
                    let (att8, b8) = physics.eval_att_and_buildup_x8(lm, ig, ot8);
                    let geo8 = F32x8::load(&geo_slice[i..]);
                    let ga8 = att8.mul(geo8);
                    let gt8 = ga8.mul(b8);
                    ga_sum8 = ga_sum8.add(ga8);
                    ga_min8 = ga_min8.min(ga8);
                    ga_max8 = ga_max8.max(ga8);
                    b_sum8 = b_sum8.add(b8);
                    b_min8 = b_min8.min(b8);
                    b_max8 = b_max8.max(b8);
                    gt_sum8 = gt_sum8.add(gt8);
                    gt_min8 = gt_min8.min(gt8);
                    gt_max8 = gt_max8.max(gt8);
                }
                st.buildup_freq[lm + 1] += BATCH_SIZE;
            } else {
                let lm = traced.first_lm as usize;
                let pm = traced.first_pm as usize;
                let mu_l = F32x4::splat(mu_data[lm * num_groups + ig]);
                let mu_p = F32x4::splat(mu_data[pm * num_groups + ig]);
                let mut prev_cnt = 0usize;

                for i in (0..BATCH_SIZE).step_by(8) {
                    let l0 = F32x4::load(&traced.last_lens[i..]).mul(mu_l);
                    let p0 = F32x4::load(&traced.prev_lens[i..]).mul(mu_p);
                    let l1 = F32x4::load(&traced.last_lens[i + 4..]).mul(mu_l);
                    let p1 = F32x4::load(&traced.prev_lens[i + 4..]).mul(mu_p);
                    let u0 = p0.cmp_gt(l0);
                    let u1 = p1.cmp_gt(l1);
                    let m0 = u0.bitmask();
                    let m1 = u1.bitmask();
                    let ot8 = F32x8::load(&ot_group[i..]);

                    let (att8, b8) = if m0 == 0 && m1 == 0 {
                        physics.eval_att_and_buildup_x8(lm, ig, ot8)
                    } else if m0 == 0xF && m1 == 0xF {
                        prev_cnt += 8;
                        physics.eval_att_and_buildup_x8(pm, ig, ot8)
                    } else {
                        let (a0, b0) = if m0 == 0 {
                            physics.eval_att_and_buildup_x4(lm, ig, ot8.0)
                        } else if m0 == 0xF {
                            prev_cnt += 4;
                            physics.eval_att_and_buildup_x4(pm, ig, ot8.0)
                        } else {
                            prev_cnt += m0.count_ones() as usize;
                            let (att_l, b_l) = physics.eval_att_and_buildup_x4(lm, ig, ot8.0);
                            let (_, b_p) = physics.eval_att_and_buildup_x4(pm, ig, ot8.0);
                            (att_l, F32x4::select(u0, b_p, b_l))
                        };
                        let (a1, b1) = if m1 == 0 {
                            physics.eval_att_and_buildup_x4(lm, ig, ot8.1)
                        } else if m1 == 0xF {
                            prev_cnt += 4;
                            physics.eval_att_and_buildup_x4(pm, ig, ot8.1)
                        } else {
                            prev_cnt += m1.count_ones() as usize;
                            let (att_l, b_l) = physics.eval_att_and_buildup_x4(lm, ig, ot8.1);
                            let (_, b_p) = physics.eval_att_and_buildup_x4(pm, ig, ot8.1);
                            (att_l, F32x4::select(u1, b_p, b_l))
                        };
                        (F32x8(a0, a1), F32x8(b0, b1))
                    };

                    let geo8 = F32x8::load(&geo_slice[i..]);
                    let ga8 = att8.mul(geo8);
                    let gt8 = ga8.mul(b8);
                    ga_sum8 = ga_sum8.add(ga8);
                    ga_min8 = ga_min8.min(ga8);
                    ga_max8 = ga_max8.max(ga8);
                    b_sum8 = b_sum8.add(b8);
                    b_min8 = b_min8.min(b8);
                    b_max8 = b_max8.max(b8);
                    gt_sum8 = gt_sum8.add(gt8);
                    gt_min8 = gt_min8.min(gt8);
                    gt_max8 = gt_max8.max(gt8);
                }
                st.buildup_freq[pm + 1] += prev_cnt;
                st.buildup_freq[lm + 1] += BATCH_SIZE - prev_cnt;
            }

            let batch_ga_sum = ga_sum8.horizontal_sum_f64();
            let batch_b_sum = b_sum8.horizontal_sum_f64();
            let batch_gt_sum = gt_sum8.horizontal_sum_f64();

            let g = &mut st.groups[ig];
            g.count += BATCH_SIZE;
            g.geo_att_sum += batch_ga_sum;
            g.geo_att_min = g.geo_att_min.min(ga_min8.horizontal_min());
            g.geo_att_max = g.geo_att_max.max(ga_max8.horizontal_max());
            g.buildup_sum += batch_b_sum;
            g.buildup_min = g.buildup_min.min(b_min8.horizontal_min());
            g.buildup_max = g.buildup_max.max(b_max8.horizontal_max());
            g.geo_tot_sum += batch_gt_sum;
            g.geo_tot_min = g.geo_tot_min.min(gt_min8.horizontal_min());
            g.geo_tot_max = g.geo_tot_max.max(gt_max8.horizontal_max());

            batch_dose += (pf as f64) * batch_gt_sum;
        }
    } else {
        let mut bmat = [NONE_MAT; BATCH_SIZE];
        for (ig, &pf) in prefactors.iter().enumerate() {
            fill_ot_group(
                &scratch.touched_mats,
                &scratch.mat_len,
                mu_data,
                num_groups,
                ig,
                padded8,
                ot_group,
            );

            for i in 0..batch_len {
                bmat[i] = select_buildup_u32(
                    traced.last_mats[i],
                    traced.last_lens[i],
                    traced.prev_mats[i],
                    traced.prev_lens[i],
                    mu_data,
                    num_groups,
                    ig,
                );
            }

            let mut ga_sum4 = F32x4::splat(0.0);
            let mut ga_min4 = F32x4::splat(f32::INFINITY);
            let mut ga_max4 = F32x4::splat(f32::NEG_INFINITY);
            let mut b_sum4 = F32x4::splat(0.0);
            let mut b_min4 = F32x4::splat(f32::INFINITY);
            let mut b_max4 = F32x4::splat(f32::NEG_INFINITY);
            let mut gt_sum4 = F32x4::splat(0.0);
            let mut gt_min4 = F32x4::splat(f32::INFINITY);
            let mut gt_max4 = F32x4::splat(f32::NEG_INFINITY);

            let mut s_ga_sum = 0.0f64;
            let mut s_ga_min = f32::INFINITY;
            let mut s_ga_max = f32::NEG_INFINITY;
            let mut s_b_sum = 0.0f64;
            let mut s_b_min = f32::INFINITY;
            let mut s_b_max = f32::NEG_INFINITY;
            let mut s_gt_sum = 0.0f64;
            let mut s_gt_min = f32::INFINITY;
            let mut s_gt_max = f32::NEG_INFINITY;
            let mut valid_count = 0usize;

            for i in (0..batch_len).step_by(4) {
                if i + 4 <= batch_len
                    && (all_valid
                        || (valid_slice[i]
                            && valid_slice[i + 1]
                            && valid_slice[i + 2]
                            && valid_slice[i + 3]))
                    && bmat[i] == bmat[i + 1]
                    && bmat[i] == bmat[i + 2]
                    && bmat[i] == bmat[i + 3]
                {
                    let ot4 = F32x4::load(&ot_group[i..]);
                    let (att4, b4) = if bmat[i] != NONE_MAT {
                        physics.eval_att_and_buildup_x4(bmat[i] as usize, ig, ot4)
                    } else {
                        (exp_neg_f32x4(ot4), F32x4::splat(1.0))
                    };
                    let geo4 = F32x4::load(&geo_slice[i..]);
                    let ga4 = att4.mul(geo4);
                    let gt4 = ga4.mul(b4);

                    ga_sum4 = ga_sum4.add(ga4);
                    ga_min4 = ga_min4.min(ga4);
                    ga_max4 = ga_max4.max(ga4);
                    b_sum4 = b_sum4.add(b4);
                    b_min4 = b_min4.min(b4);
                    b_max4 = b_max4.max(b4);
                    gt_sum4 = gt_sum4.add(gt4);
                    gt_min4 = gt_min4.min(gt4);
                    gt_max4 = gt_max4.max(gt4);

                    let slot = if bmat[i] == NONE_MAT {
                        0
                    } else {
                        bmat[i] as usize + 1
                    };
                    st.buildup_freq[slot] += 4;
                    valid_count += 4;
                } else {
                    let end = (i + 4).min(batch_len);
                    for k in i..end {
                        if !all_valid && !valid_slice[k] {
                            continue;
                        }
                        let bm = bmat[k];
                        let slot = if bm == NONE_MAT { 0 } else { bm as usize + 1 };
                        st.buildup_freq[slot] += 1;
                        let total_ot = ot_group[k];
                        let att = (-total_ot).exp();
                        let b = if bm != NONE_MAT {
                            physics.get_buildup(bm as usize, ig, total_ot)
                        } else {
                            1.0
                        };
                        let ga = att * geo_slice[k];
                        let gt = ga * b;

                        s_ga_sum += ga as f64;
                        s_ga_min = s_ga_min.min(ga);
                        s_ga_max = s_ga_max.max(ga);
                        s_b_sum += b as f64;
                        s_b_min = s_b_min.min(b);
                        s_b_max = s_b_max.max(b);
                        s_gt_sum += gt as f64;
                        s_gt_min = s_gt_min.min(gt);
                        s_gt_max = s_gt_max.max(gt);
                        valid_count += 1;
                    }
                }
            }

            if valid_count > 0 {
                let batch_ga_sum = ga_sum4.horizontal_sum_f64() + s_ga_sum;
                let batch_b_sum = b_sum4.horizontal_sum_f64() + s_b_sum;
                let batch_gt_sum = gt_sum4.horizontal_sum_f64() + s_gt_sum;

                let g = &mut st.groups[ig];
                g.count += valid_count;
                g.geo_att_sum += batch_ga_sum;
                g.geo_att_min = g.geo_att_min.min(ga_min4.horizontal_min().min(s_ga_min));
                g.geo_att_max = g.geo_att_max.max(ga_max4.horizontal_max().max(s_ga_max));
                g.buildup_sum += batch_b_sum;
                g.buildup_min = g.buildup_min.min(b_min4.horizontal_min().min(s_b_min));
                g.buildup_max = g.buildup_max.max(b_max4.horizontal_max().max(s_b_max));
                g.geo_tot_sum += batch_gt_sum;
                g.geo_tot_min = g.geo_tot_min.min(gt_min4.horizontal_min().min(s_gt_min));
                g.geo_tot_max = g.geo_tot_max.max(gt_max4.horizontal_max().max(s_gt_max));

                batch_dose += (pf as f64) * batch_gt_sum;
            }
        }
    }

    batch_dose
}

/// Core chunked point-kernel driver executing ray batches of size up to `BATCH_SIZE`.
#[allow(clippy::too_many_arguments)]
pub(super) fn calculate_dose_rate_inner<const COLLECT_STATS: bool>(
    physics: &MaterialPhysicsTable,
    world: &World,
    evaluator: &CsgEvaluator<'_>,
    prefactors: &[f32],
    detector_position: Vec3A,
    sources: &[PointSource],
    mut stats: Option<&mut DetectorStats>,
    scratch: &mut KernelScratch,
) -> f64 {
    let mut total_dose = 0.0f64;
    let num_groups = prefactors.len();
    let num_materials = physics.num_materials();
    let n_prims = world.primitives.len();
    let mu_data = physics.get_mu_data();
    let no_buildup = physics.all_buildup_constant_one();
    let track_buildup_mat = COLLECT_STATS || !no_buildup;
    let has_rpps = world.primitives.has_rpps();

    scratch.ensure_capacity(n_prims, num_materials);

    if COLLECT_STATS {
        let st = stats
            .as_deref()
            .expect("stats must be provided when COLLECT_STATS is true");
        debug_assert!(st.segs.len() > num_materials);
        debug_assert!(st.buildup_freq.len() > num_materials);
        debug_assert!(st.groups.len() >= num_groups);
    }

    let mut ot_group = [0.0f32; BATCH_SIZE];

    for source_batch in sources.chunks(BATCH_SIZE) {
        let batch_len = source_batch.len();
        scratch
            .batch
            .fill_from_sources(source_batch, detector_position, has_rpps);

        if n_prims > 0 {
            world.primitives.get_ranges_and_masks_soa(
                &scratch.batch,
                &mut scratch.t_mins,
                &mut scratch.t_maxs,
                &mut scratch.masks,
            );
        }

        let padded8 = scratch.batch.padded_len_8();
        scratch.begin_batch();

        let mut last_mats = [NONE_MAT; BATCH_SIZE];
        let mut last_lens = [0.0f32; BATCH_SIZE];
        let mut prev_mats = [NONE_MAT; BATCH_SIZE];
        let mut prev_lens = [0.0f32; BATCH_SIZE];
        let mut uniform_pair = true;
        let mut seen_valid = false;
        let mut first_lm = NONE_MAT;
        let mut first_pm = NONE_MAT;
        let all_valid = scratch.batch.all_valid;

        {
            let segs: &mut [SegStats] = if COLLECT_STATS {
                &mut stats.as_deref_mut().unwrap().segs
            } else {
                &mut []
            };

            for i in 0..batch_len {
                if !all_valid && !scratch.batch.valid[i] {
                    continue;
                }
                let ray_len = scratch.batch.ray_len[i];
                let mut blocks = LastTwoBlocks::new();

                let cur_gen = scratch.cur_gen;
                let mat_gen = &mut scratch.mat_gen;
                let mat_len = &mut scratch.mat_len;
                let touched_mats = &mut scratch.touched_mats;

                world.trace_ray_fast_soa::<COLLECT_STATS>(
                    i,
                    ray_len,
                    &scratch.t_mins,
                    &scratch.t_maxs,
                    &scratch.masks,
                    evaluator,
                    &mut scratch.events,
                    &mut scratch.csg_cache,
                    |mat_id, seg_len| {
                        if COLLECT_STATS {
                            let slot = mat_id.map_or(0, |id| id + 1);
                            segs[slot].record(seg_len);
                        }
                        if let Some(m_idx) = mat_id {
                            if track_buildup_mat {
                                blocks.push_material(m_idx as u32, seg_len);
                            }
                            if mat_gen[m_idx] != cur_gen {
                                mat_gen[m_idx] = cur_gen;
                                let base = m_idx * BATCH_SIZE;
                                mat_len[base..base + BATCH_SIZE].fill(0.0);
                                touched_mats.push(m_idx);
                            }
                            mat_len[m_idx * BATCH_SIZE + i] += seg_len;
                        }
                    },
                );

                if track_buildup_mat {
                    last_mats[i] = blocks.last_mat;
                    last_lens[i] = blocks.last_len;
                    prev_mats[i] = blocks.prev_mat;
                    prev_lens[i] = blocks.prev_len;
                    if !seen_valid {
                        first_lm = blocks.last_mat;
                        first_pm = blocks.prev_mat;
                        seen_valid = true;
                    } else if blocks.last_mat != first_lm || blocks.prev_mat != first_pm {
                        uniform_pair = false;
                    }
                }
            }
        }

        // When !COLLECT_STATS, trace_ray_fast_soa accumulated dimensionless `dt`; scale once in SIMD.
        if !COLLECT_STATS {
            let ray_len = &scratch.batch.ray_len;
            for &m_idx in &scratch.touched_mats {
                let ml: &mut [f32; BATCH_SIZE] = (&mut scratch.mat_len
                    [m_idx * BATCH_SIZE..(m_idx + 1) * BATCH_SIZE])
                    .try_into()
                    .unwrap();
                for i in (0..padded8).step_by(8) {
                    F32x8::load(&ml[i..])
                        .mul(F32x8::load(&ray_len[i..]))
                        .store(&mut ml[i..]);
                }
            }
        }

        let traced = TracedBatch {
            batch_len,
            padded8,
            all_valid,
            uniform_pair,
            seen_valid,
            first_lm,
            first_pm,
            last_mats,
            last_lens,
            prev_mats,
            prev_lens,
        };

        if !COLLECT_STATS {
            total_dose += eval_batch_fast(
                physics,
                prefactors,
                mu_data,
                no_buildup,
                &traced,
                scratch,
                &mut ot_group,
            );
        } else {
            total_dose += eval_batch_with_stats(
                physics,
                prefactors,
                mu_data,
                no_buildup,
                &traced,
                scratch,
                &mut ot_group,
                stats.as_deref_mut().unwrap(),
            );
        }
    }

    total_dose
}
