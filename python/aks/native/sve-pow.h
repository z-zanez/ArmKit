/* Adapted from Arm optimized-routines 20859d3fd9e797dde592c489c8ef7d383f778620.
 * Copyright (c) 2023-2026, Arm Limited.
 * SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 * ArmKit integration: ordinary positive lanes use the upstream vector core;
 * exceptional bases/exponents use the system powf. See sve-pow.LICENSE.
 */
#include <arm_sve.h>
#include <stdint.h>
#include <math.h>
#define V_POWF_LOG2_TABLE_BITS 5
#define V_POWF_EXP2_TABLE_BITS 5
#define V_POWF_LOG2_N 32
#define V_POWF_EXP2_N 32
#define WANT_SV_POWF_SIGN_BIAS 1
#define sv_f64 svdup_n_f64
struct v_powf_data { double invc[32], logc[32]; uint64_t scale[32]; };
/*
 * Coefficients for single-precision SVE pow(x) function.
 *
 * Copyright (c) 2023-2024, Arm Limited.
 * SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 */



static const struct v_powf_data __v_powf_data = {
  .invc = { 0x1.6489890582816p+0,
	    0x1.5cf19b35e3472p+0,
	    0x1.55aac0e956d65p+0,
	    0x1.4eb0022977e01p+0,
	    0x1.47fcccda1dd1fp+0,
	    0x1.418ceabab68c1p+0,
	    0x1.3b5c788f1edb3p+0,
	    0x1.3567de48e9c9ap+0,
	    0x1.2fabc80fd19bap+0,
	    0x1.2a25200ce536bp+0,
	    0x1.24d108e0152e3p+0,
	    0x1.1facd8ab2fbe1p+0,
	    0x1.1ab614a03efdfp+0,
	    0x1.15ea6d03af9ffp+0,
	    0x1.1147b994bb776p+0,
	    0x1.0ccbf650593aap+0,
	    0x1.0875408477302p+0,
	    0x1.0441d42a93328p+0,
	    0x1p+0,
	    0x1.f1d006c855e86p-1,
	    0x1.e28c3341aa301p-1,
	    0x1.d4bdf9aa64747p-1,
	    0x1.c7b45a24e5803p-1,
	    0x1.bb5f5eb2ed60ap-1,
	    0x1.afb0bff8fe6b4p-1,
	    0x1.a49badf7ab1f5p-1,
	    0x1.9a14a111fc4c9p-1,
	    0x1.901131f5b2fdcp-1,
	    0x1.8687f73f6d865p-1,
	    0x1.7d7067eb77986p-1,
	    0x1.74c2c1cf97b65p-1,
	    0x1.6c77f37cff2a1p-1
  },
  .logc = { -0x1.e960f97b22702p+3,
	    -0x1.c993406cd4db6p+3,
	    -0x1.aa711d9a7d0f3p+3,
	    -0x1.8bf37bacdce9bp+3,
	    -0x1.6e13b3519946ep+3,
	    -0x1.50cb8281e4089p+3,
	    -0x1.341504a237e2bp+3,
	    -0x1.17eaab624ffbbp+3,
	    -0x1.f88e708f8c853p+2,
	    -0x1.c24b6da113914p+2,
	    -0x1.8d02ee397cb1dp+2,
	    -0x1.58ac1223408b3p+2,
	    -0x1.253e6fd190e89p+2,
	    -0x1.e5641882c12ffp+1,
	    -0x1.81fea712926f7p+1,
	    -0x1.203e240de64a3p+1,
	    -0x1.8029b86a78281p0,
	    -0x1.85d713190fb9p-1,
	    0x0p+0,
	    0x1.4c1cc07312997p0,
	    0x1.5e1848ccec948p+1,
	    0x1.04cfcb7f1196fp+2,
	    0x1.582813d463c21p+2,
	    0x1.a936fa68760ccp+2,
	    0x1.f81bc31d6cc4ep+2,
	    0x1.2279a09fae6b1p+3,
	    0x1.47ec0b6df5526p+3,
	    0x1.6c71762280f1p+3,
	    0x1.90155070798dap+3,
	    0x1.b2e23b1d3068cp+3,
	    0x1.d4e21b0daa86ap+3,
	    0x1.f61e2a2f67f3fp+3
  },
  .scale = { 0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f,
	     0x3fef9301d0125b51, 0x3fef72b83c7d517b, 0x3fef54873168b9aa,
	     0x3fef387a6e756238, 0x3fef1e9df51fdee1, 0x3fef06fe0a31b715,
	     0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
	     0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429,
	     0x3feea47eb03a5585, 0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74,
	     0x3feea11473eb0187, 0x3feea589994cce13, 0x3feeace5422aa0db,
	     0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
	     0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c,
	     0x3fef3720dcef9069, 0x3fef5818dcfba487, 0x3fef7c97337b9b5f,
	     0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
  },
};
/*
 * Single-precision SVE pow and powr function helpers.
 *
 * Copyright (c) 2025-2026, Arm Limited.
 * SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 */




#ifndef WANT_SV_POWF_SIGN_BIAS
#  error                                                                       \
      "Cannot use sv_powf_inline.h without specifying whether you need sign_bias."
#endif

/* The following data is used in the SVE pow core computation
   and special case detection.  */
#define Tinvc __v_powf_data.invc
#define Tlogc __v_powf_data.logc
#define Texp __v_powf_data.scale
#define SignBias (1 << (V_POWF_EXP2_TABLE_BITS + 11))
static const struct aks_pow_data
{
  double log_poly[4];
  double exp_poly[3];
  float uflow_bound, oflow_bound, small_bound;
  uint32_t sign_bias, subnormal_bias, off;
} data = {
  /* rel err: 1.5 * 2^-30. Each coefficients is multiplied the value of
     V_POWF_EXP2_N.  */
  .log_poly = { -0x1.6ff5daa3b3d7cp+3, 0x1.ec81d03c01aebp+3,
		-0x1.71547bb43f101p+4, 0x1.7154764a815cbp+5 },
  /* rel err: 1.69 * 2^-34.  */
  .exp_poly = {
    0x1.c6af84b912394p-20, /* A0 / V_POWF_EXP2_N^3.  */
    0x1.ebfce50fac4f3p-13, /* A1 / V_POWF_EXP2_N^2.  */
    0x1.62e42ff0c52d6p-6,   /* A3 / V_POWF_EXP2_N.  */
  },
  .uflow_bound = -0x1.2cp+12f, /* -150.0 * V_POWF_EXP2_N.  */
  .oflow_bound = 0x1p+12f, /* 128.0 * V_POWF_EXP2_N.  */
  .small_bound = 0x1p-126f,
  .off = 0x3f35d000,
  .sign_bias = SignBias,
  .subnormal_bias = 0x0b800000, /* 23 << 23.  */
};

/* Check if x is an integer.  */
static inline svbool_t
svisint (svbool_t pg, svfloat32_t x)
{
  return svcmpeq (pg, svrintz_z (pg, x), x);
}

/* Check if x is real not integer valued.  */
static inline svbool_t
svisnotint (svbool_t pg, svfloat32_t x)
{
  return svcmpne (pg, svrintz_z (pg, x), x);
}

/* Check if x is an odd integer.  */
static inline svbool_t
svisodd (svbool_t pg, svfloat32_t x)
{
  svfloat32_t y = svmul_x (pg, x, 0.5f);
  return svisnotint (pg, y);
}

/* Check if zero, inf or nan.  */
static inline svbool_t
sv_zeroinfnan (svbool_t pg, svuint32_t i)
{
  return svcmpge (pg, svsub_x (pg, svadd_x (pg, i, i), 1),
		  2u * 0x7f800000 - 1);
}

/* Compute core for half of the lanes in double precision.  */
static inline svfloat64_t
sv_powf_core_ext (const svbool_t pg, svuint64_t i, svfloat64_t z, svint64_t k,
#if WANT_SV_POWF_SIGN_BIAS
		  svfloat64_t y, svuint64_t sign_bias, svfloat64_t *pylogx,
#else
		  svfloat64_t y, svfloat64_t *pylogx,
#endif
		  const struct aks_pow_data *d)
{
  svfloat64_t invc = svld1_gather_index (pg, Tinvc, i);
  svfloat64_t logc = svld1_gather_index (pg, Tlogc, i);

  /* log2(x) = log1p(z/c-1)/ln2 + log2(c) + k.  */
  svfloat64_t r = svmla_x (pg, sv_f64 (-1.0), z, invc);
  svfloat64_t y0 = svadd_x (pg, logc, svcvt_f64_x (pg, k));

  /* Polynomial to approximate log1p(r)/ln2.  */
  svfloat64_t logx = sv_f64 (d->log_poly[0]);
  logx = svmad_x (pg, r, logx, sv_f64 (d->log_poly[1]));
  logx = svmad_x (pg, r, logx, sv_f64 (d->log_poly[2]));
  logx = svmad_x (pg, r, logx, sv_f64 (d->log_poly[3]));
  logx = svmad_x (pg, r, logx, y0);
  *pylogx = svmul_x (pg, y, logx);

  /* z - kd is in [-1, 1] in non-nearest rounding modes.  */
  svfloat64_t kd = svrinta_x (svptrue_b64 (), *pylogx);
  svuint64_t ki = svreinterpret_u64 (svcvt_s64_x (svptrue_b64 (), kd));

  r = svsub_x (pg, *pylogx, kd);

  /* exp2(x) = 2^(k/N) * 2^r ~= s * (C0*r^3 + C1*r^2 + C2*r + 1).  */
  svuint64_t t = svld1_gather_index (
      svptrue_b64 (), Texp, svand_x (svptrue_b64 (), ki, V_POWF_EXP2_N - 1));
#if WANT_SV_POWF_SIGN_BIAS
  svuint64_t ski = svadd_x (svptrue_b64 (), ki, sign_bias);
  t = svadd_x (svptrue_b64 (), t,
	       svlsl_x (svptrue_b64 (), ski, 52 - V_POWF_EXP2_TABLE_BITS));
#else
  t = svadd_x (svptrue_b64 (), t,
	       svlsl_x (svptrue_b64 (), ki, 52 - V_POWF_EXP2_TABLE_BITS));
#endif
  svfloat64_t s = svreinterpret_f64 (t);

  svfloat64_t p = sv_f64 (d->exp_poly[0]);
  p = svmla_x (pg, sv_f64 (d->exp_poly[1]), p, r);
  p = svmla_x (pg, sv_f64 (d->exp_poly[2]), p, r);
  p = svmla_x (pg, s, p, svmul_x (svptrue_b64 (), s, r));

  return p;
}

/* Keep sparse-half register lifetimes separate from the dense dual core. */
static inline svfloat32_t
aks_powf_half_core (svbool_t pg, svuint32_t i, svuint32_t iz, svint32_t k,
                   svfloat32_t y, svuint32_t sign_bias, int upper,
                   svfloat32_t *pylogx, const struct aks_pow_data *d)
{
  const svbool_t full = svptrue_b64 ();
  svbool_t active = upper ? svunpkhi (pg) : svunpklo (pg);
  svuint64_t index = upper ? svunpkhi (i) : svunpklo (i);
  svuint64_t bits = upper ? svunpkhi (iz) : svunpklo (iz);
  svint64_t exponent = upper ? svunpkhi (k) : svunpklo (k);
  svuint32_t ybits = svreinterpret_u32 (y);
  svuint64_t yhalf = upper ? svunpkhi (ybits) : svunpklo (ybits);
  svfloat64_t z = svcvt_f64_x (full, svreinterpret_f32 (bits));
  svfloat64_t power = svcvt_f64_x (full, svreinterpret_f32 (yhalf));
  svfloat64_t log_value;
#if WANT_SV_POWF_SIGN_BIAS
  svuint64_t bias = upper ? svunpkhi (sign_bias) : svunpklo (sign_bias);
  svfloat64_t result = sv_powf_core_ext (active, index, z, exponent, power,
                                        bias, &log_value, d);
#else
  svfloat64_t result = sv_powf_core_ext (active, index, z, exponent, power,
                                        &log_value, d);
#endif
  svfloat32_t value = svcvt_f32_x (full, result);
  svfloat32_t log32 = svcvt_f32_x (full, log_value);
  svfloat32_t zero = svdup_n_f32 (0);
  *pylogx = upper ? svuzp1 (zero, log32) : svuzp1 (log32, zero);
  return upper ? svuzp1 (zero, value) : svuzp1 (value, zero);
}

/* Widen vector to double precision and compute core on both halves of the
   vector. Lower cost of promotion by considering all lanes active.  */
static inline svfloat32_t
sv_powf_core (const svbool_t pg, svuint32_t i, svuint32_t iz, svint32_t k,
	      svfloat32_t y, svuint32_t sign_bias, svfloat32_t *pylogx,
	      const struct aks_pow_data *d)
{
  const svbool_t ptrue = svptrue_b64 ();

  /* Unpack and promote input vectors (pg, y, z, i, k and sign_bias) into two
     in order to perform core computation in double precision.  */
  const svbool_t pg_lo = svunpklo (pg);
  const svbool_t pg_hi = svunpkhi (pg);
  svfloat64_t y_lo = svcvt_f64_x (
      ptrue, svreinterpret_f32 (svunpklo (svreinterpret_u32 (y))));
  svfloat64_t y_hi = svcvt_f64_x (
      ptrue, svreinterpret_f32 (svunpkhi (svreinterpret_u32 (y))));
  svfloat64_t z_lo = svcvt_f64_x (ptrue, svreinterpret_f32 (svunpklo (iz)));
  svfloat64_t z_hi = svcvt_f64_x (ptrue, svreinterpret_f32 (svunpkhi (iz)));
  svuint64_t i_lo = svunpklo (i);
  svuint64_t i_hi = svunpkhi (i);
  svint64_t k_lo = svunpklo (k);
  svint64_t k_hi = svunpkhi (k);
#if WANT_SV_POWF_SIGN_BIAS
  svuint64_t sign_bias_lo = svunpklo (sign_bias);
  svuint64_t sign_bias_hi = svunpkhi (sign_bias);
#endif

  /* Compute each part in double precision.  */
  svfloat64_t ylogx_lo, ylogx_hi;
#if WANT_SV_POWF_SIGN_BIAS
  svfloat64_t lo = sv_powf_core_ext (pg_lo, i_lo, z_lo, k_lo, y_lo,
				     sign_bias_lo, &ylogx_lo, d);
  svfloat64_t hi = sv_powf_core_ext (pg_hi, i_hi, z_hi, k_hi, y_hi,
				     sign_bias_hi, &ylogx_hi, d);
#else
  svfloat64_t lo
      = sv_powf_core_ext (pg_lo, i_lo, z_lo, k_lo, y_lo, &ylogx_lo, d);
  svfloat64_t hi
      = sv_powf_core_ext (pg_hi, i_hi, z_hi, k_hi, y_hi, &ylogx_hi, d);
#endif

  /* Convert back to single-precision and interleave.  */
  svfloat32_t ylogx_lo_32 = svcvt_f32_x (ptrue, ylogx_lo);
  svfloat32_t ylogx_hi_32 = svcvt_f32_x (ptrue, ylogx_hi);
  *pylogx = svuzp1 (ylogx_lo_32, ylogx_hi_32);
  svfloat32_t lo_32 = svcvt_f32_x (ptrue, lo);
  svfloat32_t hi_32 = svcvt_f32_x (ptrue, hi);
  return svuzp1 (lo_32, hi_32);
}

static inline float aks_powf_special(float x, float y)
{
  union { float f; uint32_t u; } xx = {x}, yy = {y};
  uint32_t ax = xx.u & 0x7fffffffu, ay = yy.u & 0x7fffffffu;
  if ((ax > 0x7f800000u && !(ax & 0x400000u)) ||
      (ay > 0x7f800000u && !(ay & 0x400000u))) return powf(x, y);
  if (ay == 0 || xx.u == 0x3f800000u) return 1;
  if (ax > 0x7f800000u || ay > 0x7f800000u) return x + y;
  if (ay == 0x7f800000u) {
    if (ax == 0x3f800000u) return 1;
    return ((ax < 0x3f800000u) == !(yy.u & 0x80000000u)) ? 0 : INFINITY;
  }
  if (ax == 0 || ax == 0x7f800000u) {
    float square = x * x;
    int e = (int)(ay >> 23) - 127;
    int odd = 0;
    if (e >= 0 && e <= 23) {
      uint32_t mantissa = (ay & 0x7fffffu) | 0x800000u;
      unsigned shift = (unsigned)(23 - e);
      odd = !(mantissa & ((1u << shift) - 1)) && ((mantissa >> shift) & 1);
    }
    if ((xx.u & 0x80000000u) && odd) square = -square;
    return y < 0 ? 1 / square : square;
  }
  return powf(x, y);
}

static __attribute__((noinline, cold)) svfloat32_t
aks_powf_repair(svfloat32_t x, svfloat32_t y, svfloat32_t result,
                svbool_t bad, svbool_t pg)
{
  float xs[svcntw()], ys[svcntw()], zs[svcntw()];
  uint32_t repair[svcntw()];
  svst1_f32(svptrue_b32(), xs, x);
  svst1_f32(svptrue_b32(), ys, y);
  svst1_f32(svptrue_b32(), zs, result);
  svst1_u32(svptrue_b32(), repair, svsel_u32(bad, svdup_n_u32(1), svdup_n_u32(0)));
  for (uint64_t lane = 0; lane < svcntw(); ++lane)
    if (repair[lane]) zs[lane] = aks_powf_special(xs[lane], ys[lane]);
  return svld1_f32(pg, zs);
}

/* Scalar form of the same extended-precision core, for one ordinary lane. */
static __attribute__((noinline)) svfloat32_t
aks_powf_singleton(svfloat32_t vx, svfloat32_t vy, svbool_t pg)
{
  float x = svlastb_f32(pg, vx), y = svlastb_f32(pg, vy);
  union { float f; uint32_t u; } ix = {x};
  if (x < 0x1p-126f) {
    ix.f = x * 0x1p23f;
    ix.u -= data.subnormal_bias;
  }
  uint32_t tmp = ix.u - data.off;
  uint32_t index = (tmp >> 18) & 31;
  uint32_t top = tmp & 0xff800000u;
  union { uint32_t u; float f; } z = {ix.u - top};
  int32_t k = (int32_t)top >> 18;
  double r = __builtin_fma((double)z.f, Tinvc[index], -1.0);
  double logx = data.log_poly[0];
  logx = __builtin_fma(r, logx, data.log_poly[1]);
  logx = __builtin_fma(r, logx, data.log_poly[2]);
  logx = __builtin_fma(r, logx, data.log_poly[3]);
  logx = __builtin_fma(r, logx, Tlogc[index] + k);
  double ylogx = y * logx;
  if ((float)ylogx <= data.uflow_bound) return svdup_n_f32(0);
  if ((float)ylogx > data.oflow_bound) return svdup_n_f32(INFINITY);
  double kd = __builtin_round(ylogx);
  uint64_t ki = (uint64_t)(int64_t)kd;
  r = ylogx - kd;
  union { uint64_t u; double f; } s = {Texp[ki & 31] + (ki << 47)};
  double p = __builtin_fma(data.exp_poly[0], r, data.exp_poly[1]);
  p = __builtin_fma(p, r, data.exp_poly[2]);
  return svdup_n_f32((float)__builtin_fma(p, s.f * r, s.f));
}

static inline __attribute__((always_inline)) svfloat32_t
aks_powf_evaluate(svfloat32_t x, svfloat32_t y, svbool_t pg, int half)
{
  const struct aks_pow_data *d = &data;
  svuint32_t ix = svreinterpret_u32(x), iy = svreinterpret_u32(y);
  svbool_t bad = svorr_b_z(pg, svcmple_n_f32(pg, x, 0),
      svcmpge_n_u32(pg, ix, 0x7f800000u));
  bad = svorr_b_z(pg, bad,
      svcmpge_n_u32(pg, svand_n_u32_x(pg, iy, 0x7fffffffu), 0x7f800000u));
  svbool_t ordinary = svbic_b_z(pg, pg, bad);
  svfloat32_t positive = svsel_f32(ordinary, x, svdup_n_f32(1));
  svfloat32_t exponent = svsel_f32(ordinary, y, svdup_n_f32(0));
  ix = svreinterpret_u32(positive);
  svbool_t subnormal = svcmplt_n_f32(pg, positive, 0x1p-126f);
  if (svptest_any(pg, subnormal)) {
    ix = svreinterpret_u32(svmul_n_f32_m(subnormal, positive, 0x1p23f));
    ix = svsub_n_u32_m(subnormal, ix, d->subnormal_bias);
  }
  svuint32_t tmp = svsub_n_u32_x(pg, ix, d->off);
  svuint32_t index = svand_n_u32_x(pg, svlsr_n_u32_x(pg, tmp, 18), 31);
  svuint32_t top = svand_n_u32_x(pg, tmp, 0xff800000u);
  svuint32_t iz = svsub_u32_x(pg, ix, top);
  svint32_t k = svasr_n_s32_x(pg, svreinterpret_s32(top), 18);
  svfloat32_t ylogx;
  svfloat32_t result = half < 0
      ? sv_powf_core(pg, index, iz, k, exponent, svdup_n_u32(0), &ylogx, d)
      : aks_powf_half_core(pg, index, iz, k, exponent, svdup_n_u32(0),
                           half, &ylogx, d);
  result = svsel_f32(svcmple_n_f32(pg, ylogx, d->uflow_bound), svdup_n_f32(0), result);
  result = svsel_f32(svcmpgt_n_f32(pg, ylogx, d->oflow_bound), svdup_n_f32(INFINITY), result);
  if (svptest_any(pg, bad)) {
    return aks_powf_repair(x, y, result, bad, pg);
  }
  return result;
}

static __attribute__((noinline)) svfloat32_t
aks_powf_half(svfloat32_t x, svfloat32_t y, svbool_t pg, int upper)
{
  return aks_powf_evaluate(x, y, pg, upper ? 1 : 0);
}

static __attribute__((noinline)) svfloat32_t
aks_powf_compact(svfloat32_t x, svfloat32_t y, svbool_t pg, uint64_t count)
{
  svbool_t all = svptrue_b32();
  svuint32_t bits = svlsl_u32_x(all, svdup_n_u32(1), svindex_u32(0, 1));
  uint32_t bitmap = svorv_u32(pg, bits);
  svuint32_t prefix = svand_n_u32_x(all, svsub_n_u32_x(all, bits, 1), bitmap);
  svuint32_t rank = svcnt_u32_x(all, prefix);
  svbool_t packed_pg = svwhilelt_b32((uint64_t)0, count);
  svfloat32_t packed = aks_powf_evaluate(svcompact_f32(pg, x),
      svcompact_f32(pg, y), packed_pg, 0);
  return svtbl_f32(packed, rank);
}

__attribute__((visibility("hidden"), always_inline))
svfloat32_t __aks_sve_powf(svfloat32_t x, svfloat32_t y, svbool_t pg)
{
  uint64_t count = svcntp_b32(svptrue_b32(), pg);
  if (count == 1) {
    float sx = svlastb_f32(pg, x), sy = svlastb_f32(pg, y);
    union { float f; uint32_t u; } ix = {sx}, iy = {sy};
    if (ix.u > 0 && ix.u < 0x7f800000u && (iy.u & 0x7fffffffu) < 0x7f800000u)
      return aks_powf_singleton(x, y, pg);
  }
  if (count <= svcntd()) {
    if (!svptest_any(svptrue_b64(), svunpkhi(pg)))
      return aks_powf_half(x, y, pg, 0);
    if (!svptest_any(svptrue_b64(), svunpklo(pg)))
      return aks_powf_half(x, y, pg, 1);
    if (svcntw() <= 32)
      return aks_powf_compact(x, y, pg, count);
  }
  return aks_powf_evaluate(x, y, pg, -1);
}
#undef sv_f64

