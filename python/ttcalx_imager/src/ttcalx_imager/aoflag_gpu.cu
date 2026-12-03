/* Bit-exact GPU re-implementation of AOFlagger 3.2 running the OVRO-LWA strategy
 * (LWA_opt_GH1.lua) on band-hour time x frequency images, one image per
 * cross-correlation baseline and polarization (width = n_time, height = n_chan).
 *
 * Compiled with NVRTC: --fmad=false -ftz=false -prec-div=true -prec-sqrt=true
 * --device-int128 (see aoflag_gpu.py).  The same file compiles as host C++
 * (g++ -ffp-contract=off) for the unit tests of the long-double emulation.
 *
 * Image layout: AOFlagger's Image2D (x = time, y = channel, row-major by y):
 *   pixel (y, x) of image i at  i * H * W + y * W + x.
 * Images are numbered i = 4 * b + p (b = baseline in the batch, p = XX, XY, YX, YY).
 *
 * Every function names the AOFlagger 3.2 source it reproduces.
 */
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define AOF_CUDA 1
#define DEV __device__ __forceinline__
#define DEVN __device__ __noinline__
typedef unsigned long long u64;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned __int128 u128;
#define AOF_NANF __int_as_float(0x7fc00000)
#define AOF_INFF __int_as_float(0x7f800000)
#define AOF_FINITE(v) isfinite(v)
DEV int clz64(u64 v) { return __clzll((long long)v); }
DEV u64 d2u(double d) { return (u64)__double_as_longlong(d); }
DEV float u2f(u32 v) { return __uint_as_float(v); }
#else
#include <math.h>
#include <stdint.h>
#include <string.h>
#define DEV static inline
#define DEVN static
typedef uint64_t u64;
typedef uint32_t u32;
typedef int64_t i64;
typedef unsigned __int128 u128;
#define AOF_NANF NAN
#define AOF_INFF INFINITY
#define AOF_FINITE(v) isfinite(v)
DEV int clz64(u64 v) { return __builtin_clzll(v); }
DEV u64 d2u(double d) { u64 u; memcpy(&u, &d, 8); return u; }
DEV float u2f(u32 v) { float f; memcpy(&f, &v, 4); return f; }
#endif

typedef unsigned char u8;

/* ======================================================================== */
/* x87 80-bit long double emulation (64-bit mantissa, round-to-nearest-even) */
/* Only what SampleRow::RMS / SampleRow::StdDev need: a sum of non-negative  */
/* terms, division by an integer, sqrtl and the final conversion to float.   */
/* value = m * 2^(e - 63), m normalised (bit 63 set) or m == 0 (zero).       */
/* ======================================================================== */
typedef struct { u64 m; int e; int inf; } xf;

DEV xf xf_zero(void) { xf r; r.m = 0; r.e = 0; r.inf = 0; return r; }

DEV int clz128(u128 v) {
  u64 hi = (u64)(v >> 64);
  if (hi) return clz64(hi);
  return 64 + clz64((u64)v);
}

/* d >= 0 (finite or +inf) */
DEV xf xf_from_double(double d) {
  xf r = xf_zero();
  u64 bits = d2u(d);
  int be = (int)((bits >> 52) & 0x7ff);
  u64 frac = bits & ((1ull << 52) - 1);
  if (be == 0x7ff) { r.inf = 1; return r; }
  if (be == 0) {
    if (frac == 0) return r;
    int s = clz64(frac);
    r.m = frac << s;
    r.e = -1011 - s;
    return r;
  }
  r.m = ((1ull << 52) | frac) << 11;
  r.e = be - 1023;
  return r;
}

/* round-half-even helper: m + rest/2^k with sticky below; returns rounded m (may carry) */
DEV int xf_round_up(u128 rest, u128 half, int sticky, u64 m) {
  return rest > half || (rest == half && (sticky || (m & 1)));
}

/* a + b, a, b >= 0, rounded to 64-bit mantissa (x87 fadd, extended precision) */
DEV xf xf_add(xf a, xf b) {
  if (a.inf || b.inf) { xf r = xf_zero(); r.inf = 1; return r; }
  if (a.m == 0) return b;
  if (b.m == 0) return a;
  if (a.e < b.e) { xf t = a; a = b; b = t; }
  int d = a.e - b.e;
  u128 A = (u128)a.m << 63;
  u128 B;
  int sticky = 0;
  if (d >= 127) {
    B = 0;
    sticky = 1;
  } else {
    u128 Bf = (u128)b.m << 63;
    B = Bf >> d;
    sticky = (B << d) != Bf;
  }
  u128 S = A + B;
  xf r = xf_zero();
  int e = a.e;
  u64 m;
  u128 rest, half;
  if (S >> 127) {
    e += 1;
    m = (u64)(S >> 64);
    rest = S & (((u128)1 << 64) - 1);
    half = (u128)1 << 63;
  } else {
    m = (u64)(S >> 63);
    rest = S & (((u128)1 << 63) - 1);
    half = (u128)1 << 62;
  }
  if (xf_round_up(rest, half, sticky, m)) {
    m += 1;
    if (m == 0) { m = 1ull << 63; e += 1; }
  }
  r.m = m;
  r.e = e;
  return r;
}

/* a / n (n >= 1, n < 2^32), x87 fdiv by an exact integer */
DEV xf xf_div_u(xf a, u64 n) {
  if (a.inf || a.m == 0) return a;
  u128 N = (u128)a.m << 64;
  u128 q = N / n, rem = N % n;
  int p = 127 - clz128(q);
  int sh = p - 63; /* >= 32 */
  u64 m = (u64)(q >> sh);
  u128 rest = q & (((u128)1 << sh) - 1);
  u128 half = (u128)1 << (sh - 1);
  int e = a.e + p - 127;
  if (xf_round_up(rest, half, rem != 0, m)) {
    m += 1;
    if (m == 0) { m = 1ull << 63; e += 1; }
  }
  xf r = xf_zero();
  r.m = m;
  r.e = e;
  return r;
}

DEV u64 isqrt128(u128 T) { /* floor(sqrt(T)), T in [2^126, 2^128) */
  double x = sqrt((double)(u64)(T >> 64) * 18446744073709551616.0 + (double)(u64)T);
  u128 R;
  if (x >= 18446744073709551615.0) R = ((u128)1 << 64) - 1;
  else R = (u128)(u64)x;
  if (R < ((u128)1 << 63)) R = (u128)1 << 63;
  for (int it = 0; it < 3; ++it) {
    R = (R + T / R) >> 1;
    if (R > ((u128)1 << 64) - 1) R = ((u128)1 << 64) - 1;
  }
  while (R * R > T) R -= 1;
  while (R < ((u128)1 << 64) - 1 && (R + 1) * (R + 1) <= T) R += 1;
  return (u64)R;
}

/* sqrtl */
DEV xf xf_sqrt(xf a) {
  if (a.inf || a.m == 0) return a;
  /* value = m * 2^(e-63) = T * 2^(e-63-s), T = m << s, s in {63, 64}, (e-63-s) even */
  int s = ((a.e - 63 - 63) & 1) ? 64 : 63;
  u128 T = (u128)a.m << s;
  u64 r0 = isqrt128(T);
  u128 rem = T - (u128)r0 * r0;
  int E = (a.e - 63 - s) / 2 + 63;
  u64 m = r0;
  if (rem > (u128)r0) {
    m += 1;
    if (m == 0) { m = 1ull << 63; E += 1; }
  }
  xf r = xf_zero();
  r.m = m;
  r.e = E;
  return r;
}

/* (float) of an extended value: round-to-nearest-even incl. subnormals */
DEV float xf_to_float(xf a) {
  if (a.inf) return AOF_INFF;
  if (a.m == 0) return 0.0f;
  int e = a.e;
  int sh = (e >= -126) ? 40 : (-e - 86);
  if (sh >= 65) return 0.0f;
  u64 mf, rest, half;
  if (sh == 64) { mf = 0; rest = a.m; half = 1ull << 63; }
  else { mf = a.m >> sh; rest = a.m & ((1ull << sh) - 1); half = 1ull << (sh - 1); }
  if (rest > half || (rest == half && (mf & 1))) mf += 1;
  if (e >= -126) {
    if (mf == (1ull << 24)) { mf = 1ull << 23; e += 1; }
    if (e > 127) return AOF_INFF;
    return u2f((u32)((u32)(e + 127) << 23) | (u32)(mf & 0x7fffff));
  }
  return u2f((u32)mf); /* subnormal; mf == 2^23 is the smallest normal */
}

/* ======================================================================== */
/* libstdc++ (GCC 8) std::nth_element on float[] (introselect)              */
/* ======================================================================== */
DEV void swapf(float* a, float* b) { float t = *a; *a = *b; *b = t; }

DEV void adjust_heap(float* first, long hole, long len, float value) {
  const long top = hole;
  long second = hole;
  while (second < (len - 1) / 2) {
    second = 2 * (second + 1);
    if (first[second] < first[second - 1]) second--;
    first[hole] = first[second];
    hole = second;
  }
  if ((len & 1) == 0 && second == (len - 2) / 2) {
    second = 2 * (second + 1);
    first[hole] = first[second - 1];
    hole = second - 1;
  }
  long parent = (hole - 1) / 2;
  while (hole > top && first[parent] < value) {
    first[hole] = first[parent];
    hole = parent;
    parent = (hole - 1) / 2;
  }
  first[hole] = value;
}

DEV void heap_select(float* first, float* middle, float* last) {
  long len = middle - first;
  if (len >= 2) {
    long parent = (len - 2) / 2;
    while (1) {
      float v = first[parent];
      adjust_heap(first, parent, len, v);
      if (parent == 0) break;
      parent--;
    }
  }
  for (float* i = middle; i < last; ++i)
    if (*i < *first) {
      float v = *i;
      *i = *first;
      adjust_heap(first, 0, len, v);
    }
}

DEV void move_median_to_first(float* result, float* a, float* b, float* c) {
  if (*a < *b) {
    if (*b < *c) swapf(result, b);
    else if (*a < *c) swapf(result, c);
    else swapf(result, a);
  } else if (*a < *c) swapf(result, a);
  else if (*b < *c) swapf(result, c);
  else swapf(result, b);
}

DEV float* unguarded_partition(float* first, float* last, float* pivot) {
  while (1) {
    while (*first < *pivot) ++first;
    --last;
    while (*pivot < *last) --last;
    if (!(first < last)) return first;
    swapf(first, last);
    ++first;
  }
}

DEV void insertion_sort(float* first, float* last) {
  if (first == last) return;
  for (float* i = first + 1; i != last; ++i) {
    float val = *i;
    if (val < *first) {
      for (float* p = i; p != first; --p) *p = *(p - 1);
      *first = val;
    } else {
      float* hole = i;
      float* next = i - 1;
      while (val < *next) {
        *hole = *next;
        hole = next;
        --next;
      }
      *hole = val;
    }
  }
}

DEV int lg2l(long n) { int r = 0; while (n > 1) { n >>= 1; r++; } return r; }

DEVN void nth_element(float* first, float* nth, float* last) {
  if (first == last || nth == last) return;
  int depth = 2 * lg2l(last - first);
  while (last - first > 3) {
    if (depth == 0) {
      heap_select(first, nth + 1, last);
      swapf(first, nth);
      return;
    }
    --depth;
    float* mid = first + (last - first) / 2;
    move_median_to_first(first, first + 1, mid, last - 1);
    float* cut = unguarded_partition(first + 1, last, first);
    if (cut <= nth) first = cut;
    else last = cut;
  }
  insertion_sort(first, last);
}

/* ======================================================================== */
/* SampleRow statistics                                                      */
/* ======================================================================== */
/* SampleRow::RMSWithMissings: values v (non-finite = missing):
 * long double sum += (float)(v*v); (float)sqrtl(sum / n); empty -> NaN */
#ifdef MUT_DOUBLE_STATS
#define xf double
#define xf_zero() 0.0
#define xf_add(a, b) ((a) + (b))
#define xf_from_double(d) (d)
#define xf_div_u(a, n) ((a) / (double)(n))
#define xf_sqrt(a) sqrt(a)
#define xf_to_float(a) ((float)(a))
#endif
DEV float rms_from(xf sum, long n) {
  if (n == 0) return AOF_NANF;
  return xf_to_float(xf_sqrt(xf_div_u(sum, (u64)n)));
}
DEV xf rms_add(xf sum, float v) { float p = v * v; return xf_add(sum, xf_from_double((double)p)); }

/* SampleRow::StdDevWithMissings(mean): long double += (double)(v-mean)^2;
 * (float)sqrtl(sum / n); empty -> 0/0 = NaN */
DEV xf sd_add(xf sum, float v, double mean) {
  double d = (double)v - mean;
  double t = d * d;
  return xf_add(sum, xf_from_double(t));
}
DEV float sd_from(xf sum, long n) {
  if (n == 0) return AOF_NANF;
  return xf_to_float(xf_sqrt(xf_div_u(sum, (u64)n)));
}

#ifdef AOF_CUDA
/* ======================================================================== */
/* Kernels                                                                   */
/* ======================================================================== */
#define TID ((long)blockIdx.x * blockDim.x + threadIdx.x)

/* Exact early exit for one SumThreshold line (Rayleigh, one length L): a line of len samples
 * whose |value| <= M (finite copy, non-missing samples) cannot be flagged when
 * M * (1 + delta) < threshold.  Rows: M over ALL samples, because after its initial fill
 * the horizontal scan (as AOFlagger's) can add the sample at a missing position; the stacked
 * vertical scan only sees non-missing samples.  The running float sum makes at most N = 2 len additions /
 * subtractions of window sums bounded by L M, so its error is |e| <= N u L M / (1 - N u)
 * (u = 2^-24); a window of count >= 1 values then has |sum| / count <= M + |e|, and the final
 * division / product rounds by u.  delta doubles that bound.  The horizontal test only runs
 * with count > 0; the vertical test (|sum| > threshold * count) can fire at count 0 from a drift
 * residue, so the caller also requires fewer than L flagged positions in the column. */
DEV bool line_cannot_flag(float M, int len, int L, float threshold) {
  const double u = 5.9604644775390625e-08;
  const double Nu = 2.0 * (double)len * u;
  if (Nu * (double)L >= 0.125) return false;
  const double delta = 4.0 * Nu * (double)L / (1.0 - Nu) + 8.0 * u;
  return (double)M * (1.0 + delta) < (double)threshold * (1.0 - 4.0 * u);
}


struct AofConst {
  float thr[9];   /* ThresholdConfig Rayleigh thresholds, lengths 1..256 */
  int len[9];
  float hk[17];   /* low-pass horizontal kernel (16 -> 17 taps, sigma^2 2.5) */
  float vk[27];   /* low-pass vertical kernel (26 -> 27 taps, sigma^2 5.0) */
};

/* Amplitudes (TimeFrequencyData::Make(AmplitudePart): (float)sqrtl(re*re+im*im)
 * == sqrtf) and the initial mask (OR over the 4 correlations).
 * data: complex64 as float pairs, element (t, row, f, p) at
 *   2 * (t * sT + row * sR + f * 4 + p);  flag: u8 at t * sT + row * sR + f * 4 + p.
 * One thread per (b, y, x). */
extern "C" __global__ void k_prep(const float* __restrict__ data, const u8* __restrict__ flag,
                                  const long* __restrict__ rows, long sT, long sR, int B, int H,
                                  int W, float* __restrict__ amp, u8* __restrict__ orig) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)B * P) return;
  int b = (int)(t / P);
  long q = t % P;                       /* consecutive threads: consecutive channels (coalesced) */
  int x = (int)(q / H), y = (int)(q % H);
  long pix = (long)y * W + x;
  long base = (long)x * sT + rows[b] * sR + (long)y * 4;
  const float4* d4 = (const float4*)(data + 2 * base);
  float4 a = d4[0], c = d4[1];
  float* o = amp + (long)b * 4 * P + pix;
  o[0] = sqrtf(a.x * a.x + a.y * a.y);
  o[P] = sqrtf(a.z * a.z + a.w * a.w);
  o[2 * P] = sqrtf(c.x * c.x + c.y * c.y);
  o[3 * P] = sqrtf(c.z * c.z + c.w * c.w);
  orig[(long)b * P + pix] = *(const u32*)(flag + base) != 0u;
}

/* k_prep for amplitude input (flag_hour_amp): the caller computed |V| of each correlation as
 * sqrtf(re * re + im * im) in float32 without contraction (bit-equal to k_prep's) and keeps the OR of
 * the 4 correlations' flags as one byte.  amp_in[x * sT + row * sR + y * 4 + p] (16-byte aligned
 * groups of 4), orig_in[x * sTo + row * sRo + y].  Same thread layout and outputs as k_prep. */
extern "C" __global__ void k_prep_amp(const float* __restrict__ amp_in, const u8* __restrict__ orig_in,
                                      const long* __restrict__ rows, long sT, long sR, long sTo,
                                      long sRo, int B, int H, int W, float* __restrict__ amp,
                                      u8* __restrict__ orig) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)B * P) return;
  int b = (int)(t / P);
  long q = t % P;                       /* consecutive threads: consecutive channels (coalesced) */
  int x = (int)(q / H), y = (int)(q % H);
  long pix = (long)y * W + x;
  float4 a = *(const float4*)(amp_in + (long)x * sT + rows[b] * sR + (long)y * 4);
  float* o = amp + (long)b * 4 * P + pix;
  o[0] = a.x;
  o[P] = a.y;
  o[2 * P] = a.z;
  o[3 * P] = a.w;
  orig[(long)b * P + pix] = orig_in[(long)x * sTo + rows[b] * sRo + y] != 0;
}

/* The result mask (w.out, (b, y * W + x)) OR-ed into the caller's (time, row, channel) byte mask. */
extern "C" __global__ void k_mask_out(const u8* __restrict__ out, const long* __restrict__ rows,
                                      long sTo, long sRo, int B, int H, int W,
                                      u8* __restrict__ mask) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)B * P) return;
  int b = (int)(t / P);
  long q = t % P;                       /* consecutive threads: consecutive channels */
  int x = (int)(q / H), y = (int)(q % H);
  if (out[(long)b * P + (long)y * W + x]) mask[(long)x * sTo + rows[b] * sRo + y] = 1;
}

/* ---- ThresholdConfig::ExecuteWithMissing (Rayleigh, horizontal + vertical) ---- */

/* Image2D::MakeFiniteCopy (non-finite -> 0) and clear the working mask
 * (additive == false: mask->SetAll<false>()), after the mode has been computed. */
extern "C" __global__ void k_finite(const float* __restrict__ img, float* __restrict__ fimg,
                                    long n) {
  long t = TID;
  if (t >= n) return;
  float v = img[t];
  fimg[t] = AOF_FINITE(v) ? v : 0.0f;
}

/* ThresholdTools::WinsorizedMode(image, maskA, maskB) and the threshold factor:
 * tf = mode != 0 ? sens * mode : sens.  One thread per image.
 * maskA is per image (shiftA 0) or per baseline (shiftA 2), maskB (missing) per baseline. */
extern "C" __global__ void k_wmode(const float* __restrict__ fimg, const u8* __restrict__ maskA,
                                   int shiftA, const u8* __restrict__ miss,
                                   float* __restrict__ scratch, int nimg, int H, int W,
                                   float sens, float* __restrict__ tf) {
  long i = TID;
  if (i >= nimg) return;
  long P = (long)H * W;
  const float* im = fimg + i * P;
  const u8* ma = maskA + (i >> shiftA) * P;
  const u8* mb = miss + (i >> 2) * P;
  float* data = scratch + i * P;
  long n = 0;
  for (long k = 0; k < P; ++k) {
    float v = im[k];
    if (!ma[k] && !mb[k] && AOF_FINITE(v)) data[n++] = v;
  }
  long hi = (long)floor(0.9 * (double)n);
  nth_element(data, data + hi, data + n);
  float hv = data[hi < n ? hi : 0];
  float mode = 0.0f;
#ifdef MUT_MODE_ORDER
  { long c = 0; for (long k = 0; k < P; ++k) if (!ma[k] && !mb[k] && AOF_FINITE(im[k])) data[c++] = im[k]; }
#endif
  for (long k = 0; k < n; ++k) {
    float v = data[k];
    if (v > hv) mode = mode + hv * hv;
    else mode = mode + v * v;
  }
  float m = 0.0f;
  if (n > 0) {
    double q = (double)mode / (2.0 * (double)(float)n);
    float r = sqrtf((float)q);
    m = (float)((double)r * 1.0541);
  }
  tf[i] = (m != 0.0f) ? sens * m : sens;
}

/* SumThresholdMissing::InitializeVertical: per column, the non-missing values
 * stacked from the top, zero padded; validMask cleared (vmb: see k_vsum).
 * One thread per (img, x). */
extern "C" __global__ void k_vinit(const float* __restrict__ fimg, const u8* __restrict__ miss,
                                   int nimg, int H, int W, float* __restrict__ vimg,
                                   u32* __restrict__ vmb) {
  long t = TID;
  const long NC = (long)nimg * W;
  if (t >= NC) return;
  long i = t / W;
  int x = (int)(t % W);
  long P = (long)H * W;
  const float* im = fimg + i * P;
  const u8* mi = miss + (i >> 2) * P;
  float* vi = vimg + i * P;
  for (int w = 0; w < ((H + 31) >> 5); ++w) vmb[w * NC + t] = 0;
  int pos = 0;
  for (int y = 0; y < H; ++y)
    if (!mi[(long)y * W + x]) vi[(long)(pos++) * W + x] = im[(long)y * W + x];
  for (; pos < H; ++pos) vi[(long)pos * W + x] = 0.0f;
}

/* SumThresholdMissing::Horizontal (horizontal<Image2D, Mask2D, Mask2D>), one length.
 * Works on transposed images (element (y, x) of image i at i*P + x*H + y) so that the
 * threads of a warp (consecutive rows y of one image) read consecutive bytes.
 * One thread per (img, y).  mkT: the mask before this pass (transposed copy), miT: missing
 * (per baseline).  New flags go straight into the [y][x] mask `mk` (this pass reads only mkT). */
/* Column bit words (word w of column t at w * ncol + t) of the mask transposed copy (images,
 * ncol = nimg * W) and of the missing flags (baselines, ncol = B * W). */
template <bool MISS>
DEV void hsum_row(const float* __restrict__ in, const u32* __restrict__ mkb, const u32* __restrict__ mib,
                  u8* __restrict__ sc, int H, int W, int ybit, int length, float threshold) {
#define IN(x) in[(long)(x) * H]
#define MK(x) ((mkb[(x)] >> ybit) & 1u)
#define MI(x) (MISS && ((mib[(x)] >> ybit) & 1u))
#define SC(x) sc[(x)]
  const long width = W;
  float sum = 0.0f;
  long xLeft = 0;
  while (xLeft != width && MI(xLeft)) ++xLeft;
  long xRight = xLeft;
  unsigned long countAdded = 0, countTotal = 0;
  long setEnd = 0;
  while (countTotal + 1 < (unsigned long)length && xRight != width) {
    if (!MI(xRight)) {
      if (!MK(xRight)) {
        sum += IN(xRight);
        ++countAdded;
      }
      ++countTotal;
    }
    ++xRight;
  }
#ifdef MUT_HFIX
  while (xRight != width && MI(xRight)) ++xRight;
#endif
  while (xRight != width) {
    if (!MK(xRight)) {
      sum += IN(xRight);
      ++countAdded;
    }
    if (countAdded > 0 && fabsf(sum / (float)countAdded) > threshold) {
      /* SetHorizontalValues(xLeft, y, true, xRight - xLeft + 1); both ends only move
       * right, so only the part not yet set by an earlier interval is written */
      for (long k = (xLeft > setEnd ? xLeft : setEnd); k <= xRight; ++k) SC(k) = 1;
      setEnd = xRight + 1;
    }
    if (!MK(xLeft)) {
      sum -= IN(xLeft);
      --countAdded;
    }
    do {
      ++xRight;
    } while (xRight != width && MI(xRight));
    do {
      ++xLeft;
    } while (xLeft != width && MI(xLeft));
  }
#undef IN
#undef MK
#undef SC
#undef MI
}

/* k_hsum: one thread per (img, y); the image transposed (fimgT), the mask before this pass as
 * column bits (mtb, see above), the missing flags as column bits (missb) and rowmiss (per
 * baseline row: any missing sample); new flags go straight into the [y][x] mask mko.  Rows
 * without missing samples run the same scan without the missing tests. */
extern "C" __global__ void k_hsum(const float* __restrict__ fimgT, const u32* __restrict__ mtb,
                                  const u32* __restrict__ missb, const u8* __restrict__ rowmiss,
                                  u8* __restrict__ mko, const float* __restrict__ tf, int nimg, int H,
                                  int W, int length, float thr0, const float* __restrict__ rmax) {
  long t = TID;
  if (t >= (long)nimg * H) return;
  long i = t / H;
  int y = (int)(t % H);
  long P = (long)H * W;
  float threshold = thr0 * tf[i];
#ifdef MUT_THR_ULP
  threshold = nextafterf(threshold, 0.0f);
#endif
  if ((long)length > (long)W) return;
  if (rmax && line_cannot_flag(rmax[t], W, length, threshold)) return;
  const long nci = (long)nimg * W, ncb = (long)((nimg + 3) >> 2) * W;
  const float* in = fimgT + i * P + y;
  const u32* mkb = mtb + (long)(y >> 5) * nci + i * W;
  const u32* mib = missb + (long)(y >> 5) * ncb + (i >> 2) * W;
  u8* sc = mko + i * P + (long)y * W;
  if (rowmiss[(i >> 2) * H + y]) hsum_row<true>(in, mkb, mib, sc, H, W, y & 31, length, threshold);
  else hsum_row<false>(in, mkb, mib, sc, H, W, y & 31, length, threshold);
}

/* Batched matrix transpose of n matrices [R][C] -> [C][R] (32x32 tiles), bytes / floats. */
#define TRANSPOSE_KERNEL(NAME, T)                                                         \
  extern "C" __global__ void NAME(const T* __restrict__ src, T* __restrict__ dst, int R,  \
                                  int C) {                                                \
    __shared__ T tile[32][33];                                                            \
    long m = blockIdx.z;                                                                  \
    const T* s = src + m * (long)R * C;                                                   \
    T* d = dst + m * (long)R * C;                                                         \
    int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;                                       \
    for (int k = threadIdx.y; k < 32; k += 8) {                                           \
      int r = r0 + k, c = c0 + threadIdx.x;                                               \
      if (r < R && c < C) tile[k][threadIdx.x] = s[(long)r * C + c];                      \
    }                                                                                     \
    __syncthreads();                                                                      \
    for (int k = threadIdx.y; k < 32; k += 8) {                                           \
      int c = c0 + k, r = r0 + threadIdx.x;                                               \
      if (r < R && c < C) d[(long)c * R + r] = tile[threadIdx.x][k];                      \
    }                                                                                     \
  }
TRANSPOSE_KERNEL(k_tr_u8, u8)

/* dst[r][c] |= src[c][r] for n byte matrices (src [C][R] -> dst [R][C]). */
extern "C" __global__ void k_tr_or_u8(const u8* __restrict__ src, u8* __restrict__ dst, int R,
                                      int C) {
  __shared__ u8 tile[32][33];
  long m = blockIdx.z;
  const u8* s = src + m * (long)R * C;
  u8* d = dst + m * (long)R * C;
  int r0 = blockIdx.x * 32, c0 = blockIdx.y * 32;   /* src rows are c, columns r */
  for (int k = threadIdx.y; k < 32; k += 8) {
    int c = c0 + k, r = r0 + threadIdx.x;
    if (r < R && c < C) tile[k][threadIdx.x] = s[(long)c * R + r];
  }
  __syncthreads();
  for (int k = threadIdx.y; k < 32; k += 8) {
    int r = r0 + k, c = c0 + threadIdx.x;
    if (r < R && c < C) d[(long)r * C + c] |= tile[threadIdx.x][k];
  }
}
TRANSPOSE_KERNEL(k_tr_f32, float)

/* SumThresholdMissing::VerticalStacked -> SumThreshold::VerticalAVXDumas, one length.
 * One thread per (img, x).  The stacked column's valid mask (cache.validMask, which keeps its
 * padding between lengths) is held as bits and kept in vmb between lengths; the column's mask and
 * missing flags are read as bits (mask once per length, missing from missb).  The column's final
 * mask is written to the column bit words mtb that the next horizontal pass reads, for every
 * length (also when the length exceeds H).  H <= 32 * VSUM_MAXW = 4096 (checked by the caller). */
#define VSUM_MAXW 128
extern "C" __global__ void k_vsum(const float* __restrict__ vimg, u32* __restrict__ vmb,
                                  u8* __restrict__ mask, const u32* __restrict__ missb,
                                  const float* __restrict__ tf, int nimg, int H, int W,
                                  int length, float thr0, u32* __restrict__ mtb,
                                  const float* __restrict__ cmax) {
  long t = TID;
  const long NC = (long)nimg * W;
  if (t >= NC) return;
  long i = t / W;
  int x = (int)(t % W);
  long P = (long)H * W;
  const long ncb = (long)((nimg + 3) >> 2) * W;
  const float* vi = vimg + i * P + x;
  u8* mk = mask + i * P + x;
  const int HWd = (H + 31) >> 5;
  u32 vm[VSUM_MAXW], mw[VSUM_MAXW], kw[VSUM_MAXW];
  for (int w = 0; w < HWd; ++w) {
    vm[w] = vmb[w * NC + t];
    mw[w] = missb[w * ncb + (i >> 2) * W + x];
    kw[w] = 0;
  }
#ifdef MUT_VPAD
  for (int w = 0; w < HWd; ++w) vm[w] = 0;
#endif
  for (int y = 0; y < H; ++y) kw[y >> 5] |= (u32)(mk[(long)y * W] != 0) << (y & 31);
#define VMG(r) ((vm[(r) >> 5] >> ((r) & 31)) & 1u)
#define MWB(y) ((mw[(y) >> 5] >> ((y) & 31)) & 1u)
#define KWB(y) ((kw[(y) >> 5] >> ((y) & 31)) & 1u)
  float threshold = thr0 * tf[i];
#ifdef MUT_THR_ULP
  threshold = nextafterf(threshold, 0.0f);
#endif
  int pos = 0;
  for (int y = 0; y < H; ++y)
    if (!MWB(y)) {
      u32 bit = 1u << (pos & 31);
      if (KWB(y)) vm[pos >> 5] |= bit;
      else vm[pos >> 5] &= ~bit;
      ++pos;
    }
  bool scan = length <= H;
  if (scan && cmax && line_cannot_flag(cmax[t], H, length, threshold)) {
    int nf = 0;
    for (int w = 0; w < HWd; ++w) nf += __popc(vm[w]);
    scan = nf >= length;
  }
  if (scan) {
    const int L = length;
    float sum = 0.0f;
    int count = 0, lfp = -1;
    for (int r = 0; r < L - 1; ++r) {
      int nm = !VMG(r);
      sum = sum + (float)nm * vi[(long)r * W];
      count += nm;
    }
    for (int maxRow = L - 1; maxRow < H; ++maxRow) {
      int minRow = maxRow - L + 1;
      int nm = !VMG(maxRow);
      sum = sum + (float)nm * vi[(long)maxRow * W];
      count += nm;
      if (fabsf(sum) > threshold * (float)count) lfp = maxRow;
      nm = !VMG(minRow);
      sum = sum - (float)nm * vi[(long)minRow * W];
      count -= nm;
      if (lfp > minRow - 1) vm[minRow >> 5] |= 1u << (minRow & 31);
    }
    for (int minRow = H - L + 1; minRow < H; ++minRow)
      if (lfp > minRow - 1) vm[minRow >> 5] |= 1u << (minRow & 31);
    pos = 0;
    for (int y = 0; y < H; ++y)
      if (!MWB(y)) {
        if (VMG(pos) && !KWB(y)) {
          kw[y >> 5] |= 1u << (y & 31);
          mk[(long)y * W] = 1;
        }
        ++pos;
      }
  }
#undef VMG
#undef MWB
#undef KWB
  for (int w = 0; w < HWd; ++w) {
    vmb[w * NC + t] = vm[w];
    mtb[w * NC + t] = kw[w];
  }
}

/* Per batch: missing flags as column bits (missb, word w of column b * W + x at w * B * W + ...)
 * and per row whether it has a missing sample (rowmiss).  Threads 0 .. B*W-1: columns, then rows. */
extern "C" __global__ void k_missbits(const u8* __restrict__ orig, int B, int H, int W,
                                      u32* __restrict__ missb, u8* __restrict__ rowmiss) {
  long t = TID;
  long nc = (long)B * W, nr = (long)B * H;
  if (t >= nc + nr) return;
  long P = (long)H * W;
  if (t < nc) {
    long b = t / W;
    int x = (int)(t % W);
    const u8* o = orig + b * P + x;
    for (int w = 0; w < ((H + 31) >> 5); ++w) {
      u32 v = 0;
      for (int k = 0; k < 32 && w * 32 + k < H; ++k) v |= (u32)(o[(long)(w * 32 + k) * W] != 0) << k;
      missb[w * nc + t] = v;
    }
  } else {
    t -= nc;
    long b = t / H;
    int y = (int)(t % H);
    const u8* o = orig + b * P + (long)y * W;
    u8 any = 0;
    for (int x = 0; x < W; ++x) any |= o[x];
    rowmiss[t] = any != 0;
  }
}

/* ---- threshold_timestep_rms / threshold_channel_rms ---- */

/* Per column (timestep) RMS over channels of the unmasked finite values
 * (SampleRow::MakeFromColumnWithMissings + RMSWithMissings). One thread per (img, x).
 * colmask: optional extra per-image column mask (unused: NULL). */
extern "C" __global__ void k_colrms(const float* __restrict__ img, const u8* __restrict__ mask,
                                    int nimg, int H, int W, float* __restrict__ out) {
  long t = TID;
  if (t >= (long)nimg * W) return;
  long i = t / W;
  int x = (int)(t % W);
  long P = (long)H * W;
  const float* im = img + i * P + x;
  const u8* mk = mask + i * P + x;
  xf s = xf_zero();
  long n = 0;
  for (int y = 0; y < H; ++y) {
    float v = im[(long)y * W];
    if (!mk[(long)y * W] && AOF_FINITE(v)) {
      s = rms_add(s, v);
      ++n;
    }
  }
  out[i * W + x] = rms_from(s, n);
}

/* Per row (channel) RMS over time. One thread per (img, y). */
extern "C" __global__ void k_rowrms(const float* __restrict__ img, const u8* __restrict__ mask,
                                    int nimg, int H, int W, float* __restrict__ out) {
  long t = TID;
  if (t >= (long)nimg * H) return;
  long i = t / H;
  int y = (int)(t % H);
  long P = (long)H * W;
  const float* im = img + i * P + (long)y * W;
  const u8* mk = mask + i * P + (long)y * W;
  xf s = xf_zero();
  long n = 0;
  for (int x = 0; x < W; ++x) {
    float v = im[x];
    if (!mk[x] && AOF_FINITE(v)) {
      s = rms_add(s, v);
      ++n;
    }
  }
  out[i * H + y] = rms_from(s, n);
}

/* MedianWindow<float> sorted-vector helpers */
DEV void mw_add(float* d, int* n, float v) {
  int lo = 0, hi = *n; /* upper_bound */
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (v < d[mid]) hi = mid;
    else lo = mid + 1;
  }
  for (int k = *n; k > lo; --k) d[k] = d[k - 1];
  d[lo] = v;
  ++*n;
}
DEV void mw_remove(float* d, int* n, float v) {
  int lo = 0, hi = *n;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (v < d[mid]) hi = mid;
    else lo = mid + 1;
  }
  int pos = lo - 1;
  for (int k = pos; k < *n - 1; ++k) d[k] = d[k + 1];
  --*n;
}
DEV float mw_median(const float* d, int n) {
  if (n == 0) return AOF_NANF;
  if (n % 2 == 0) {
    int m = n / 2 - 1;
    float l = d[m], r = d[m + 1];
    return (float)((double)(l + r) / 2.0);
  }
  return d[n / 2];
}

/* threshold_timestep_rms(data, threshold) on the per-column RMS values:
 * MedianWindow<num_t>::SubtractMedian(timesteps, 511), then iterative
 * |v| > stddev(0) * threshold.  One thread per image.  rms: (nimg, W) in,
 * flagcol: (nimg, W) u8 out; work: (nimg, wstride) floats, wstride >= 2 * W + 512. */
extern "C" __global__ void k_timestep(const float* __restrict__ rms, int nimg, int W,
                                      double threshold, float* __restrict__ work, long wstride,
                                      u8* __restrict__ flagcol) {
  long i = TID;
  if (i >= nimg) return;
  const float* cp = rms + i * W;
  float* val = work + i * wstride;
  float* win = val + W;
  u8* fc = flagcol + i * W;
#ifdef MUT_MEDWIN
  unsigned windowSize = 100000;
#else
  unsigned windowSize = 511;
#endif
  unsigned size = (unsigned)W;
  if (windowSize > size * 2) windowSize = size * 2;
  int wn = 0;
  unsigned rightPtr, leftPtr = 0;
  for (rightPtr = 0; rightPtr < ((windowSize - 1) / 2); ++rightPtr)
    if (AOF_FINITE(cp[rightPtr])) mw_add(win, &wn, cp[rightPtr]);
  for (unsigned k = 0; k < size; ++k) {
    if (rightPtr < size) {
      if (AOF_FINITE(cp[rightPtr])) mw_add(win, &wn, cp[rightPtr]);
      ++rightPtr;
    }
    if (rightPtr > windowSize) {
      if (AOF_FINITE(cp[leftPtr])) mw_remove(win, &wn, cp[leftPtr]);
      ++leftPtr;
    }
    val[k] = cp[k] - mw_median(win, wn);
  }
  for (int x = 0; x < W; ++x) fc[x] = 0;
  int change;
  do {
    const float median = 0.0f;
    xf s = xf_zero();
    long n = 0;
    for (int x = 0; x < W; ++x)
      if (AOF_FINITE(val[x])) {
        s = sd_add(s, val[x], 0.0);
        ++n;
      }
    float stddev = sd_from(s, n);
    change = 0;
    double lim = (double)stddev * threshold;
    for (int x = 0; x < W; ++x) {
      float v = val[x];
      if (AOF_FINITE(v) && ((double)(v - median) > lim || (double)(median - v) > lim)) {
        fc[x] = 1;
        val[x] = AOF_NANF;
        change = 1;
      }
    }
  } while (change);
}

/* threshold_channel_rms(data, threshold, thresholdLowValues=true) on the per-row RMS:
 * iterative median (SampleRow::Median via nth_element) / StdDev(median).
 * One thread per image; work: (nimg, wstride) floats, wstride >= 2 * H. */
extern "C" __global__ void k_channel(const float* __restrict__ rms, int nimg, int H,
                                     double threshold, float* __restrict__ work, long wstride,
                                     u8* __restrict__ flagrow) {
  long i = TID;
  if (i >= nimg) return;
  float* ch = work + i * wstride;
  float* sc = ch + H;
  u8* fr = flagrow + i * H;
  for (int y = 0; y < H; ++y) {
    ch[y] = rms[i * H + y];
    fr[y] = 0;
  }
  int change;
  do {
    int n = 0;
    for (int y = 0; y < H; ++y)
      if (AOF_FINITE(ch[y])) sc[n++] = ch[y];
    float median;
    if (n == 0) median = AOF_NANF;
    else if (n % 2 == 0) {
      int m = n / 2 - 1;
      nth_element(sc, sc + m, sc + n);
      float l = sc[m];
      nth_element(sc, sc + m + 1, sc + n);
      float r = sc[m + 1];
      median = (l + r) / 2.0f;
    } else {
      int m = n / 2;
      nth_element(sc, sc + m, sc + n);
      median = sc[m];
    }
    xf s = xf_zero();
    long cnt = 0;
    const double md = (double)median;
    for (int y = 0; y < H; ++y)
      if (AOF_FINITE(ch[y])) {
        s = sd_add(s, ch[y], md);
        ++cnt;
      }
    float stddev = sd_from(s, cnt);
    double eff = threshold * (double)stddev;
    change = 0;
    for (int y = 0; y < H; ++y) {
      float v = ch[y];
      if (AOF_FINITE(v) && ((double)(v - median) > eff || (double)(median - v) > eff)) {
        fr[y] = 1;
        ch[y] = AOF_NANF;
        change = 1;
      }
    }
  } while (change);
}

/* M1 = S1 | timestep flags | channel flags | original flags. One thread per (img, y, x). */
extern "C" __global__ void k_m1(const u8* __restrict__ s1, const u8* __restrict__ fcol,
                                const u8* __restrict__ frow, const u8* __restrict__ orig,
                                int nimg, int H, int W, u8* __restrict__ m1) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)nimg * P) return;
  long i = t / P;
  long pix = t % P;
  int y = (int)(pix / W), x = (int)(pix % W);
  m1[t] = (s1[t] | fcol[i * W + x] | frow[i * H + y] | orig[(i >> 2) * P + pix]) != 0;
}

/* downsample(data, 3, 1, masked=true): ThresholdTools::ShrinkHorizontally +
 * Mask2D::ShrinkHorizontallyForAveraging (vertical factor 1 is the identity),
 * then HighPassFilter::setFlaggedValuesToZeroAndMakeWeights.
 * One thread per (img, y, xs); Ws = ceil(W / 3). */
extern "C" __global__ void k_down(const float* __restrict__ amp, const u8* __restrict__ m1,
                                  int nimg, int H, int W, int Ws, float* __restrict__ val,
                                  float* __restrict__ wgt) {
  long t = TID;
  long Ps = (long)H * Ws;
  if (t >= (long)nimg * Ps) return;
  long i = t / Ps;
  long pix = t % Ps;
  int y = (int)(pix / Ws), xs = (int)(pix % Ws);
  long P = (long)H * W;
  const float* im = amp + i * P + (long)y * W;
  const u8* mk = m1 + i * P + (long)y * W;
  const int factor = 3;
  int avgSize = factor;
  if (avgSize + xs * factor > W) avgSize = W - xs * factor;
  unsigned long count = 0;
  float sum = 0.0f;
  int allm = 1;
  for (int k = 0; k < avgSize; ++k) {
    int cx = xs * factor + k;
    if (!mk[cx]) {
      sum += im[cx];
      ++count;
    }
    allm &= mk[cx] != 0;
  }
  if (count == 0) {
    sum = 0.0f;
    for (int k = 0; k < avgSize; ++k) {
      sum += im[xs * factor + k];
      ++count;
    }
  }
  float v = sum / (float)count;
  /* ShrinkVertically(1) : 0.0f + v then / 1 (identity, also for -0, NaN) */
  if (allm || !AOF_FINITE(v)) {
    val[t] = 0.0f;
    wgt[t] = 0.0f;
  } else {
    val[t] = v;
    wgt[t] = 1.0f;
  }
}

/* HighPassFilter::applyLowPass, horizontal pass (on both value and weight images).
 * temp(x,y) = 0 + sum_i image(x+i-mid, y) * k[i], i ascending, in-range terms only. */
extern "C" __global__ void k_hconv(const struct AofConst* __restrict__ C,
                                   const float* __restrict__ in, long n, int H, int Ws,
                                   float* __restrict__ out) {
  long t = TID;
  if (t >= n) return;
  int x = (int)(t % Ws);
  const float* row = in + (t - x);
  float a = 0.0f;
  for (int k = 0; k < 17; ++k) {
    int xx = x + k - 8;
    if (xx < 0 || xx >= Ws) continue;
#ifdef MUT_LP_FMA
    a = fmaf(row[xx], C->hk[k], a);
#else
    a = a + row[xx] * C->hk[k];
#endif
  }
  out[t] = a;
}

/* Vertical pass for value and weight, then elementWiseDivide (w == 0 -> 0),
 * then upsample_image(..., 3, 1) and the residual amp - lowpass, written per full pixel.
 * One thread per (img, y, x) of the full image. */
extern "C" __global__ void k_vconv_resid(const struct AofConst* __restrict__ C,
                                         const float* __restrict__ tv,
                                         const float* __restrict__ tw,
                                         const float* amp, int nimg, int H, int W,
                                         int Ws, float* res) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)nimg * P) return;
  long i = t / P;
  long pix = t % P;
  int y = (int)(pix / W), x = (int)(pix % W);
  int xs = x / 3;
  const float* cv = tv + i * (long)H * Ws + xs;
  const float* cw = tw + i * (long)H * Ws + xs;
  float a = 0.0f, w = 0.0f;
  for (int k = 0; k < 27; ++k) {
    int yy = y + k - 13;
    if (yy < 0 || yy >= H) continue;
    a = a + cv[(long)yy * Ws] * C->vk[k];
    w = w + cw[(long)yy * Ws] * C->vk[k];
  }
  float lp = (w == 0.0f) ? 0.0f : a / w;
  res[t] = amp[t] - lp;
}

/* Final pol mask = S2 | orig, then per baseline: OR over pols (input mask after
 * set_polarization_data), the |XX+YY| image of the residuals for the final
 * threshold_timestep_rms (GetSingleAbsoluteFromComplex with real = imag = residual),
 * and the non-finite residual mask (flag_nans).  One thread per (b, y, x). */
extern "C" __global__ void k_combine(const u8* __restrict__ s2, const u8* __restrict__ orig,
                                     const float* __restrict__ res, int B, int H, int W,
                                     u8* __restrict__ comb, float* __restrict__ simg,
                                     u8* __restrict__ nonfin) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)B * P) return;
  long b = t / P;
  long pix = t % P;
  u8 m = orig[t];
  u8 nf = 0;
  for (int p = 0; p < 4; ++p) {
    long k = (b * 4 + p) * P + pix;
    m |= s2[k];
    nf |= !AOF_FINITE(res[k]);
  }
  comb[t] = m != 0;
  nonfin[t] = nf;
  float s = res[(b * 4 + 0) * P + pix] + res[(b * 4 + 3) * P + pix];
  simg[t] = sqrtf(s * s + s * s);
}

/* SIROperator::operateHorizontallyMissing(mask, missing, eta, penalty) on one row
 * of length n with element stride st.  Scratch arrays interleaved over threads
 * (element k of thread t at k * ns + t) for coalesced access. */
DEV void sir_line(u8* m, const u8* miss, long n, long st, float* w, int* mn, int* mx,
                  long ns) {
  const float eta = 0.2f, penalty = 0.1f;
#ifdef MUT_SIR_PEN0
  const float penaltyValue = 0.0f;
  (void)penalty;
#else
  const float penaltyValue = (float)(((double)eta - 1.0) * (double)penalty);
#endif
  const float vflag = eta, vgood = (float)((double)eta - 1.0);
#define WW(i) w[(long)(i) * ns]
#define MN(i) mn[(long)(i) * ns]
#define MX(i) mx[(long)(i) * ns]
  WW(0) = 0.0f;
  long cur = 0;
  float wcur = 0.0f, wprev = 0.0f;
  MN(0) = 0;
  for (long i = 1; i != n + 1; ++i) {
    long k = (i - 1) * st;
    float v = miss[k] ? penaltyValue : (m[k] ? vflag : vgood);
    float wi = wprev + v;
    WW(i) = wi;
    wprev = wi;
    if (wi < wcur) { cur = i; wcur = wi; }
    MN(i) = (int)cur;
  }
  cur = n;
  wcur = wprev;
  for (long i = n - 1; i != 0; --i) {
    MX(i) = (int)cur;
    float wi = WW(i);
    if (wi > wcur) { cur = i; wcur = wi; }
  }
  MX(0) = (int)cur;
  for (long i = 0; i != n; ++i)
    if (!miss[i * st]) {
      float maxW = WW(MX(i)) - WW(MN(i));
      m[i * st] = (maxW >= 0.0f);
    }
#undef WW
#undef MN
#undef MX
}

/* scale_invariant_rank_operator_masked(input, copy, 0.2, 0.2), penalty 0.1:
 * horizontally (along time, one thread per (b, y)) ... */
extern "C" __global__ void k_sir_h(u8* __restrict__ comb, const u8* __restrict__ orig, int B,
                                   int H, int W, float* __restrict__ wbuf,
                                   int* __restrict__ ibuf, long lstride) {
  long t = TID;
  long ns = (long)B * H;
  if (t >= ns) return;
  long b = t / H;
  int y = (int)(t % H);
  long P = (long)H * W;
  sir_line(comb + b * P + (long)y * W, orig + b * P + (long)y * W, W, 1, wbuf + t,
           ibuf + t, ibuf + lstride * ns + t, ns);
}

/* ... then vertically (along frequency, one thread per (b, x)). */
extern "C" __global__ void k_sir_v(u8* __restrict__ comb, const u8* __restrict__ orig, int B,
                                   int H, int W, float* __restrict__ wbuf,
                                   int* __restrict__ ibuf, long lstride) {
  long t = TID;
  long ns = (long)B * W;
  if (t >= ns) return;
  long b = t / W;
  int x = (int)(t % W);
  long P = (long)H * W;
  sir_line(comb + b * P + x, orig + b * P + x, H, W, wbuf + t, ibuf + t,
           ibuf + lstride * ns + t, ns);
}

/* threshold_timestep_rms(input, 4) flags + flag_nans -> output flags.
 * outflag: u8 (B, H, W) final mask (OR into all correlations is done by the caller). */
extern "C" __global__ void k_final(const u8* __restrict__ comb, const u8* __restrict__ fcol,
                                   const u8* __restrict__ nonfin, int B, int H, int W,
                                   u8* __restrict__ out) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)B * P) return;
  long b = t / P;
  int x = (int)((t % P) % W);
  out[t] = (comb[t] | fcol[b * W + x] | nonfin[t]) != 0;
}

/* Write the result into per-correlation flags (t, row, f, p) = orig4 | out. */
extern "C" __global__ void k_scatter(const u8* __restrict__ out, const long* __restrict__ rows,
                                     long sT, long sR, int B, int H, int W,
                                     u8* __restrict__ flag) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)B * P) return;
  int b = (int)(t / P);
  long q = t % P;                       /* consecutive threads: consecutive channels */
  int x = (int)(q / H), y = (int)(q % H);
  if (!out[(long)b * P + (long)y * W + x]) return;
  *(u32*)(flag + (long)x * sT + rows[b] * sR + (long)y * 4) = 0x01010101u;
}
/* ======================================================================== */
/* Fused strategy kernel (k_fused).                                          */
/* Persistent thread blocks take baselines from a global counter; a block    */
/* runs the whole strategy on one baseline, with the image of the current    */
/* polarization in shared memory (row stride Wp = W | 1, conflict free) and  */
/* every mask as a row-major bit image (word y * WW + x / 32, bit x % 32).   */
/* Operations, operation order and rounding are those of the kernels above   */
/* (each step names the kernel it replaces).                                 */
/* ======================================================================== */
#define FMAXT 512
#define FMAXW (FMAXT / 32)
#define FULLM 0xffffffffu
#define FIN(v) (AOF_FINITE(v) ? (v) : 0.0f)
#ifndef NTH_SERIAL
#define NTH_SERIAL 192
#endif
#ifndef LINE_SERIAL
#define LINE_SERIAL 64
#endif

struct FCtx {
  int H, W, Wp, P, WW, HW, RB, CB, Ws, NS;
  int nt, nw, tid, lane, wid;
  float* fb;
  u32 *mask, *orig, *scr, *m1, *comb, *nonf, *vpad, *fcolw;
  float *crms, *rrms, *val, *skey;
  int *fpre, *sidx, *sh;
  u8 *fcol, *frow;
  float *ampg, *resg, *sv, *sw, *hv, *hw, *sirw, *sirm;
  int *tmpl, *tmpr;
  float *lmr, *lmc;   /* optional row / column max of |finite value| (early exits), or NULL */
};

DEV int rbit(const u32* a, int WW, int y, int x) { return (a[y * WW + (x >> 5)] >> (x & 31)) & 1u; }
DEV u32 validw(const FCtx& c, int w) {
  int nb = c.W - w * 32;
  return nb >= 32 ? FULLM : ((1u << nb) - 1u);
}

/* block exclusive scan of v over threads (all threads call) */
DEV int bscan(FCtx& c, int v, int* total) {
  int x = v;
  for (int o = 1; o < 32; o <<= 1) {
    int y = __shfl_up_sync(FULLM, x, o);
    if (c.lane >= o) x += y;
  }
  if (c.lane == 31) c.sh[c.wid] = x;
  __syncthreads();
  if (c.wid == 0) {
    int t = c.lane < c.nw ? c.sh[c.lane] : 0;
    for (int o = 1; o < 32; o <<= 1) {
      int y = __shfl_up_sync(FULLM, t, o);
      if (c.lane >= o) t += y;
    }
    if (c.lane < c.nw) c.sh[FMAXW + c.lane] = t;
  }
  __syncthreads();
  int r = (c.wid ? c.sh[FMAXW + c.wid - 1] : 0) + x - v;
  *total = c.sh[FMAXW + c.nw - 1];
  __syncthreads();
  return r;
}

DEV int bmax(FCtx& c, int v) {
  for (int o = 16; o; o >>= 1) v = max(v, __shfl_xor_sync(FULLM, v, o));
  if (c.lane == 0) c.sh[c.wid] = v;
  __syncthreads();
  int r = c.sh[0];
  for (int w = 1; w < c.nw; ++w) r = max(r, c.sh[w]);
  __syncthreads();
  return r;
}

/* fb[0..n) = FIN(fb(y, x)) of the pixels with !ex(y, x), in pixel order (as k_wmode collects
 * them).  In place: each tile is read into registers before any write, and writes stay below
 * the next tile's first read position. */
DEV int compact_inplace(FCtx& c, const u32* ex) {
  int n = 0;
  for (int base = 0; base < c.P; base += c.nt) {
    int k = base + c.tid, ok = 0;
    float v = 0.0f;
    if (k < c.P) {
      int y = k / c.W, x = k - y * c.W;
      if (!rbit(ex, c.WW, y, x)) {
        float a = c.fb[y * c.Wp + x];
        v = FIN(a);
        ok = 1;
      }
    }
    unsigned bal = __ballot_sync(FULLM, ok);
    if (c.lane == 0) c.sh[c.wid] = __popc(bal);
    __syncthreads();
    int off = n, tot = 0;
    for (int w = 0; w < c.nw; ++w) {
      int q = c.sh[w];
      if (w < c.wid) off += q;
      tot += q;
    }
    if (ok) c.fb[off + __popc(bal & ((1u << c.lane) - 1u))] = v;
    n += tot;
    __syncthreads();
  }
  return n;
}

/* nth_element() continued from a given state (serial, one thread) */
DEV void nth_serial_from(float* first, float* nth, float* last, int depth) {
  while (last - first > 3) {
    if (depth == 0) {
      heap_select(first, nth + 1, last);
      swapf(first, nth);
      return;
    }
    --depth;
    float* mid = first + (last - first) / 2;
    move_median_to_first(first, first + 1, mid, last - 1);
    float* cut = unguarded_partition(first + 1, last, first);
    if (cut <= nth) first = cut;
    else last = cut;
  }
  insertion_sort(first, last);
}

/* std::nth_element(A, A + nth, A + n) with the block: identical permutation.
 * One partition step (move_median_to_first + __unguarded_partition) in parallel:
 * left candidates L_k (ascending positions in [f+1, l) with !(a < p)) and right candidates
 * R_k (descending positions in [f, l) with !(p < a)) are those of the array before the step;
 * the serial scans swap L_k <-> R_k for k < K = max_x min(#L < x, #R >= x) and return
 * cut = min(L_K, R_{K-1}) (a missing one counts as +inf). */
DEV void nth_parallel(FCtx& c, float* A, int nth, int n) {
  if (n == 0 || nth == n) return;
  int* S = c.sh + 2 * FMAXW;
  if (c.tid == 0) {
    S[0] = 0;
    S[1] = n;
    S[2] = 2 * lg2l(n);
  }
  __syncthreads();
  for (;;) {
    int f = S[0], l = S[1], depth = S[2];
    int m = l - f;
    __syncthreads();
    if (m <= NTH_SERIAL || depth == 0) {
      if (c.tid == 0) nth_serial_from(A + f, A + nth, A + l, depth);
      __syncthreads();
      return;
    }
    if (c.tid == 0) {
      S[2] = depth - 1;
      move_median_to_first(A + f, A + f + 1, A + f + m / 2, A + l - 1);
      S[4] = 0x7fffffff;
      S[5] = 0x7fffffff;
    }
    __syncthreads();
    const float p = A[f];
    /* warp w walks the segment [s0, s1) 32 elements at a time (coalesced); ranks from ballots */
    const unsigned lt = (1u << c.lane) - 1u;
    int seg = (m + c.nw - 1) / c.nw;
    seg = (seg + 31) & ~31;
    int s0 = f + c.wid * seg;
    if (s0 > l) s0 = l;
    int s1 = min(l, s0 + seg);
    int cl = 0, cr = 0;
    for (int base = s0; base < s1; base += 32) {
      int i = base + c.lane;
      bool in = i < s1;
      float a = in ? A[i] : 0.0f;
      cl += __popc(__ballot_sync(FULLM, in && i > f && !(a < p)));
      cr += __popc(__ballot_sync(FULLM, in && !(p < a)));
    }
    if (c.lane == 0) {
      c.sh[c.wid] = cl;
      c.sh[FMAXW + c.wid] = cr;
    }
    __syncthreads();
    int L0 = 0, R0 = 0;
    for (int w = 0; w < c.nw; ++w) {
      if (w < c.wid) L0 += c.sh[w];
      if (w > c.wid) R0 += c.sh[FMAXW + w];
    }
    __syncthreads();
    int best = 0;
    {
      int accL = 0, accR = 0;
      for (int base = s0; base < s1; base += 32) {
        int i = base + c.lane;
        bool in = i < s1;
        float a = in ? A[i] : 0.0f;
        unsigned bl = __ballot_sync(FULLM, in && i > f && !(a < p));
        unsigned br = __ballot_sync(FULLM, in && !(p < a));
        if (in) {
          int nl = L0 + accL + __popc(bl & lt);
          int nr = R0 + cr - (accR + __popc(br & lt));
          best = max(best, min(nl, nr));
        }
        accL += __popc(bl);
        accR += __popc(br);
      }
      best = max(best, min(L0 + cl, R0));
    }
    int K = bmax(c, best);
    {
      int accL = 0, accR = 0;
      for (int base = s0; base < s1; base += 32) {
        int i = base + c.lane;
        bool in = i < s1;
        float a = in ? A[i] : 0.0f;
        bool isl = in && i > f && !(a < p), isr = in && !(p < a);
        unsigned bl = __ballot_sync(FULLM, isl);
        unsigned br = __ballot_sync(FULLM, isr);
        if (isl) {
          int q = L0 + accL + __popc(bl & lt);
          if (q < K) c.tmpl[q] = i;
          if (q == K) S[4] = i;
        }
        if (isr) {
          int r = R0 + cr - (accR + __popc(br & lt)) - 1;
          if (r < K) c.tmpr[r] = i;
          if (r == K - 1) S[5] = i;
        }
        accL += __popc(bl);
        accR += __popc(br);
      }
    }
    __syncthreads();
    for (int k = c.tid; k < K; k += c.nt) {
      int i = c.tmpl[k], j = c.tmpr[k];
      float a = A[i];
      A[i] = A[j];
      A[j] = a;
    }
    __syncthreads();
    if (c.tid == 0) {
      int cut = min(S[4], S[5]);
      if (cut <= nth) S[0] = cut;
      else S[1] = cut;
    }
    __syncthreads();
  }
}

/* k_wmode on the compacted values A[0..n): threshold factor (all threads get it) */
DEV void mode_nth(FCtx& c, float* A, int n) {
  long hi = (long)floor(0.9 * (double)n);
  nth_parallel(c, A, (int)hi, n);
}
DEV float mode_tf(FCtx& c, float* A, int n, float sens) {
  long hi = (long)floor(0.9 * (double)n);
  float* res = (float*)(c.sh + 2 * FMAXW + 8);
  float mode = 0.0f;
  if (c.wid == 0) {
    /* the k_wmode sum in index order: lane j loads element 32 k + j (four chunks ahead), the
     * terms reach the running sum through shuffles in order */
    float hv = n > 0 ? A[hi < n ? hi : 0] : 0.0f;
    float h2 = hv * hv;
    const int nch = (n + 31) >> 5;
#define LDT(ch) (((ch) * 32 + c.lane < n) ? A[(ch) * 32 + c.lane] : 0.0f)
    float b0 = LDT(0), b1 = LDT(1), b2 = LDT(2), b3 = LDT(3);
    for (int ch = 0; ch < nch; ++ch) {
      float v = b0;
      b0 = b1;
      b1 = b2;
      b2 = b3;
      b3 = LDT(ch + 4);
      float term = v > hv ? h2 : v * v;
      int lim = n - ch * 32;
      if (lim >= 32) {
#pragma unroll
        for (int j = 0; j < 32; ++j) mode = mode + __shfl_sync(FULLM, term, j);
      } else {
        for (int j = 0; j < 32; ++j) {
          float tj = __shfl_sync(FULLM, term, j);
          if (j < lim) mode = mode + tj;
        }
      }
    }
#undef LDT
  }
  if (c.tid == 0) {
    float m = 0.0f;
    if (n > 0) {
      double q = (double)mode / (2.0 * (double)(float)n);
      float r = sqrtf((float)q);
      m = (float)((double)r * 1.0541);
    }
    *res = (m != 0.0f) ? sens * m : sens;
  }
  __syncthreads();
  float tf = *res;
  __syncthreads();
  return tf;
}

/* k_hsum on row y (bits; fimg = FIN(fb)) */
DEV void hrow(FCtx& c, int y, int length, float threshold) {
  const float* in = c.fb + y * c.Wp;
  const u32* mk = c.mask + y * c.WW;
  const u32* mi = c.orig + y * c.WW;
  u32* sc = c.scr + y * c.WW;
#define HB(a, x) ((a[(x) >> 5] >> ((x) & 31)) & 1u)
  const int width = c.W;
  if (c.lmr && line_cannot_flag(c.lmr[y], width, length, threshold)) return;
  float sum = 0.0f;
  int xLeft = 0;
  while (xLeft != width && HB(mi, xLeft)) ++xLeft;
  int xRight = xLeft;
  unsigned countAdded = 0, countTotal = 0;
  int setEnd = 0;
  while (countTotal + 1 < (unsigned)length && xRight != width) {
    if (!HB(mi, xRight)) {
      if (!HB(mk, xRight)) {
        sum += FIN(in[xRight]);
        ++countAdded;
      }
      ++countTotal;
    }
    ++xRight;
  }
  while (xRight != width) {
    if (!HB(mk, xRight)) {
      sum += FIN(in[xRight]);
      ++countAdded;
    }
    if (countAdded > 0 && fabsf(sum / (float)countAdded) > threshold) {
      for (int k = (xLeft > setEnd ? xLeft : setEnd); k <= xRight; ++k) sc[k >> 5] |= 1u << (k & 31);
      setEnd = xRight + 1;
    }
    if (!HB(mk, xLeft)) {
      sum -= FIN(in[xLeft]);
      --countAdded;
    }
    do {
      ++xRight;
    } while (xRight != width && HB(mi, xRight));
    do {
      ++xLeft;
    } while (xLeft != width && HB(mi, xLeft));
  }
#undef HB
}

/* k_vinit + k_vsum on column x: the stacked column is walked with two pointers over the
 * non-missing rows; positions past the last one are padding (value 0, flag in vpad, kept
 * between lengths as cache.validMask).  New flags go straight into the mask (a column only
 * reads its own bits, and only at rows not yet written). */
DEV void vcol(FCtx& c, int x, int L, float threshold) {
  const int H = c.H, WW = c.WW, Wp = c.Wp;
  const u32* mi = c.orig;
  u32* mk = c.mask;
  u32* vp = c.vpad + x * c.HW;
  const float* fb = c.fb + x;
  const int xw = x >> 5;
  const u32 xb = 1u << (x & 31);
#define MIS(yy) (mi[(yy) * WW + xw] & xb)
#define MKB(yy) (mk[(yy) * WW + xw] & xb)
#define VPB(r) ((vp[(r) >> 5] >> ((r) & 31)) & 1u)
  if (c.lmc && line_cannot_flag(c.lmc[x], H, L, threshold)) {
    int nf = 0;
    for (int w = 0; w < c.HW; ++w) nf += __popc(vp[w]);
    for (int yy = 0; yy < H && nf < L; ++yy) nf += (!MIS(yy) && MKB(yy)) ? 1 : 0;
    if (nf < L) return;
  }
  int ye = 0;
  while (ye < H && MIS(ye)) ++ye;
  int yl = ye;
  float sum = 0.0f;
  int count = 0, lfp = -1;
  for (int r = 0; r < L - 1; ++r) {
    int nm;
    float v;
    if (ye < H) {
      nm = !MKB(ye);
      v = FIN(fb[ye * Wp]);
      do { ++ye; } while (ye < H && MIS(ye));
    } else {
      nm = !VPB(r);
      v = 0.0f;
    }
    sum = sum + (float)nm * v;
    count += nm;
  }
  for (int maxRow = L - 1; maxRow < H; ++maxRow) {
    int minRow = maxRow - L + 1;
    int nm;
    float v;
    if (ye < H) {
      nm = !MKB(ye);
      v = FIN(fb[ye * Wp]);
      do { ++ye; } while (ye < H && MIS(ye));
    } else {
      nm = !VPB(maxRow);
      v = 0.0f;
    }
    sum = sum + (float)nm * v;
    count += nm;
    if (fabsf(sum) > threshold * (float)count) lfp = maxRow;
    int yc = -1;
    if (yl < H) {
      yc = yl;
      nm = !MKB(yl);
      v = FIN(fb[yl * Wp]);
      do { ++yl; } while (yl < H && MIS(yl));
    } else {
      nm = !VPB(minRow);
      v = 0.0f;
    }
    sum = sum - (float)nm * v;
    count -= nm;
    if (lfp > minRow - 1 && nm) {
      if (yc >= 0) atomicOr(&mk[yc * WW + xw], xb);
      else vp[minRow >> 5] |= 1u << (minRow & 31);
    }
  }
  for (int minRow = H - L + 1; minRow < H; ++minRow) {
    int yc = -1, nm;
    if (yl < H) {
      yc = yl;
      nm = !MKB(yl);
      do { ++yl; } while (yl < H && MIS(yl));
    } else {
      nm = !VPB(minRow);
    }
    if (lfp > minRow - 1 && nm) {
      if (yc >= 0) atomicOr(&mk[yc * WW + xw], xb);
      else vp[minRow >> 5] |= 1u << (minRow & 31);
    }
  }
#undef MIS
#undef MKB
#undef VPB
}

/* _sumthreshold: ThresholdConfig::ExecuteWithMissing into c.mask (missing = c.orig) */
DEV void sumthreshold(FCtx& c, const struct AofConst* __restrict__ C, float tf) {
  for (int i = c.tid; i < c.RB; i += c.nt) {
    c.mask[i] = 0;
    c.scr[i] = 0;
  }
  for (int i = c.tid; i < c.CB; i += c.nt) c.vpad[i] = 0;
  __syncthreads();
  for (int li = 0; li < 9; ++li) {
    const int L = C->len[li];
    const float threshold = C->thr[li] * tf;
    if (L <= c.W) {
      for (int y = c.tid; y < c.H; y += c.nt) hrow(c, y, L, threshold);
      __syncthreads();
      for (int i = c.tid; i < c.RB; i += c.nt) {
        c.mask[i] |= c.scr[i];
        c.scr[i] = 0;
      }
      __syncthreads();
    }
    if (L <= c.H) {
      for (int x = c.tid; x < c.W; x += c.nt) vcol(c, x, L, threshold);
      __syncthreads();
    }
  }
}

/* ---- exact x87 sums of a line (RMSWithMissings / StdDevWithMissings) ---- */
DEV xf xf_shfl_down(xf a, int o) {
  xf b;
  b.m = __shfl_down_sync(FULLM, a.m, o);
  b.e = __shfl_down_sync(FULLM, a.e, o);
  b.inf = __shfl_down_sync(FULLM, a.inf, o);
  return b;
}

/* The serial x87 sum S80 and any other summation order S of the same n >= 1 non-negative terms
 * differ by less than (2n + 1) units of S's last place; (float)sqrtl(S80 / n) is monotone in
 * S80, so equal results at S -/+ (4n + 64) ulp are the exact result; otherwise the serial
 * sum is run.  T::term(i, &d) gives the line's i-th term (false = missing). */
template <class T>
DEV float warp_line_rms(const T& t, int len, int lane) {
  xf s = xf_zero();
  int n = 0;
  for (int i = lane; i < len; i += 32) {
    double d;
    if (t.term(i, &d)) {
      s = xf_add(s, xf_from_double(d));
      ++n;
    }
  }
  for (int o = 16; o; o >>= 1) {
    xf b = xf_shfl_down(s, o);
    int nb = __shfl_down_sync(FULLM, n, o);
    s = xf_add(s, b);
    n += nb;
  }
  float r = 0.0f;
  if (lane == 0) {
    if (n == 0) r = AOF_NANF;
    else if (s.inf || s.m == 0) r = rms_from(s, n);
    else {
      const u64 cc = 4ull * (u64)n + 64ull;
      xf lo = s, hi = s;
      lo.m = s.m - cc;
      if (!(lo.m >> 63)) {
        lo.m <<= 1;
        lo.e -= 1;
      }
      u64 hm = s.m + cc;
      if (hm < s.m) {
        hi.m = (u64)(((u128)s.m + cc + 1) >> 1);
        hi.e += 1;
      } else hi.m = hm;
      float flo = rms_from(lo, n), fhi = rms_from(hi, n);
      if (__float_as_uint(flo) == __float_as_uint(fhi)) r = flo;
      else {
        xf q = xf_zero();
        for (int i = 0; i < len; ++i) {
          double d;
          if (t.term(i, &d)) q = xf_add(q, xf_from_double(d));
        }
        r = rms_from(q, n);
      }
    }
  }
  return __shfl_sync(FULLM, r, 0);
}

template <class T>
DEV float serial_line_rms(const T& t, int len) {
  xf s = xf_zero();
  long n = 0;
  for (int i = 0; i < len; ++i) {
    double d;
    if (t.term(i, &d)) {
      s = xf_add(s, xf_from_double(d));
      ++n;
    }
  }
  return rms_from(s, n);
}

struct ColTerm {  /* column x of fb, pixels not in mk */
  const float* fb; const u32* mk; int Wp, WW, x;
  DEV bool term(int y, double* d) const {
    float v = fb[y * Wp + x];
    if (((mk[y * WW + (x >> 5)] >> (x & 31)) & 1u) || !AOF_FINITE(v)) return false;
    float p = v * v;
    *d = (double)p;
    return true;
  }
};
struct RowTerm {  /* row y of fb */
  const float* fb; const u32* mk; int Wp, WW, y;
  DEV bool term(int x, double* d) const {
    float v = fb[y * Wp + x];
    if (((mk[y * WW + (x >> 5)] >> (x & 31)) & 1u) || !AOF_FINITE(v)) return false;
    float p = v * v;
    *d = (double)p;
    return true;
  }
};
struct SdTerm {   /* StdDevWithMissings(mean) of a[0..len) */
  const float* a; double mean;
  DEV bool term(int i, double* d) const {
    float v = a[i];
    if (!AOF_FINITE(v)) return false;
    double q = (double)v - mean;
    *d = q * q;
    return true;
  }
};

/* k_colrms into c.crms (image fb, mask mk) */
DEV void colrms(FCtx& c, const u32* mk) {
  if (c.H <= LINE_SERIAL) {
    for (int x = c.tid; x < c.W; x += c.nt) {
      ColTerm t = {c.fb, mk, c.Wp, c.WW, x};
      c.crms[x] = serial_line_rms(t, c.H);
    }
  } else {
    for (int x = c.wid; x < c.W; x += c.nw) {
      ColTerm t = {c.fb, mk, c.Wp, c.WW, x};
      float r = warp_line_rms(t, c.H, c.lane);
      if (c.lane == 0) c.crms[x] = r;
    }
  }
  __syncthreads();
}

/* k_rowrms into c.rrms */
DEV void rowrms(FCtx& c, const u32* mk) {
  if (c.W <= LINE_SERIAL) {
    for (int y = c.tid; y < c.H; y += c.nt) {
      RowTerm t = {c.fb, mk, c.Wp, c.WW, y};
      c.rrms[y] = serial_line_rms(t, c.W);
    }
  } else {
    for (int y = c.wid; y < c.H; y += c.nw) {
      RowTerm t = {c.fb, mk, c.Wp, c.WW, y};
      float r = warp_line_rms(t, c.W, c.lane);
      if (c.lane == 0) c.rrms[y] = r;
    }
  }
  __syncthreads();
}

/* stddev (mean `mean`) of a[0..len): all threads get it */
DEV float block_sd(FCtx& c, const float* a, int len, double mean) {
  float* res = (float*)(c.sh + 2 * FMAXW + 9);
  SdTerm t = {a, mean};
  if (len <= LINE_SERIAL) {
    if (c.tid == 0) *res = serial_line_rms(t, len);
  } else if (c.wid == 0) {
    float r = warp_line_rms(t, len, c.lane);
    if (c.lane == 0) *res = r;
  }
  __syncthreads();
  float r = *res;
  __syncthreads();
  return r;
}

/* k_timestep on c.crms -> c.fcol (bytes) and c.fcolw (bits) */
DEV void timestep_thr(FCtx& c, double threshold) {
  const int W = c.W, NS = c.NS;
  const float* cp = c.crms;
  float* val = c.val;
  unsigned windowSize = 511;
  unsigned size = (unsigned)W;
  if (windowSize > size * 2) windowSize = size * 2;
  const unsigned r0 = (windowSize - 1) / 2;
  if (c.tid == 0) {
    int s = 0;
    c.fpre[0] = 0;
    for (int k = 0; k < W; ++k) {
      s += AOF_FINITE(cp[k]) ? 1 : 0;
      c.fpre[k + 1] = s;
    }
  }
  for (int i = c.tid; i < NS; i += c.nt) {
    bool ok = i < W && AOF_FINITE(cp[i]);
    c.skey[i] = ok ? cp[i] : AOF_INFF;
    c.sidx[i] = ok ? i : -1;
  }
  __syncthreads();
  for (int k = 2; k <= NS; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = c.tid; i < NS; i += c.nt) {
        int ixj = i ^ j;
        if (ixj > i) {
          float a = c.skey[i], b = c.skey[ixj];
          bool up = (i & k) == 0;
          if (up ? (b < a) : (a < b)) {
            c.skey[i] = b;
            c.skey[ixj] = a;
            int t = c.sidx[i];
            c.sidx[i] = c.sidx[ixj];
            c.sidx[ixj] = t;
          }
        }
      }
      __syncthreads();
    }
  for (int k = c.tid; k < W; k += c.nt) {
    unsigned rp = min(size, r0 + (unsigned)k + 1);
    unsigned lp = 0;
    if (size > windowSize && (unsigned)k + 1 > windowSize - r0) lp = (unsigned)k + 1 - (windowSize - r0);
    int nw = c.fpre[rp] - c.fpre[lp];
    float med;
    if (nw == 0) med = AOF_NANF;
    else {
      int need = (nw % 2 == 0) ? nw / 2 - 1 : nw / 2;
      int cnt = 0, i = 0;
      float l = 0.0f, r = 0.0f;
      for (; i < NS; ++i) {
        int id = c.sidx[i];
        if (id >= (int)lp && id < (int)rp) {
          if (cnt == need) {
            l = c.skey[i];
            break;
          }
          ++cnt;
        }
      }
      if (nw % 2 == 0) {
        for (++i; i < NS; ++i) {
          int id = c.sidx[i];
          if (id >= (int)lp && id < (int)rp) {
            r = c.skey[i];
            break;
          }
        }
        med = (float)((double)(l + r) / 2.0);
      } else med = l;
    }
    val[k] = cp[k] - med;
    c.fcol[k] = 0;
  }
  __syncthreads();
  for (;;) {
    const float median = 0.0f;
    float stddev = block_sd(c, val, W, 0.0);
    double lim = (double)stddev * threshold;
    int change = 0;
    for (int x = c.tid; x < W; x += c.nt) {
      float v = val[x];
      if (AOF_FINITE(v) && ((double)(v - median) > lim || (double)(median - v) > lim)) {
        c.fcol[x] = 1;
        val[x] = AOF_NANF;
        change = 1;
      }
    }
    if (!__syncthreads_or(change)) break;
  }
  for (int w = c.tid; w < c.WW; w += c.nt) {
    u32 b = 0;
    for (int k = 0; k < 32 && w * 32 + k < W; ++k) b |= (u32)(c.fcol[w * 32 + k] != 0) << k;
    c.fcolw[w] = b;
  }
  __syncthreads();
}

/* k_channel on c.rrms (modified) -> c.frow */
DEV void channel_thr(FCtx& c, double threshold) {
  const int H = c.H;
  float* ch = c.rrms;
  float* shf = (float*)(c.sh + 2 * FMAXW + 10);
  for (int y = c.tid; y < H; y += c.nt) c.frow[y] = 0;
  for (;;) {
    int nloc = 0;
    for (int y = c.tid; y < H; y += c.nt) nloc += AOF_FINITE(ch[y]) ? 1 : 0;
    int n;
    bscan(c, nloc, &n);
    int m = (n % 2 == 0) ? n / 2 - 1 : n / 2;
    for (int y = c.tid; y < H; y += c.nt) {
      float v = ch[y];
      if (!AOF_FINITE(v)) continue;
      int rank = 0;
      for (int j = 0; j < H; ++j) {
        float u = ch[j];
        if (AOF_FINITE(u) && (u < v || (u == v && j < y))) ++rank;
      }
      if (rank == m) shf[0] = v;
      if (rank == m + 1) shf[1] = v;
    }
    __syncthreads();
    float median;
    if (n == 0) median = AOF_NANF;
    else if (n % 2 == 0) median = (shf[0] + shf[1]) / 2.0f;
    else median = shf[0];
    float stddev = block_sd(c, ch, H, (double)median);
    double eff = threshold * (double)stddev;
    int change = 0;
    for (int y = c.tid; y < H; y += c.nt) {
      float v = ch[y];
      if (AOF_FINITE(v) && ((double)(v - median) > eff || (double)(median - v) > eff)) {
        c.frow[y] = 1;
        ch[y] = AOF_NANF;
        change = 1;
      }
    }
    if (!__syncthreads_or(change)) break;
  }
}

/* sir_line on one line: element i at bits (row-major) through accessors; wbuf/mbuf
 * interleaved (element i of line t at i * ns + t). */
DEV void sir_row(FCtx& c, int y, float* wb, float* mb, long ns) {
  const float eta = 0.2f, penalty = 0.1f;
  const float penaltyValue = (float)(((double)eta - 1.0) * (double)penalty);
  const float vflag = eta, vgood = (float)((double)eta - 1.0);
  const int n = c.W;
  u32* m = c.comb + y * c.WW;
  const u32* mi = c.orig + y * c.WW;
  float wcur = 0.0f, wprev = 0.0f;
  mb[0] = 0.0f;
  for (int i = 1; i != n + 1; ++i) {
    int k = i - 1;
    int ms = (mi[k >> 5] >> (k & 31)) & 1u, mm = (m[k >> 5] >> (k & 31)) & 1u;
    float v = ms ? penaltyValue : (mm ? vflag : vgood);
    float wi = wprev + v;
    wb[(long)i * ns] = wi;
    wprev = wi;
    if (wi < wcur) wcur = wi;
    if (i < n) mb[(long)i * ns] = wcur;
  }
  float mx = wprev;
  for (int i = n - 1; i >= 0; --i) {
    float mxv = mx;
    if (!((mi[i >> 5] >> (i & 31)) & 1u)) {
      float maxW = mxv - mb[(long)i * ns];
      u32 bit = 1u << (i & 31);
      if (maxW >= 0.0f) m[i >> 5] |= bit;
      else m[i >> 5] &= ~bit;
    }
    if (i >= 1) {
      float wi = wb[(long)i * ns];
      if (wi > mx) mx = wi;
    }
  }
}

DEV void sir_col(FCtx& c, int x, float* wb, float* mb, long ns) {
  const float eta = 0.2f, penalty = 0.1f;
  const float penaltyValue = (float)(((double)eta - 1.0) * (double)penalty);
  const float vflag = eta, vgood = (float)((double)eta - 1.0);
  const int n = c.H, WW = c.WW, xw = x >> 5;
  const u32 xb = 1u << (x & 31);
  u32* m = c.comb;
  const u32* mi = c.orig;
  float wcur = 0.0f, wprev = 0.0f;
  mb[0] = 0.0f;
  for (int i = 1; i != n + 1; ++i) {
    int k = i - 1;
    int ms = (mi[k * WW + xw] & xb) != 0, mm = (m[k * WW + xw] & xb) != 0;
    float v = ms ? penaltyValue : (mm ? vflag : vgood);
    float wi = wprev + v;
    wb[(long)i * ns] = wi;
    wprev = wi;
    if (wi < wcur) wcur = wi;
    if (i < n) mb[(long)i * ns] = wcur;
  }
  float mx = wprev;
  for (int i = n - 1; i >= 0; --i) {
    float mxv = mx;
    if (!(mi[i * WW + xw] & xb)) {
      float maxW = mxv - mb[(long)i * ns];
      int old = (m[i * WW + xw] & xb) != 0;
      if (maxW >= 0.0f) {
        if (!old) atomicOr(&m[i * WW + xw], xb);
      } else if (old) atomicAnd(&m[i * WW + xw], ~xb);
    }
    if (i >= 1) {
      float wi = wb[(long)i * ns];
      if (wi > mx) mx = wi;
    }
  }
}

DEV void load_cm(FCtx& c, const float* __restrict__ g) {
  for (int i = c.tid; i < c.P; i += c.nt) {
    int x = i / c.H, y = i - x * c.H;
    c.fb[y * c.Wp + x] = g[i];
  }
  __syncthreads();
}

DEV void store_cm(FCtx& c, float* __restrict__ g) {
  for (int i = c.tid; i < c.P; i += c.nt) {
    int x = i / c.H, y = i - x * c.H;
    g[i] = c.fb[y * c.Wp + x];
  }
  __syncthreads();
}

/* k_down + k_hconv + k_vconv_resid: fb (amp) -> fb (amp - low-pass), with mask c.m1 */
DEV void lowpass_resid(FCtx& c, const struct AofConst* __restrict__ C) {
  const int H = c.H, W = c.W, Ws = c.Ws, Wp = c.Wp, Ps = H * Ws;
  for (int t = c.tid; t < Ps; t += c.nt) {
    int y = t / Ws, xs = t - y * Ws;
    const float* im = c.fb + y * Wp;
    const int factor = 3;
    int avgSize = factor;
    if (avgSize + xs * factor > W) avgSize = W - xs * factor;
    unsigned long count = 0;
    float sum = 0.0f;
    int allm = 1;
    for (int k = 0; k < avgSize; ++k) {
      int cx = xs * factor + k;
      int mk = rbit(c.m1, c.WW, y, cx);
      if (!mk) {
        sum += im[cx];
        ++count;
      }
      allm &= mk != 0;
    }
    if (count == 0) {
      sum = 0.0f;
      for (int k = 0; k < avgSize; ++k) {
        sum += im[xs * factor + k];
        ++count;
      }
    }
    float v = sum / (float)count;
    if (allm || !AOF_FINITE(v)) {
      c.sv[t] = 0.0f;
      c.sw[t] = 0.0f;
    } else {
      c.sv[t] = v;
      c.sw[t] = 1.0f;
    }
  }
  __syncthreads();
  for (int t = c.tid; t < Ps; t += c.nt) {
    int x = t % Ws;
    const float* rv = c.sv + (t - x);
    const float* rw = c.sw + (t - x);
    float a = 0.0f, b = 0.0f;
    for (int k = 0; k < 17; ++k) {
      int xx = x + k - 8;
      if (xx < 0 || xx >= Ws) continue;
      a = a + rv[xx] * C->hk[k];
      b = b + rw[xx] * C->hk[k];
    }
    c.hv[t] = a;
    c.hw[t] = b;
  }
  __syncthreads();
  for (int t = c.tid; t < c.P; t += c.nt) {
    int y = t / W, x = t - y * W;
    int xs = x / 3;
    const float* cv = c.hv + xs;
    const float* cw = c.hw + xs;
    float a = 0.0f, w = 0.0f;
    for (int k = 0; k < 27; ++k) {
      int yy = y + k - 13;
      if (yy < 0 || yy >= H) continue;
      a = a + cv[yy * Ws] * C->vk[k];
      w = w + cw[yy * Ws] * C->vk[k];
    }
    float lp = (w == 0.0f) ? 0.0f : a / w;
    c.fb[y * Wp + x] = c.fb[y * Wp + x] - lp;
  }
  __syncthreads();
}

extern "C" __global__ void __launch_bounds__(FMAXT, 1)
k_fused(const float* __restrict__ data, const u8* __restrict__ flag, const long* __restrict__ rows,
        long sT, long sR, int B, int H, int W, const struct AofConst* __restrict__ C,
        float* __restrict__ gscr, long gstride, u32* __restrict__ outb, int* __restrict__ counter,
        float* __restrict__ dbg) {
  extern __shared__ __align__(16) unsigned char smem[];
  FCtx c;
  c.H = H;
  c.W = W;
  c.Wp = W | 1;
  c.P = H * W;
  c.WW = (W + 31) >> 5;
  c.HW = (H + 31) >> 5;
  c.RB = H * c.WW;
  c.CB = W * c.HW;
  c.Ws = (W + 2) / 3;
  c.NS = 1;
  while (c.NS < W) c.NS <<= 1;
  c.nt = blockDim.x;
  c.nw = blockDim.x >> 5;
  c.tid = threadIdx.x;
  c.lane = threadIdx.x & 31;
  c.wid = threadIdx.x >> 5;
  c.lmr = c.lmc = 0;
  {
    unsigned char* p = smem;
#define TAKE(ptr, T, n) { ptr = (T*)p; p += (((long)(n) * sizeof(T) + 15) / 16) * 16; }
    TAKE(c.fb, float, H * c.Wp);
    TAKE(c.mask, u32, c.RB);
    TAKE(c.orig, u32, c.RB);
    TAKE(c.scr, u32, c.RB);
    TAKE(c.m1, u32, c.RB);
    TAKE(c.comb, u32, c.RB);
    TAKE(c.nonf, u32, c.RB);
    TAKE(c.vpad, u32, c.CB);
    TAKE(c.fcolw, u32, c.WW);
    TAKE(c.crms, float, W);
    TAKE(c.val, float, W);
    TAKE(c.rrms, float, H);
    TAKE(c.skey, float, c.NS);
    TAKE(c.fpre, int, W + 1);
    TAKE(c.sidx, int, c.NS);
    TAKE(c.sh, int, 2 * FMAXW + 16);
    TAKE(c.fcol, u8, W);
    TAKE(c.frow, u8, H);
#undef TAKE
  }
  {
    const int P = c.P, Ps = H * c.Ws;
    float* g = gscr + (long)blockIdx.x * gstride;
    c.ampg = g; g += 4L * P;
    c.resg = g; g += 4L * P;
    c.sv = g; g += Ps;
    c.sw = g; g += Ps;
    c.hv = g; g += Ps;
    c.hw = g; g += Ps;
    c.tmpl = (int*)g; g += P / 2 + 1;
    c.tmpr = (int*)g; g += P / 2 + 1;
    long nsir = (long)H * (W + 1) > (long)W * (H + 1) ? (long)H * (W + 1) : (long)W * (H + 1);
    c.sirw = g; g += nsir;
    c.sirm = g;
  }
  __shared__ int sb;
#ifdef FPROF
  unsigned long long* prof = (unsigned long long*)dbg + (long)blockIdx.x * 32;
  long long t0 = clock64();
#define PH(k) { if (c.tid == 0) { long long t1 = clock64(); prof[k] += (unsigned long long)(t1 - t0); t0 = t1; } }
#else
#define PH(k)
#endif
  for (;;) {
    if (c.tid == 0) sb = atomicAdd(counter, 1);
    __syncthreads();
    const int b = sb;
    __syncthreads();
    if (b >= B) return;
    const long row = rows[b];
    /* k_prep: amplitudes (column-major, x * H + y) and the OR of the correlation flags */
    for (int i = c.tid; i < c.RB; i += c.nt) {
      c.orig[i] = 0;
      c.comb[i] = 0;
      c.nonf[i] = 0;
    }
    __syncthreads();
    const int P = c.P;
    int allf = 1;
    for (int i = c.tid; i < c.P; i += c.nt) {
      int x = i / H, y = i - x * H;
      long base = (long)x * sT + row * sR + (long)y * 4;
      const float4* d4 = (const float4*)(data + 2 * base);
      float4 a = d4[0], bq = d4[1];
      c.ampg[i] = sqrtf(a.x * a.x + a.y * a.y);
      c.ampg[(long)P + i] = sqrtf(a.z * a.z + a.w * a.w);
      c.ampg[2L * P + i] = sqrtf(bq.x * bq.x + bq.y * bq.y);
      c.ampg[3L * P + i] = sqrtf(bq.z * bq.z + bq.w * bq.w);
      u32 fl = *(const u32*)(flag + base);
      int o = fl != 0;
      allf &= o;
      if (o) atomicOr(&c.orig[y * c.WW + (x >> 5)], 1u << (x & 31));
    }
    PH(0)
    if (__syncthreads_and(allf)) {
      for (int i = c.tid; i < c.RB; i += c.nt) outb[(long)b * c.RB + i] = validw(c, i % c.WW);
      continue;
    }
    for (int p = 0; p < 4; ++p) {
      const float* amp = c.ampg + (long)p * c.P;
      /* iteration 1: sumthreshold_masked factor 16 (mode on the image without the original flags) */
      load_cm(c, amp);
      int n = compact_inplace(c, c.orig);
      PH(1)
      mode_nth(c, c.fb, n);
      PH(2)
      float tf1 = mode_tf(c, c.fb, n, 16.0f);
      PH(3)
      load_cm(c, amp);
      sumthreshold(c, C, tf1);
      PH(4)
      /* threshold_timestep_rms 3.5, threshold_channel_rms 12 */
      colrms(c, c.mask);
      PH(5)
      timestep_thr(c, 3.5);
      PH(6)
      rowrms(c, c.mask);
      PH(7)
      channel_thr(c, 12.0);
      PH(8)
      for (int i = c.tid; i < c.RB; i += c.nt) {
        int y = i / c.WW, w = i - y * c.WW;
        u32 v = c.mask[i] | c.orig[i] | c.fcolw[w];
        if (c.frow[y]) v = FULLM;
        c.m1[i] = v & validw(c, w);
      }
      __syncthreads();
      /* downsample, low-pass, upsample, residual */
      lowpass_resid(c, C);
      PH(9)
      for (int i = c.tid; i < c.RB; i += c.nt) {
        int y = i / c.WW, w = i - y * c.WW;
        u32 v = 0;
        for (int k = 0; k < 32 && w * 32 + k < W; ++k) v |= (u32)(!AOF_FINITE(c.fb[y * c.Wp + w * 32 + k])) << k;
        c.nonf[i] |= v;
      }
      float* res = c.resg + (long)p * c.P;
      store_cm(c, res);
      /* final sumthreshold_masked factor 4 on the residual (mode without M1) */
      PH(10)
      n = compact_inplace(c, c.m1);
      PH(1)
      mode_nth(c, c.fb, n);
      PH(2)
      float tf2 = mode_tf(c, c.fb, n, 4.0f);
      PH(3)
#ifndef FPROF
      if (dbg && c.tid == 0) {
        dbg[(long)b * 8 + p] = tf1;
        dbg[(long)b * 8 + 4 + p] = tf2;
      }
#endif
      load_cm(c, res);
      sumthreshold(c, C, tf2);
      PH(4)
      for (int i = c.tid; i < c.RB; i += c.nt) c.comb[i] |= c.mask[i] | c.orig[i];
      __syncthreads();
    }
    /* scale_invariant_rank_operator_masked: rows, then columns */
    PH(11)
    for (int y = c.tid; y < H; y += c.nt) sir_row(c, y, c.sirw + y, c.sirm + y, H);
    __syncthreads();
    for (int x = c.tid; x < W; x += c.nt) sir_col(c, x, c.sirw + x, c.sirm + x, W);
    __syncthreads();
    /* threshold_timestep_rms 4 on |XX + YY| of the residuals, flag_nans */
    for (int i = c.tid; i < c.P; i += c.nt) {
      int x = i / H, y = i - x * H;
      float s = c.resg[i] + c.resg[3L * c.P + i];
      c.fb[y * c.Wp + x] = sqrtf(s * s + s * s);
    }
    __syncthreads();
    PH(12)
    colrms(c, c.comb);
    PH(5)
    timestep_thr(c, 4.0);
    PH(6)
    for (int i = c.tid; i < c.RB; i += c.nt) {
      int w = i % c.WW;
      outb[(long)b * c.RB + i] = (c.comb[i] | c.fcolw[w] | c.nonf[i]) & validw(c, w);
    }
    __syncthreads();
    PH(13)
  }
}

/* flag(t, row, f, p) |= out bit (f, t) for the 4 correlations. One thread per (b, y, x). */
extern "C" __global__ void k_scatter_bits(const u32* __restrict__ outb, const long* __restrict__ rows,
                                          long sT, long sR, int B, int H, int W,
                                          u8* __restrict__ flag) {
  long t = TID;
  long P = (long)H * W;
  if (t >= (long)B * P) return;
  int b = (int)(t / P);
  long pix = t % P;
  int x = (int)(pix / H), y = (int)(pix % H);
  int WW = (W + 31) >> 5;
  if (!((outb[(long)b * H * WW + y * WW + (x >> 5)] >> (x & 31)) & 1u)) return;
  *(u32*)(flag + (long)x * sT + rows[b] * sR + (long)y * 4) = 0x01010101u;
}

/* ======================================================================== */
/* Block-parallel replacements of one-thread-per-image kernels              */
/* ======================================================================== */

/* k_wmode with a block per image (persistent blocks, images from a counter): the same values
 * in the same order, the same nth_element permutation (nth_parallel) and the same summation.
 * scratch: per block P floats + 2 * (P / 2 + 1) ints. */
extern "C" __global__ void __launch_bounds__(256)
k_wmode_blk(const float* __restrict__ fimg, const u8* __restrict__ maskA, int shiftA,
            const u8* __restrict__ miss, int nimg, int H, int W, float sens, float* __restrict__ tf,
            float* __restrict__ scratch, long sstride, int* __restrict__ counter) {
  __shared__ int sh[2 * FMAXW + 16];
  __shared__ int si;
  FCtx c;
  c.nt = blockDim.x;
  c.nw = c.nt >> 5;
  c.tid = threadIdx.x;
  c.lane = c.tid & 31;
  c.wid = c.tid >> 5;
  c.sh = sh;
  const long P = (long)H * W;
  float* A = scratch + (long)blockIdx.x * sstride;
  c.tmpl = (int*)(A + P);
  c.tmpr = c.tmpl + P / 2 + 1;
  for (;;) {
    if (c.tid == 0) si = atomicAdd(counter, 1);
    __syncthreads();
    const int i = si;
    __syncthreads();
    if (i >= nimg) return;
    const float* im = fimg + i * P;
    const u8* ma = maskA + (long)(i >> shiftA) * P;
    const u8* mb = miss + (long)(i >> 2) * P;
    int n = 0;
    for (long base = 0; base < P; base += c.nt) {
      long k = base + c.tid;
      int ok = 0;
      float v = 0.0f;
      if (k < P) {
        v = im[k];
        ok = !ma[k] && !mb[k] && AOF_FINITE(v);
      }
      unsigned bal = __ballot_sync(FULLM, ok);
      if (c.lane == 0) c.sh[c.wid] = __popc(bal);
      __syncthreads();
      int off = n, tot = 0;
      for (int w = 0; w < c.nw; ++w) {
        int q = c.sh[w];
        if (w < c.wid) off += q;
        tot += q;
      }
      if (ok) A[off + __popc(bal & ((1u << c.lane) - 1u))] = v;
      n += tot;
      __syncthreads();
    }
#ifndef AOF_WM_NONTH
    mode_nth(c, A, n);
#endif
#ifndef AOF_WM_NOSUM
    float t = mode_tf(c, A, n, sens);
#else
    float t = sens;
#endif
    if (c.tid == 0) tf[i] = t;
  }
}

struct GLineTerm {  /* RMSWithMissings terms of a line of an image in global memory */
  const float* im; const u8* mk; long st;
  DEV bool term(int k, double* d) const {
    float v = im[k * st];
    if (mk[k * st] || !AOF_FINITE(v)) return false;
    float p = v * v;
    *d = (double)p;
    return true;
  }
};

/* k_rowrms with a warp per (img, y) (exact x87 sum: warp_line_rms) */
extern "C" __global__ void k_rowrms_w(const float* __restrict__ img, const u8* __restrict__ mask,
                                      int nimg, int H, int W, float* __restrict__ out) {
  long wg = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (wg >= (long)nimg * H) return;
  long i = wg / H;
  int y = (int)(wg % H);
  long P = (long)H * W;
  GLineTerm t = {img + i * P + (long)y * W, mask + i * P + (long)y * W, 1};
  float r = warp_line_rms(t, W, lane);
  if (lane == 0) out[i * H + y] = r;
}

/* k_colrms with a warp per (img, x) */
extern "C" __global__ void k_colrms_w(const float* __restrict__ img, const u8* __restrict__ mask,
                                      int nimg, int H, int W, float* __restrict__ out) {
  long wg = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (wg >= (long)nimg * W) return;
  long i = wg / W;
  int x = (int)(wg % W);
  long P = (long)H * W;
  GLineTerm t = {img + i * P + x, mask + i * P + x, W};
  float r = warp_line_rms(t, H, lane);
  if (lane == 0) out[i * W + x] = r;
}

/* per row: 1 if every (t, f) has a flagged correlation (the baseline's initial mask is full:
 * gsi aoflag_hour and fast-calibration's aoflag_worker skip such baselines) */
extern "C" __global__ void k_allflag(const u8* __restrict__ flag, const long* __restrict__ rows, long sT,
                                     long sR, int nrows, int nt, int nf, int* __restrict__ out) {
  long wg = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (wg >= nrows) return;
  long r = rows[wg];
  int all = 1;
  for (long k = lane; k < (long)nt * nf && all; k += 32) {
    long t = k / nf, f = k % nf;
    all &= *(const u32*)(flag + t * sT + r * sR + f * 4) != 0u;
  }
  all = __all_sync(FULLM, all);
  if (lane == 0) out[wg] = all;
}

/* The whole sumthreshold (all lengths, horizontal + vertical) of one image in shared memory:
 * a block per image (grid-stride).  Same scans as k_hsum / k_vsum (hrow / vcol on bit masks).
 * img: the image (non-finite values count as 0), miss: per-baseline missing flags, out: mask. */
extern "C" __global__ void __launch_bounds__(128)
k_sumthr_smem(const float* __restrict__ img, const u8* __restrict__ miss,
              const float* __restrict__ tf, const struct AofConst* __restrict__ C, int nimg, int H,
              int W, u8* __restrict__ out, int early_exit) {
  extern __shared__ __align__(16) unsigned char smem[];
  FCtx c;
  c.H = H;
  c.W = W;
  c.Wp = W | 1;
  c.P = H * W;
  c.WW = (W + 31) >> 5;
  c.HW = (H + 31) >> 5;
  c.RB = H * c.WW;
  c.CB = W * c.HW;
  c.nt = blockDim.x;
  c.nw = c.nt >> 5;
  c.tid = threadIdx.x;
  c.lane = c.tid & 31;
  c.wid = c.tid >> 5;
  {
    unsigned char* p = smem;
#define TAKE(ptr, T, n) { ptr = (T*)p; p += (((long)(n) * sizeof(T) + 15) / 16) * 16; }
    TAKE(c.fb, float, H * c.Wp);
    TAKE(c.mask, u32, c.RB);
    TAKE(c.orig, u32, c.RB);
    TAKE(c.scr, u32, c.RB);
    TAKE(c.vpad, u32, c.CB);
    TAKE(c.lmr, float, H);
    TAKE(c.lmc, float, W);
#undef TAKE
  }
  float* const lmr = c.lmr;
  float* const lmc = c.lmc;
  if (!early_exit) c.lmr = c.lmc = 0;
  const long P = c.P;
  for (long i = blockIdx.x; i < nimg; i += gridDim.x) {
    const float* im = img + i * P;
    const u8* mi = miss + (i >> 2) * P;
    for (int k = c.tid; k < c.P; k += c.nt) {
      int y = k / W, x = k - y * W;
      c.fb[y * c.Wp + x] = im[k];
    }
    for (int q = c.tid; q < c.RB; q += c.nt) {
      int y = q / c.WW, w = q - y * c.WW;
      u32 b = 0;
      for (int k = 0; k < 32 && w * 32 + k < W; ++k) b |= (u32)(mi[(long)y * W + w * 32 + k] != 0) << k;
      c.orig[q] = b;
    }
    __syncthreads();
    for (int y = c.tid; y < H && early_exit; y += c.nt) {
      float m = 0.0f;
      for (int x = 0; x < W; ++x) m = fmaxf(m, fabsf(FIN(c.fb[y * c.Wp + x])));
      lmr[y] = m;
    }
    for (int x = c.tid; x < W && early_exit; x += c.nt) {
      float m = 0.0f;
      for (int y = 0; y < H; ++y)
        if (!rbit(c.orig, c.WW, y, x)) m = fmaxf(m, fabsf(FIN(c.fb[y * c.Wp + x])));
      lmc[x] = m;
    }
    __syncthreads();
    sumthreshold(c, C, tf[i]);
    u8* o = out + i * P;
    for (int k = c.tid; k < c.P; k += c.nt) {
      int y = k / W, x = k - y * W;
      o[k] = (u8)rbit(c.mask, c.WW, y, x);
    }
    __syncthreads();
  }
}

/* Row and column maxima of |fimg| over the non-missing pixels (early exits of k_hsum / k_vsum).
 * One thread per (img, line): rows (0 .. nimg*H - 1) from the transposed copies, then columns. */
extern "C" __global__ void k_linemax(const float* __restrict__ fimg, const u8* __restrict__ miss,
                                     const float* __restrict__ fimgT, const u8* __restrict__ missT,
                                     int nimg, int H, int W, float* __restrict__ rmax,
                                     float* __restrict__ cmax) {
  long t = TID;
  long nr = (long)nimg * H, nc = (long)nimg * W;
  if (t >= nr + nc) return;
  long P = (long)H * W;
  float m = 0.0f;
  if (t < nr) {
    long i = t / H;
    int y = (int)(t % H);
    const float* im = fimgT + i * P + y;
    const u8* mi = missT + (i >> 2) * P + y;
    (void)mi;   /* all samples: the horizontal scan can add a missing one (see k_hsum) */
    for (int x = 0; x < W; ++x) m = fmaxf(m, fabsf(im[(long)x * H]));
    rmax[t] = m;
  } else {
    t -= nr;
    long i = t / W;
    int x = (int)(t % W);
    const float* im = fimg + i * P + x;
    const u8* mi = miss + (i >> 2) * P + x;
    for (int y = 0; y < H; ++y)
      if (!mi[(long)y * W]) m = fmaxf(m, fabsf(im[(long)y * W]));
    cmax[t] = m;
  }
}

/* k_timestep with a block per image (persistent): sliding medians from one sort, the
 * iterative clipping with exact x87 standard deviations (timestep_thr). */
extern "C" __global__ void __launch_bounds__(256)
k_timestep_blk(const float* __restrict__ rms, int nimg, int W, double threshold,
               u8* __restrict__ flagcol, int* __restrict__ counter) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int si;
  FCtx c;
  c.W = W;
  c.WW = (W + 31) >> 5;
  c.NS = 1;
  while (c.NS < W) c.NS <<= 1;
  c.nt = blockDim.x;
  c.nw = c.nt >> 5;
  c.tid = threadIdx.x;
  c.lane = c.tid & 31;
  c.wid = c.tid >> 5;
  {
    unsigned char* p = smem;
#define TAKE(ptr, T, n) { ptr = (T*)p; p += (((long)(n) * sizeof(T) + 15) / 16) * 16; }
    TAKE(c.crms, float, W);
    TAKE(c.val, float, W);
    TAKE(c.skey, float, c.NS);
    TAKE(c.sidx, int, c.NS);
    TAKE(c.fpre, int, W + 1);
    TAKE(c.fcolw, u32, c.WW);
    TAKE(c.sh, int, 2 * FMAXW + 16);
    TAKE(c.fcol, u8, W);
#undef TAKE
  }
  for (;;) {
    if (c.tid == 0) si = atomicAdd(counter, 1);
    __syncthreads();
    const long i = si;
    __syncthreads();
    if (i >= nimg) return;
    for (int k = c.tid; k < W; k += c.nt) c.crms[k] = rms[i * W + k];
    __syncthreads();
    timestep_thr(c, threshold);
    for (int k = c.tid; k < W; k += c.nt) flagcol[i * W + k] = c.fcol[k];
    __syncthreads();
  }
}

/* Baselines whose initial mask is full: with full_mask "or" every correlation flag is set (the
 * strategy's output is the full mask; gsi aoflag_hour ORs it into all correlations).
 * One thread per (row, t, f). */
extern "C" __global__ void k_fillrows(u8* __restrict__ flag, const long* __restrict__ rows, long sT,
                                      long sR, int n, int nt, int nf) {
  long t = TID;
  if (t >= (long)n * nt * nf) return;
  long r = t / ((long)nt * nf);
  long q = t % ((long)nt * nf);
  long tt = q / nf, f = q % nf;
  *(u32*)(flag + tt * sT + rows[r] * sR + f * 4) = 0x01010101u;
}

#endif /* AOF_CUDA */
