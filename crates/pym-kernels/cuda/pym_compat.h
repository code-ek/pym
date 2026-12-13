// pym_compat.h - portable helpers shared by the CUDA kernels and the Mac-side C++ host tests.
// Everything marked PYM_HD compiles for the GPU (nvcc) and for the CPU (clang++/g++), so the exact same
// decode code can be unit tested on a machine without CUDA. GPU only intrinsics get a plain C++ emulation on the host.
#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(__CUDACC__) || defined(__CUDA__)
  #define PYM_HD __host__ __device__ __forceinline__
  #define PYM_D  __device__ __forceinline__
#else
  #define PYM_HD static inline
  #define PYM_D  static inline
#endif

// ---------------------------------------------------------------- half <-> float on raw bits
PYM_HD float pym_h2f(uint16_t h) {
#if defined(__CUDA_ARCH__)
  return __half2float(__ushort_as_half(h));
#else
  uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u, f;
  if (e == 0) {
    if (m == 0) f = s << 31;
    else { int sh = 0; while (!(m & 1024u)) { m <<= 1; sh++; } m &= 1023u; f = (s << 31) | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13); }
  } else if (e == 31) f = (s << 31) | 0x7f800000u | (m << 13);
  else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
  float r; memcpy(&r, &f, 4); return r;
#endif
}
PYM_HD float pym_bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16; float r;
#if defined(__CUDA_ARCH__)
  r = __uint_as_float(u);
#else
  memcpy(&r, &u, 4);
#endif
  return r;
}

// ---------------------------------------------------------------- integer SIMD intrinsics
// dp4a: sum of 4 signed int8 products plus accumulator. Hardware on sm_61+, emulated elsewhere.
PYM_HD int pym_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  return __dp4a(a, b, c);
#else
  int r = c;
  for (int i = 0; i < 4; i++) r += (int)(int8_t)((a >> (8 * i)) & 0xff) * (int)(int8_t)((b >> (8 * i)) & 0xff);
  return r;
#endif
}
// byte permute: pick 4 bytes out of the 8 bytes {y:x}, selector nibbles (only low 3 bits of each nibble are used by callers)
PYM_HD uint32_t pym_byte_perm(uint32_t x, uint32_t y, uint32_t s) {
#if defined(__CUDA_ARCH__)
  return __byte_perm(x, y, s);
#else
  uint64_t v = ((uint64_t)y << 32) | x; uint32_t r = 0;
  for (int i = 0; i < 4; i++) { uint32_t sel = (s >> (4 * i)) & 7u; r |= (uint32_t)((v >> (8 * sel)) & 0xffu) << (8 * i); }
  return r;
#endif
}
// per byte modular subtraction (no borrow between bytes)
PYM_HD uint32_t pym_vsub4(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
  return __vsub4(a, b);
#else
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) r |= (((a >> (8 * i)) - (b >> (8 * i))) & 0xffu) << (8 * i);
  return r;
#endif
}
PYM_HD int pym_popc(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __popc(x);
#else
  int c = 0; while (x) { c += x & 1u; x >>= 1; } return c;
#endif
}

// ---------------------------------------------------------------- unaligned loads (blocks are only 1 or 2 byte aligned)
PYM_HD uint32_t pym_ld16(const uint8_t* p) {          // one 16 bit load, p must be 2 byte aligned on the GPU
#if defined(__CUDA_ARCH__)
  return *(const uint16_t*)p;
#else
  uint16_t v; memcpy(&v, p, 2); return v;
#endif
}
PYM_HD uint32_t pym_ld32_2(const uint8_t* p) { return pym_ld16(p) | (pym_ld16(p + 2) << 16); }   // 2 byte aligned
PYM_HD uint32_t pym_ld32_4(const uint8_t* p) {          // one 32 bit load, p must be 4 byte aligned on the GPU
#if defined(__CUDA_ARCH__)
  return *(const uint32_t*)p;
#else
  uint32_t v; memcpy(&v, p, 4); return v;
#endif
}
PYM_HD uint64_t pym_ld64_8(const uint8_t* p) {          // one 64 bit load, p must be 8 byte aligned on the GPU
#if defined(__CUDA_ARCH__)
  return *(const uint64_t*)p;
#else
  uint64_t v; memcpy(&v, p, 8); return v;
#endif
}
PYM_HD uint32_t pym_ld32_1(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }  // any alignment
