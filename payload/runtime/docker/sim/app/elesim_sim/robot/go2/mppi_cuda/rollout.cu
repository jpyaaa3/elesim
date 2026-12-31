// Research scorer for the 12-stage Go2 SRBD model. Compile without implicit
// FMA. The reference uses different XLA reductions for forces, torques and
// reach. Keep these groupings when comparing results with JAX 0.4.38 on sm_86.
#ifdef __CUDACC_RTC__
#define INFINITY __int_as_float(0x7f800000)
#else
#include <cmath>
#include <cuda_runtime.h>
#endif
struct V {
  float x, y, z;
};
__device__ V add(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ V sub(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ V scale(V a, float b) { return {a.x * b, a.y * b, a.z * b}; }
__device__ V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ V load3(const float *p) { return {p[0], p[1], p[2]}; }
struct R {
  V a, b, c;
};
__device__ R matrix(const float *p) {
  return {load3(p), load3(p + 3), load3(p + 6)};
}
__device__ R rot(V a) {
  float sr, cr, sp, cp, sy, cy;
  sincosf(a.x, &sr, &cr);
  sincosf(a.y, &sp, &cp);
  sincosf(a.z, &sy, &cy);
  return {{cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
          {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
          {-sp, cp * sr, cp * cr}};
}
__device__ float inertia_dot(V a, V b) {
#ifdef ELESIM_WEIGHTED_SCORE
  // The scalar XLA rollout rounds each product before accumulation.
  return dot(a, b);
#else
  return fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x));
#endif
}
__device__ V mul(R r, V a) {
  return {inertia_dot(r.a, a), inertia_dot(r.b, a), inertia_dot(r.c, a)};
}
__device__ V trans(R r, V a) {
  return add(add(scale(r.a, a.x), scale(r.b, a.y)), scale(r.c, a.z));
}
struct X {
  V p, v, q, w;
};
__device__ X advance(X s, X d, float h) {
  return {add(s.p, scale(d.p, h)), add(s.v, scale(d.v, h)),
          add(s.q, scale(d.q, h)), add(s.w, scale(d.w, h))};
}
__device__ float divide(float a, float b) {
  float out;
  asm("div.full.f32 %0,%1,%2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
}
__device__ float root(float a) {
  float out;
  asm("sqrt.approx.f32 %0,%1;" : "=f"(out) : "f"(a));
  return out;
}
__device__ float reciprocal(float a) {
  float out;
  asm("rcp.approx.f32 %0,%1;" : "=f"(out) : "f"(a));
  return out;
}
__device__ X deriv(X s, R r, V lin, V t, R I, R inv) {
  float sr, cr, sp, cp;
  sincosf(s.q.x, &sr, &cr);
  sincosf(s.q.y, &sp, &cp);
  cp = fmaxf(cp, .05f);
  auto w = s.w;
  float v = sr * w.y + cr * w.z;
  return {s.v,
          lin,
          {w.x + divide(sp, cp) * v, cr * w.y - sr * w.z, divide(v, cp)},
          mul(inv, sub(trans(r, t), cross(w, mul(I, w))))};
}
// Match the atan2 polynomial in the XLA CUDA lowering for sin/cos inputs.
__device__ float angle(float a) {
  float y = sinf(a), x = cosf(a);
  if (!isfinite(y) || !isfinite(x) || (x == 0.f && y == 0.f))
    return atan2f(y, x);
  float ay = fabsf(y), ax = fabsf(x);
  float u = divide(fminf(ay, ax), fmaxf(ay, ax)), v = u * u;
  float num = fmaf(fmaf(v, -0.8233629465103149f, -5.674867153167725f), v,
                   -6.565555095672607f);
  float den = fmaf(fmaf(v + 11.33538818359375f, v, 28.84246826171875f), v,
                   19.696670532226562f);
  float out = fmaf(u * (v * num), reciprocal(den), u);
  if (ay > ax)
    out = 1.5707963705062866f - out;
  if (signbit(x))
    out = 3.1415927410125732f - out;
  return copysignf(out, y);
}
__device__ float sq(float a) { return a * a; }
#ifdef ELESIM_WEIGHTED_SCORE
extern "C"
#endif
__global__ void kernel(int S, int H, int flags, float dt, const float *x,
                       const float *ref, const float *feet, const float *c,
                       const float *load, const float *mass,
                       const float *inertia, const float *inv,
                       const float *hips, const float *geom,
                       const float *search, const float *maps,
                       const float *offsets, const float *limits,
                       const float *forces, float *out) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= S)
    return;
  X state = {load3(x), load3(x + 3), load3(x + 6), load3(x + 9)};
  R I = matrix(inertia), ii = matrix(inv), r = rot(state.q);
  float total = 0;
  for (int h = 0; h < H; h++) {
    V applied[4], fs[4], foot[4], moments[4], F = {}, T = {};
    float effort = 0, reach_cost[4], contacts = 0;
    bool bad = false;
    for (int i = 0; i < 4; i++) {
      int n = 4 * h + i;
      foot[i] = load3(feet + n * 3);
      if (flags & 1) {
        int k = (n * 3) * S + s;
        fs[i] = {forces[k], forces[k + S], forces[k + 2 * S]};
      } else
        fs[i] = load3(forces + ((s * H + h) * 4 + i) * 3);
      applied[i] = scale(fs[i], load[n]);
      moments[i] = cross(sub(foot[i], state.p), applied[i]);
      contacts += c[n] * load[n];
      for (int j = 0; j < 6; j++) {
        int b = n * 6 + j;
        float tau = dot(load3(maps + b * 3), applied[i]) + offsets[b];
        bad |= c[n] > 0 && fabsf(tau) > limits[b] + 1e-4f;
      }
    }
    F = add(add(add(applied[0], applied[1]), applied[2]), applied[3]);
#ifdef ELESIM_WEIGHTED_SCORE
    // Scalar and batched XLA reductions pair different legs on sm_86.
    T = add(add(moments[0], moments[2]), add(moments[1], moments[3]));
#else
    T = add(add(moments[0], moments[1]), add(moments[2], moments[3]));
#endif
    V lin = add(scale(F, reciprocal(*mass)), {0.f, 0.f, -9.81f});
    auto mid = advance(state, deriv(state, r, lin, T, I, ii), dt * .5f);
    state = advance(state,
                    deriv(mid, rot(mid.q), lin,
                          sub(T, cross(sub(mid.p, state.p), F)), I, ii),
                    dt);
    r = rot(state.q);
    V v = sub(state.v, load3(ref + 3)), a = sub(state.q, load3(ref + 6)),
      w = sub(state.w, load3(ref + 9));
    float state_cost = 2e5f * sq(state.p.z - ref[2]) + 2000 * sq(v.x) +
                       2000 * sq(v.y) + 8000 * sq(v.z) + 8000 * sq(angle(a.x)) +
                       8000 * sq(angle(a.y)) + 200 * sq(w.x) + 200 * sq(w.y) +
                       2000 * sq(w.z);
    float nominal = divide(*mass * 9.81f, fmaxf(contacts, 1));
    for (int i = 0; i < 4; i++) {
      int n = 4 * h + i;
      effort += .001f * sq(fs[i].x);
      effort += .001f * sq(fs[i].y);
      effort += .0001f * sq(fs[i].z - c[n] * nominal);
      auto d = sub(trans(r, sub(foot[i], state.p)), load3(hips + 3 * i));
      float radius = root(fmaxf(dot(d, d) - .0955f * .0955f, 1e-12f));
      // Rounded float32 value of 2*.213*cos((-.83776-.04)/2)-.02.
      float excess = fmaxf((radius - 0x1.7666fap-2f) * 50.f, 0);
      reach_cost[i] = fmaxf(c[n] * load[n], search[i]) * sq(excess);
    }
    float ext =
        (reach_cost[0] + reach_cost[2]) + (reach_cost[1] + reach_cost[3]);
    const float *st = (const float *)&state;
    for (int j = 0; j < 12; j++)
      bad |= !isfinite(st[j]);
    bad |= fabsf(state.q.x) > 1.2f || fabsf(state.q.y) > 1.2f;
    if ((flags & 4) && h == 0) {
      float *row = out + s * 64;
      for (int k = 0; k < 12; k++) {
        row[k] = st[k];
        row[12 + k] = ((float *)&mid)[k];
      }
      for (int k = 0; k < 3; k++) {
        row[24 + k] = ((float *)&F)[k];
        row[27 + k] = ((float *)&T)[k];
        row[30 + k] = ((float *)&lin)[k];
      }
      row[33] = state_cost;
      row[34] = effort;
      row[35] = *geom * 200 * ext;
      row[36] = bad;
      return;
    }
    total += dt * (bad ? INFINITY : state_cost + effort + *geom * (200 * ext));
    if (flags & 8) {
      float *row = out + (s * H + h) * 20;
      for (int k = 0; k < 12; k++)
        row[k] = st[k];
      row[12] = angle(a.x);
      row[13] = angle(a.y);
      row[14] = angle(a.z);
      row[15] = state_cost;
      row[16] = effort;
      row[17] = *geom * (200 * ext);
      row[18] = bad ? INFINITY : state_cost + effort + row[17];
      row[19] = total;
    }
    if ((flags & 2) && isinf(total))
      break;
  }
  if (!(flags & 8))
    out[s] = total;
}
#ifndef __CUDACC_RTC__
extern "C" int launch(int s, int h, int flags, float dt, void **p,
                      void *stream) {
#define A(i) ((float *)p[i])
  kernel<<<(s + 127) / 128, 128, 0, (cudaStream_t)stream>>>(
      s, h, flags, dt, A(0), A(1), A(2), A(3), A(4), A(5), A(6), A(7), A(8),
      A(9), A(11), A(12), A(13), A(14), A(15), A(16));
  return int(cudaGetLastError());
}
#endif
