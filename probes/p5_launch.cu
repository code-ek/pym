// p5_launch.cu - cost of launching work: kernel launch (throughput and with sync), CUDA graph replay of 80 / 320 tiny
// kernels (one decode layer stack), tiny copies, and the driver-side cross-GPU dependency (events across devices),
// which is the "no polling kernel" baseline the flags must beat.
// STATUS: NOT COMPILED OR RUN YET (no nvcc on the authoring Mac).
#include "common.cuh"

__global__ void k_nop() {}
__global__ void k_tiny(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = x[i] * 1.0001f + 1e-6f; }

static std::string one_device(int dev) {
  cudaSetDevice(dev);
  Js j; j.i64("device", dev);
  cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  float* x; cudaMalloc(&x, 5120 * 4); cudaMemset(x, 0, 5120 * 4);
  for (int i = 0; i < 200; i++) k_nop<<<1, 32, 0, s>>>(); cudaStreamSynchronize(s);
  { const int N = 20000; double t = now_s(); for (int i = 0; i < N; i++) k_nop<<<1, 32, 0, s>>>(); cudaStreamSynchronize(s);
    j.num("launch_throughput_us_per_kernel", (now_s() - t) * 1e6 / N); }
  { const int N = 2000; double t = now_s(); for (int i = 0; i < N; i++) { k_nop<<<1, 32, 0, s>>>(); cudaStreamSynchronize(s); }
    j.num("launch_plus_sync_us", (now_s() - t) * 1e6 / N); }
  { const int N = 20000; double t = now_s(); for (int i = 0; i < N; i++) k_tiny<<<5, 1024, 0, s>>>(x, 5120); cudaStreamSynchronize(s);
    j.num("tiny_5120_kernel_us_per_kernel", (now_s() - t) * 1e6 / N); }
  for (int nodes : {80, 320}) {
    cudaGraph_t g; cudaGraphExec_t ge;
    if (!OKC(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal))) continue;
    for (int i = 0; i < nodes; i++) k_tiny<<<5, 1024, 0, s>>>(x, 5120);
    if (!OKC(cudaStreamEndCapture(s, &g)) || !OKC(cudaGraphInstantiate(&ge, g, 0))) continue;
    for (int i = 0; i < 5; i++) cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
    const int N = 300; double t = now_s(); for (int i = 0; i < N; i++) { cudaGraphLaunch(ge, s); cudaStreamSynchronize(s); }
    double per = (now_s() - t) * 1e6 / N;
    t = now_s(); for (int i = 0; i < N; i++) cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
    double pipe = (now_s() - t) * 1e6 / N;
    char k1[48], k2[48], k3[48]; snprintf(k1, 48, "graph%d_launch_sync_us", nodes); snprintf(k2, 48, "graph%d_pipelined_us", nodes); snprintf(k3, 48, "graph%d_us_per_node", nodes);
    j.num(k1, per).num(k2, pipe).num(k3, pipe / nodes);
  }
  void *h, *d; cudaHostAlloc(&h, 4096, 0); cudaMalloc(&d, 4096);
  { const int N = 2000; double t = now_s(); for (int i = 0; i < N; i++) { cudaMemcpyAsync(d, h, 4096, cudaMemcpyHostToDevice, s); cudaStreamSynchronize(s); }
    j.num("h2d_4KB_us", (now_s() - t) * 1e6 / N);
    t = now_s(); for (int i = 0; i < N; i++) { cudaMemcpyAsync(h, d, 4096, cudaMemcpyDeviceToHost, s); cudaStreamSynchronize(s); }
    j.num("d2h_4KB_us", (now_s() - t) * 1e6 / N); }
  j.str("last_error", g_last_err);
  return j.end();
}

// chain of kernels alternating between two devices, ordered only by cudaStreamWaitEvent (driver-side dependency)
static std::string cross_device_events(int d0, int d1) {
  Js j;
  const int N = 1000;
  cudaStream_t s[2]; cudaEvent_t ev[2]; float* x[2];
  for (int g = 0; g < 2; g++) { cudaSetDevice(g ? d1 : d0); cudaStreamCreateWithFlags(&s[g], cudaStreamNonBlocking); cudaEventCreateWithFlags(&ev[g], cudaEventDisableTiming); cudaMalloc(&x[g], 5120 * 4); }
  auto chain = [&]() {
    for (int i = 0; i < N; i++) {
      int g = i & 1; cudaSetDevice(g ? d1 : d0);
      if (i > 0) cudaStreamWaitEvent(s[g], ev[1 - g], 0);
      k_tiny<<<5, 1024, 0, s[g]>>>(x[g], 5120);
      cudaEventRecord(ev[g], s[g]);
    }
    cudaSetDevice(d0); cudaStreamSynchronize(s[0]); cudaSetDevice(d1); cudaStreamSynchronize(s[1]);
  };
  chain();
  double t = now_s(); chain(); double per = (now_s() - t) * 1e6 / N;
  j.num("cross_device_event_handoff_us", per).str("note", "includes one tiny kernel and the host enqueue cost per handoff").str("last_error", g_last_err);
  return j.end();
}

int main(int argc, char** argv) {
  arm_watchdog(arg_d(argc, argv, "--limit-s", 90), "p5_launch");
  Js out; out.str("probe", "p5_launch");
  int n = 0; if (!OKC(cudaGetDeviceCount(&n)) || n < 1) { out.str("status", "no_gpu"); puts(out.end().c_str()); return 0; }
  Ja per; for (int d = 0; d < n && d < 2; d++) per.add(one_device(d));
  out.raw("per_device", per.end());
  out.raw("cross_device", cross_device_events(0, n > 1 ? 1 : 0)).boolean("cross_device_is_two_gpus", n > 1);
  out.str("status", "ok");
  puts(out.end().c_str());
  return 0;
}
