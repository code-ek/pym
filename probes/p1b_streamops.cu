// p1b_streamops.cu - are cuStreamWriteValue32 / cuStreamWaitValue32 usable on this (v)GPU, and what does a cross-card
// handoff cost when driven by stream memory operations (no spinning kernel)? Also: can they be captured in a CUDA graph.
// Needs the driver API: link with -lcuda (build.sh uses the stub library path).
// STATUS: NOT COMPILED OR RUN YET (no nvcc on the authoring Mac).
#include "common.cuh"
#include <cuda.h>

static std::string cu_err(CUresult r) { const char* s = nullptr; cuGetErrorString(r, &s); return s ? s : "unknown"; }

int main(int argc, char** argv) {
  arm_watchdog(arg_d(argc, argv, "--limit-s", 60), "p1b_streamops");
  const int rounds = arg_i(argc, argv, "--rounds", 2000);
  Js out; out.str("probe", "p1b_streamops");
  int ndev = 0;
  if (!OKC(cudaGetDeviceCount(&ndev)) || ndev < 1) { out.str("status", "no_gpu"); puts(out.end().c_str()); return 0; }
  cuInit(0);
  const int d0 = 0, d1 = ndev > 1 ? 1 : 0;
  out.str("mode", ndev > 1 ? "two_gpus" : "same_gpu_two_streams_PROXY_ONLY");
  for (int d = 0; d < ndev && d < 2; d++) {
    int a92 = -1, a93 = -1; CUdevice cd; cuDeviceGet(&cd, d);
    cuDeviceGetAttribute(&a92, (CUdevice_attribute)92, cd);   // CAN_USE_STREAM_MEM_OPS
    cuDeviceGetAttribute(&a93, (CUdevice_attribute)93, cd);   // CAN_USE_64_BIT_STREAM_MEM_OPS
    char k1[32], k2[32]; snprintf(k1, 32, "dev%d_attr_streammemops", d); snprintf(k2, 32, "dev%d_attr_streammemops64", d);
    out.i64(k1, a92).i64(k2, a93);
  }
  HostBuf H; if (!host_alloc(H, 4096, -1, true, 0)) { out.str("status", "host_alloc_failed"); puts(out.end().c_str()); return 0; }
  volatile uint32_t* hf = (volatile uint32_t*)H.p;      // flagA at word 0, flagB at word 32
  CUdeviceptr fa[2], fb[2];
  for (int g = 0; g < 2; g++) { int d = g ? d1 : d0; char* dp = (char*)host_devptr(H.p, d); fa[g] = (CUdeviceptr)dp; fb[g] = (CUdeviceptr)(dp + 128); }
  cudaStream_t s0, s1;
  cudaSetDevice(d0); cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking);
  cudaSetDevice(d1); cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);

  // 1. basic write
  cudaSetDevice(d0);
  CUresult r = cuStreamWriteValue32((CUstream)s0, fa[0], 7, 0);
  cudaError_t sy = cudaStreamSynchronize(s0);
  bool write_ok = r == CUDA_SUCCESS && sy == cudaSuccess && hf[0] == 7;
  out.boolean("write_value32_works", write_ok).str("write_value32_result", cu_err(r) + "/" + cudaGetErrorString(sy));
  cudaGetLastError();
  // 2. wait: enqueue a wait, release it from the CPU
  bool wait_ok = false; double wake_us = -1;
  if (write_ok) {
    hf[0] = 0; hf[32] = 0;
    cudaSetDevice(d0);
    CUresult rw = cuStreamWaitValue32((CUstream)s0, fa[0], 1, CU_STREAM_WAIT_VALUE_GEQ);
    cudaEvent_t e; cudaEventCreate(&e); cudaEventRecord(e, s0);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    bool early = cudaEventQuery(e) == cudaSuccess;
    double t0 = now_s(); hf[0] = 1;
    while (cudaEventQuery(e) == cudaErrorNotReady) { if (now_s() - t0 > 2.0) break; }
    wake_us = (now_s() - t0) * 1e6;
    wait_ok = rw == CUDA_SUCCESS && !early && wake_us < 1.9e6;
    out.boolean("wait_value32_works", wait_ok).num("cpu_store_to_stream_completes_us", wake_us).str("wait_value32_result", cu_err(rw));
    cudaGetLastError();
  }
  // 3. cross device ping-pong with stream memops: 2 streams, 'rounds' round trips
  if (wait_ok) {
    hf[0] = 0; hf[32] = 0;
    cudaEvent_t ea, eb; cudaSetDevice(d0); cudaEventCreate(&ea); cudaEventCreate(&eb);
    for (int i = 1; i <= rounds; i++) {   // stream 1 answers, stream 0 asks
      cudaSetDevice(d1);
      cuStreamWaitValue32((CUstream)s1, fa[1], i, CU_STREAM_WAIT_VALUE_GEQ);
      cuStreamWriteValue32((CUstream)s1, fb[1], i, 0);
    }
    cudaSetDevice(d0); cudaEventRecord(ea, s0);
    for (int i = 1; i <= rounds; i++) {
      cuStreamWriteValue32((CUstream)s0, fa[0], i, 0);
      cuStreamWaitValue32((CUstream)s0, fb[0], i, CU_STREAM_WAIT_VALUE_GEQ);
    }
    cudaEventRecord(eb, s0);
    double t0 = now_s(); bool timed_out = false;
    while (cudaEventQuery(eb) == cudaErrorNotReady) { if (now_s() - t0 > 20.0) { timed_out = true; break; } }
    float ms = 0; if (!timed_out) cudaEventElapsedTime(&ms, ea, eb);
    out.boolean("pingpong_completed", !timed_out).num("round_trip_us", timed_out ? -1 : ms * 1000.0 / rounds).num("one_way_us", timed_out ? -1 : ms * 500.0 / rounds);
    if (timed_out) { out.str("status", "hang_in_pingpong"); puts(out.end().c_str()); fflush(stdout); _exit(0); }
    cudaSetDevice(d1); cudaStreamSynchronize(s1);
  }
  // 4. capture into a graph
  if (write_ok) {
    cudaSetDevice(d0); cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
    bool cap = OKC(cudaStreamBeginCapture(s0, cudaStreamCaptureModeGlobal));
    if (cap) {
      CUresult a = cuStreamWriteValue32((CUstream)s0, fa[0], 1000, 0);
      CUresult b = cuStreamWaitValue32((CUstream)s0, fa[0], 1000, CU_STREAM_WAIT_VALUE_GEQ);
      bool endok = OKC(cudaStreamEndCapture(s0, &g));
      bool inst = endok && g && OKC(cudaGraphInstantiate(&ge, g, 0));
      bool launched = false;
      if (inst) { launched = OKC(cudaGraphLaunch(ge, s0)) && OKC(cudaStreamSynchronize(s0)); }
      out.boolean("memops_capturable_in_graph", a == CUDA_SUCCESS && b == CUDA_SUCCESS && endok && inst).boolean("memops_graph_launch_ok", launched);
      if (!(a == CUDA_SUCCESS && b == CUDA_SUCCESS && endok && inst)) out.str("graph_note", cu_err(a) + "/" + cu_err(b) + "/" + g_last_err);
    } else out.str("graph_note", g_last_err);
  }
  out.str("status", "ok");
  puts(out.end().c_str());
  return 0;
}
