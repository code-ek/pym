# Hardware Microbenchmark Probes

Standalone CUDA and C++ probes used to measure hardware baselines on multi-GPU, NVLink-less systems:

- `p1_m0.cu` / `p1b_streamops.cu`: Stream synchronization and kernel launch overhead.
- `p2_zerocopy.cu`: PCIe zero-copy pinned host-memory read bandwidth from GPUs.
- `p3_copy.cu`: Host-to-device and device-to-host copy bandwidth.
- `p4a_cpu_membw.cpp`: Multi-NUMA CPU DRAM read bandwidth.
- `p4b_cpu_gpu_flag.cu`: Host-mapped cross-GPU reduction and CPU/GPU flag latency.
- `p5_launch.cu`: CUDA kernel launch microbenchmark.

## Building & Running (Linux + CUDA 12.x)

```bash
cd probes
./build.sh
python3 run_all.py
```
