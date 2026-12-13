# ONNX & Inference Latency Benchmark

## Test Conditions
- **OS / CPU**: Windows-10-10.0.19045-SP0 (16 logical CPUs)
- **GPU**: NVIDIA GeForce GTX 1660 Ti
- **Runtimes**: PyTorch `2.6.0+cu124`, ONNX Runtime `1.32.0`, Ultralytics `8.4.236`
- **Input resolution**: `640x640` FP32 (`warmup=10`, `runs=50`)
- **Artifact sizes**: PyTorch `.pt` = **6.207 MB**, ONNX `.onnx` = **12.184 MB**

## Latency Results (End-to-End = Letterbox + Inference + NMS; Forward = Raw Runtime Only)
| Backend | E2E Mean (ms) | E2E P50 (ms) | E2E P95 (ms) | E2E Throughput (FPS) | Forward P50 (ms) | Forward P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `onnx_cpu` (onnxruntime (CPUExecutionProvider)) | 35.56 | 34.78 | 42.41 | 28.12 | 29.24 | 36.70 |
| `pytorch_cpu` (pytorch (cpu)) | 64.47 | 63.85 | 75.24 | 15.51 | 58.47 | 65.01 |
| `pytorch_gpu` (pytorch (cuda:0)) | 11.77 | 11.82 | 12.31 | 84.99 | 7.60 | 8.06 |
