# C3: ShareGPT profiling

GPUs: 4 NVIDIA A100
Client concurrency: 64
Profiled requests: 512
Token budget: 16384
Maximum sequences: 512

Trace folder: https://drive.google.com/drive/folders/1UKH1tXUkruqS1jQF3d6CTDOgOvJsywx5

## Files

- `server.1.nsys-rep`

Convert reports to SQLite with NVIDIA Nsight Systems.
See scripts/moe-profiling-group23/README.md.

Client concurrency is not a fixed GPU batch size.
These profiles are distinct from unprofiled serving results.
