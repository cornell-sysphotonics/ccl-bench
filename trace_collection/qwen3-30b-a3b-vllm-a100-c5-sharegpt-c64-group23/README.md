# C5: ShareGPT profiling

GPUs: 8 NVIDIA A100
Client concurrency: 64
Profiled requests: 64
Token budget: 8192
Maximum sequences: 256

Trace folder: https://drive.google.com/drive/folders/1Op7cZ8BAKUZNTWKkN4LBl_mB3STAcsu7

## Files

- `server.nsys-rep`
- `server_node1.nsys-rep`

Convert reports to SQLite with NVIDIA Nsight Systems.
See scripts/moe-profiling-group23/README.md.

Client concurrency is not a fixed GPU batch size.
These profiles are distinct from unprofiled serving results.
