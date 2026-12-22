# Disk-backed environments

For large calculations, the solver can keep inactive projected environment tensors in scratch files and retain the working environments in RAM. Each internal cut uses a reusable file slot. Asynchronous read-ahead and write-back are enabled by default to overlap I/O with the local computation.

The solver cleans up its scratch directory on normal return and handled errors or interruptions. Forced process termination can leave scratch files for later cleanup. Keep restart checkpoints in persistent storage; the environment tensors are reconstructed when the calculation resumes.

## C++ options

These fields belong to `Options` and are inherited by `ComplexOptions`. The table also gives the corresponding flags for the built-in command-line program `build/native/dmrg hubbard`.

| C++ field | Type | Default | Hubbard CLI flag | Meaning |
|---|---|---|---|---|
| `disk_environments` | `bool` | `false` | `--disk-environments` | Enable disk-backed environments (CLI value `1`) |
| `environment_disk_async` | `bool` | `true` | `--environment-disk-async` | Asynchronous read-ahead and write-back (CLI value `1`; `0` selects synchronous I/O) |
| `environment_disk_path` | `std::filesystem::path` | `"/tmp"` | `--environment-disk-path` | Parent directory for scratch storage, preferably node-local |
| `environment_cache_bytes` | `uint64_t` | `0` | `--environment-cache-bytes` | Additional in-memory cache budget in bytes. Zero retains only the required working window |
| `environment_disk_limit_bytes` | `uint64_t` | `0` | `--environment-disk-limit-bytes` | Disk allocation budget in bytes. Zero uses the automatic limit of 80% of initially available space. Supply a smaller positive limit when needed |

For example, configure a custom C++ calculation to use node-local `/tmp` with asynchronous disk I/O, minimal extra cache and a 200 GiB disk budget.

```cpp
Options opts;
opts.disk_environments = true;
opts.environment_disk_path = "/tmp";
opts.environment_disk_async = true;
opts.environment_cache_bytes = 0;
opts.environment_disk_limit_bytes = 200ULL << 30;
```

Set the other DMRG options as usual and pass `opts` to `dmrg`. For Complex128, configure the same fields on `ComplexOptions`. Use a scratch location with enough available space and keep the `.restart` checkpoint and final `.mps` on persistent storage, as described in [Checkpoints and continuation](checkpoints.md).

## Disk usage and timing statistics

After `dmrg`, inspect `result.disk_profile`, a `DiskEnvironmentProfile` with the following fields.

| Field | C++ type | Meaning |
|---|---|---|
| `reads`, `writes` | `uint64_t` | Number of environment file read and write operations |
| `read_bytes`, `write_bytes` | `uint64_t` | Cumulative bytes read from and written to disk |
| `cache_hits`, `cache_misses` | `uint64_t` | Cache hit and miss counts |
| `peak_files` | `uint64_t` | Peak number of environment files |
| `peak_file_bytes` | `uint64_t` | Peak scratch-file allocation in bytes |
| `peak_resident_bytes` | `uint64_t` | Peak resident environment bytes tracked by the disk cache |
| `peak_io_bytes` | `uint64_t` | Peak in-flight I/O buffer bytes |
| `read_seconds`, `write_seconds` | `double` | Cumulative read and write operation times in seconds |
| `wait_seconds` | `double` | Time spent waiting for I/O in seconds |

Cumulative read and write bytes measure the total I/O volume, while peak file bytes measures space usage at one time. The reusable file slots keep the disk footprint bounded during a sweep. See the [benchmark report](benchmarks.md#disk-backed-environment-measurements) for measured RAM and disk-backed performance.
