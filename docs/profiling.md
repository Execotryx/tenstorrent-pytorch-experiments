# Tracy and performance artifacts

## Two trace modes, never one run

The experiment history used both:

1. TT runtime trace for repeated on-device execution;
2. Tracy host/device profiling through `python3 -m tracy -p -r --sync-host-device`.

Enabling both caused:

```text
TT_FATAL: Event Synchronization is not supported during trace capture.
```

Run separate measurements. A trace-optimized throughput number and a Tracy-instrumented diagnostic run answer different questions.

## Correct wrapper form

```bash
PYTHON_BIN=python3 \
  bash scripts/run_tracy.sh \
  examples/tt_xla/resnet50_cifar100.py --batch-size 1
```

The executable precedes `-m tracy`; it is not itself a module name.

## Minimal artifact set

When the complete archive is too large, retain these files:

```text
.tracy_artifacts/.logs/cpp_device_perf_report.csv
.tracy_artifacts/.logs/profile_log_device.csv
.tracy_artifacts/reports/<run>/ops_perf_results_<run>.csv
.tracy_artifacts/reports/<run>/profile_log_device.csv
```

Also keep the `.tracy` capture when feasible. TT-NN Visualizer expects a device profile log, an operation performance CSV, and a host Tracy profile for its performance-report view.

## Missing capture/export binaries

In the preserved environment, `pjrt-plugin-tt` did not include the expected capture/export executables. The workaround built Tenstorrent's Tracy fork and placed the release binaries in the plugin `bin` directory. The official TT-Metal profiler report now documents equivalent `tracy-capture` and `tracy-csvexport` tools under TT-Metal builds.

Typical build prerequisites encountered in the workaround:

```text
libcapstone-dev
pkg-config
libtbb-dev
```

## Analysis

The included analyzer discovers the essential CSVs, records schemas and numeric summaries, then ranks candidate duration/latency/time/cycle columns:

```bash
python scripts/analyze_tracy_ops.py \
  --root /path/to/run \
  --output tracy_analysis.log
```

This intentionally does not assume one fixed CSV schema; columns changed across profiler outputs.
