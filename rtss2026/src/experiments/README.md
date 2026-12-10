# Experiments

Each directory matches one captured dataset, contains its exact YAML
configurations, and links to the application used for capture.

| Dataset | Purpose |
| --- | --- |
| `gc_benchmark` | Green Context microbenchmark |
| `isolated_sm_sweep` | Multi AI GPU profiling without memory contention |
| `memory_contention_sm_sweep` | Multi AI GPU profiling with a colocated memory hammer |
| `random_offset_cpu` | Revised lockstep profiling with random release offsets |
| `final_partition_validation` | No-GC and RTA-selected-GC end-to-end validation for Table VII |
| `figure_8` | Standalone CUDA host-contention benchmark and plots |
