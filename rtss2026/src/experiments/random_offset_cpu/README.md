# Random-Offset Lockstep CPU Profiling

Application: [random_offset](../../applications/multiai_ultrasound/random_offset)

This experiment uses an eight-way post-compute release and Holoscan's
eight-worker Event-based scheduler. Each measured invocation receives a new
deterministic delay from 0 through 5,200 us before its CUDA work. The run uses
15,000 frames and seed 0 while retaining the original 10 ms contention spin.

Each measured operator records an arrival after compute and returns so
Holoscan can publish its output. Its next invocation waits for all eight
arrivals before applying the delay. Analysis removes 60 application warmup
ticks, five post-activation warmup rounds, and the final termination tick,
leaving 14,934 rounds.
