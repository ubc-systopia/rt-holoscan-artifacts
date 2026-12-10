# Memory-Contention SM Sweep

Application: [memory_contention](../../applications/multiai_ultrasound/memory_contention)

This experiment reserves one two-SM group for the primary context and divides
the remainder between target and hammer Green Contexts. It sweeps each legal
target allocation while leaving at least one group for the hammer: 2 through
138 SMs on the 142-SM paper GPU and 2 through 104 SMs on a 108-SM A100. A
persistent STREAM-like triad in the hammer
partition operates on three 256 MiB arrays and performs two reads and one
write per element.

The target uses the Greedy scheduler and synchronizes only its own work, which
keeps the hammer active during measurement. Analysis removes the first 50
operator ticks and the final termination tick.
