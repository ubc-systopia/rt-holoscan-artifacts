# Final-Partition Validation

Application: [paper_app](../../applications/multiai_ultrasound/paper_app)

- Table VII row (i): no-GC end-to-end validation.
- Table VII row (ii): GC end-to-end validation using the fixed partition
  `[4, 2, 2, 26, 54, 48, 6]` selected by the paper's exhaustive RTA from the
  concurrent-CPU and memory-contention GPU profiles.
- Seeds 1--3; 5,000 frames per configuration.

The capture workflow validates the RTA-selected paper partition. It does not
rerun the RTA or derive a new partition during capture. On a GPU other than the
paper's 142-SM RTX 6000 Ada, `gpu_layout.py` scales the paper partition to the
available SM count; that scaled partition is not a new RTA solution.
