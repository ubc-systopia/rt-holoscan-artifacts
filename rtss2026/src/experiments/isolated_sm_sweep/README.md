# Isolated SM Sweep

Application: [paper_app](../../applications/multiai_ultrasound/paper_app)

- Paper app, Greedy scheduler, no hammer.
- One shared target GC; X advances in two-SM groups through the detected GPU's
  full SM count (2, 4, ..., 142 on the paper platform; ..., 108 on an A100).
- Device synchronization after each operator isolates its GPU work.
