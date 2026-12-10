# Source

- `applications/` contains the Holoscan and GC benchmark application source.
- `experiments/` describes each captured dataset and contains its exact YAML
  configurations. Each experiment README links to its application.
- `analysis/extraction/` converts compact Nsight SQLite profiles into analysis
  inputs and GC benchmark figures.
- `analysis/figure_7/` plots the SM-sweep figure.
- `analysis/response_time/` performs partition search and response-time
  analysis for Tables VI and VII.
- `analysis/verify_figures.py` validates generated figures against
  `analysis/figure_contract.json`.
- `analysis/application.dot` is the application graph used by response-time
  analysis.

Figure 8 is under `experiments/figure_8/` because it contains the measurement
benchmark as well as its plotting implementation.
