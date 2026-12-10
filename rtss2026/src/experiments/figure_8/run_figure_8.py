#!/usr/bin/env python3
"""Regenerate the host-contention measurements and plots used by Figure 8."""

import argparse
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

# The unified capture image installs Figure 8's pinned Python packages here so
# they cannot disturb the Holoscan SDK's Python environment.
bundled_python = Path(__file__).resolve().parent / "python"
if bundled_python.is_dir():
    sys.path.insert(0, str(bundled_python))

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


BASELINE_SIZES = (512, 1024, 2048)
PAPER_GPU_SMS = 142
PAPER_GREEN_SM_COUNTS = (4, 6, 8, 16, 32)
GREEN_SETTING_COUNT = 5
CSV_COLUMNS = ("Experiment", "Threads", "AvgExecTime", "MaxExecTime", "TotalTime")
BASELINE_THREADS = 12
GREEN_THREADS = 4
CALLS_PER_SEQUENCE = 100
DEFAULT_SAMPLES = 20
GREEN_CONTEXT_SYMBOLS = (
    "cuCtxFromGreenCtx",
    "cuDeviceGetDevResource",
    "cuDevResourceGenerateDesc",
    "cuDevSmResourceSplitByCount",
    "cuGreenCtxCreate",
    "cuGreenCtxDestroy",
)


def select_cuda_driver_library():
    """Use the host driver when capable, otherwise the bundled CUDA compat library."""
    try:
        native_driver = ctypes.CDLL("libcuda.so.1")
    except OSError as error:
        raise SystemExit(f"Unable to load the host CUDA driver library: {error}") from error

    missing = [name for name in GREEN_CONTEXT_SYMBOLS if not hasattr(native_driver, name)]
    if not missing:
        print("Using the host CUDA driver library (Green Context API available)", flush=True)
        return

    compat = Path(os.environ.get("RTSS_CUDA_COMPAT", "/usr/local/cuda-12.8/compat"))
    compat_driver = compat / "libcuda.so.1"
    if not compat_driver.is_file():
        raise SystemExit(
            "The host CUDA driver library lacks the Green Context API "
            f"({', '.join(missing)}), and {compat_driver} is unavailable"
        )

    current = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = str(compat) + (f":{current}" if current else "")
    print(
        "Host CUDA driver library lacks the Green Context API; "
        f"using CUDA 12.4 compatibility library from {compat}",
        flush=True,
    )


def green_partition_constraints(compute_capability):
    major = int(compute_capability.split(".", 1)[0])
    if major >= 9:
        return 8, 8
    if major >= 8:
        return 4, 2
    if major >= 7:
        return 2, 2
    return 1, 1


def scaled_green_sm_counts(device):
    """Return five distinct legal settings, anchored to the 142-SM paper GPU."""
    total_sms = device["sm_count"]
    minimum, alignment = green_partition_constraints(device["compute_capability"])
    legal = list(range(minimum, total_sms + 1, alignment))
    if len(legal) < GREEN_SETTING_COUNT:
        raise SystemExit(
            f"{device['name']} exposes only {len(legal)} distinct legal Green Context "
            f"sizes ({minimum}-SM minimum, {alignment}-SM alignment); five are required"
        )

    scale = min(1.0, total_sms / PAPER_GPU_SMS)
    targets = [paper_sms * scale for paper_sms in PAPER_GREEN_SM_COUNTS]
    selected = []
    first_legal_index = 0
    for index, target in enumerate(targets):
        remaining = len(targets) - index - 1
        last_legal_index = len(legal) - remaining - 1
        candidates = range(first_legal_index, last_legal_index + 1)
        chosen_index = min(candidates, key=lambda candidate: abs(legal[candidate] - target))
        selected.append(legal[chosen_index])
        first_legal_index = chosen_index + 1
    return tuple(selected)


def command(arguments, *, capture=False):
    print("+", " ".join(map(str, arguments)), flush=True)
    return subprocess.run(
        list(map(str, arguments)),
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )


def build(source, executable):
    compiler = shutil.which("nvcc")
    if compiler is None:
        raise SystemExit(
            "nvcc was not found. Run through the CUDA container or load a CUDA "
            "12.4+ toolkit on the Linux host."
        )
    executable.parent.mkdir(parents=True, exist_ok=True)
    command(
        [
            compiler,
            "-O3",
            "-std=c++11",
            source,
            "-o",
            executable,
            "-lpthread",
            "-lcuda",
        ]
    )


def device_info(executable):
    print("Querying CUDA device properties", flush=True)
    completed = command([executable, "--device-info"], capture=True)
    try:
        name, capability, sm_count, *_ = completed.stdout.strip().split("\t")
        return {"name": name, "compute_capability": capability, "sm_count": int(sm_count)}
    except ValueError as error:
        raise SystemExit(f"Unexpected --device-info output: {completed.stdout!r}") from error


def benchmark(executable, output, arguments, samples):
    output.parent.mkdir(parents=True, exist_ok=True)
    command(
        [
            executable,
            *arguments,
            "--samples",
            samples,
            "--output",
            output,
        ]
    )


def validate_csv(path, samples, max_threads):
    if not path.is_file():
        raise SystemExit(f"Missing measurement file: {path}")
    frame = pd.read_csv(path)
    if tuple(frame.columns) != CSV_COLUMNS:
        raise SystemExit(f"Unexpected columns in {path}: {list(frame.columns)}")
    expected_rows = samples * max_threads
    if len(frame) != expected_rows:
        raise SystemExit(f"{path} has {len(frame)} rows; expected {expected_rows}")
    expected_threads = set(range(1, max_threads + 1))
    if set(frame["Threads"].unique()) != expected_threads:
        raise SystemExit(f"{path} does not contain thread counts 1 through {max_threads}")
    if frame[["AvgExecTime", "MaxExecTime"]].isna().any().any():
        raise SystemExit(f"{path} contains missing timing values")
    return frame


def read_plot_data(path, label, green):
    frame = pd.read_csv(path)
    # Publication inputs include legacy per-operation column names. Preserve
    # the normalization performed by the original plotting script.
    if "AvgLaunch" in frame.columns and "AvgExecTime" not in frame.columns:
        frame = frame.rename(
            columns={"AvgLaunch": "AvgExecTime", "MaxLaunch": "MaxExecTime"}
        )
    elif "AvgMallocFree" in frame.columns and "AvgExecTime" not in frame.columns:
        frame = frame.rename(
            columns={
                "AvgMallocFree": "AvgExecTime",
                "MaxMallocFree": "MaxExecTime",
            }
        )
    if green:
        # Figure 8(b) uses maxima over consecutive groups of ten samples.
        frame["Chunk"] = (frame["Experiment"] - 1) // 10
        frame = frame.groupby(["Threads", "Chunk"], as_index=False)["MaxExecTime"].max()
    frame["Label"] = label
    return frame


def plot(files, output):
    try:
        import seaborn as sns
    except ImportError as error:
        raise SystemExit(
            "Plotting requires seaborn; use the experiment container or install it locally"
        ) from error

    data = pd.concat(
        [read_plot_data(path, label, green) for path, label, green in files],
        ignore_index=True,
    )
    visible_max = data.groupby(["Threads", "Label"])["MaxExecTime"].quantile(0.95).max()
    labels = list(data["Label"].unique())
    palette = sns.color_palette("Paired", n_colors=len(labels))
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    sns.boxplot(
        data=data,
        x="Threads",
        y="MaxExecTime",
        hue="Label",
        palette=palette,
        showfliers=False,
        whis=(0, 95),
        linewidth=0.5,
        width=0.72,
        ax=axis,
    )
    axis.set(
        xlabel="Concurrent Host Threads",
        ylabel="Latency (ms)",
        ylim=(0, visible_max * 1.1),
    )
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(True, axis="y", linestyle="--", alpha=0.45)
    axis.grid(True, axis="x", linestyle="--", alpha=0.35)
    axis.legend(
        title=None,
        ncol=2,
        frameon=True,
        fancybox=False,
        edgecolor="0.8",
        loc="upper left",
        borderaxespad=0.4,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    sns.despine(ax=axis)
    figure.subplots_adjust(top=0.96, bottom=0.14, left=0.08, right=0.98)
    figure.savefig(output, dpi=600)
    plt.close(figure)


def plot_results(results, green_sm_counts=None):
    try:
        import seaborn as sns
    except ImportError as error:
        raise SystemExit(
            "Plotting requires seaborn; use the experiment container or install it locally"
        ) from error

    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 15,
            "axes.titlesize": 15,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "legend.title_fontsize": 8,
        }
    )
    baseline = [
        (results / "raw" / "baseline" / f"malloc_{size}.csv", f"Malloc: {size}", False)
        for size in BASELINE_SIZES
    ]
    baseline += [
        (results / "raw" / "baseline" / f"matmul_{size}.csv", f"MatMul: {size}", False)
        for size in BASELINE_SIZES
    ]
    if green_sm_counts is None:
        malloc_green = {
            int(path.stem.removeprefix("malloc_sm"))
            for path in (results / "raw" / "green").glob("malloc_sm*.csv")
        }
        matmul_green = {
            int(path.stem.removeprefix("matmul_sm"))
            for path in (results / "raw" / "green").glob("matmul_sm*.csv")
        }
        if malloc_green != matmul_green:
            raise SystemExit("Figure 8(b) malloc and MatMul SM settings do not match")
        green_sm_counts = tuple(sorted(malloc_green))
        if len(green_sm_counts) != GREEN_SETTING_COUNT:
            raise SystemExit(
                f"Figure 8(b) requires exactly {GREEN_SETTING_COUNT} SM settings; "
                f"found {len(green_sm_counts)}"
            )

    green = [
        (results / "raw" / "green" / f"malloc_sm{sms}.csv", f"Malloc: 1024, SM: {sms}", True)
        for sms in green_sm_counts
    ]
    green += [
        (results / "raw" / "green" / f"matmul_sm{sms}.csv", f"MatMul: 512, SM: {sms}", True)
        for sms in green_sm_counts
    ]
    missing_baseline = [str(path) for path, _, _ in baseline if not path.is_file()]
    if missing_baseline:
        raise SystemExit("Missing Figure 8 inputs:\n" + "\n".join(missing_baseline))
    results.mkdir(parents=True, exist_ok=True)
    plot(baseline, results / "figure_8a.png")
    plot(green, results / "figure_8b.png")


def run_experiments(output, executable, device, samples):
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "12"
    raw = output / "raw"
    green_sm_counts = scaled_green_sm_counts(device)
    print(
        f"Green Context settings for {device['sm_count']} SMs: "
        + ", ".join(map(str, green_sm_counts)),
        flush=True,
    )
    total_configurations = len(BASELINE_SIZES) * 2 + len(green_sm_counts) * 2
    configuration = 0

    for size in BASELINE_SIZES:
        for workload in ("malloc", "matmul"):
            configuration += 1
            print(
                f"\n[{configuration}/{total_configurations}] Figure 8(a): "
                f"{workload}, size={size}",
                flush=True,
            )
            option = [f"--{workload}-only"]
            option += ["--malloc-size" if workload == "malloc" else "--matmul-size", size]
            option += [
                "--malloc-launches" if workload == "malloc" else "--matmul-launches",
                CALLS_PER_SEQUENCE,
            ]
            path = raw / "baseline" / f"{workload}_{size}.csv"
            benchmark(executable, path, option, samples)
            validate_csv(path, samples, BASELINE_THREADS)
            print(f"[{configuration}/{total_configurations}] Completed: {path}", flush=True)

    for sms in green_sm_counts:
        for workload in ("malloc", "matmul"):
            configuration += 1
            print(
                f"\n[{configuration}/{total_configurations}] Figure 8(b): "
                f"{workload}, Green Context SMs={sms}",
                flush=True,
            )
            payload_option = "--malloc-size" if workload == "malloc" else "--matmul-size"
            payload = 1024 if workload == "malloc" else 512
            path = raw / "green" / f"{workload}_sm{sms}.csv"
            benchmark(
                executable,
                path,
                [
                    f"--{workload}-only", payload_option, payload,
                    "--malloc-launches" if workload == "malloc" else "--matmul-launches",
                    CALLS_PER_SEQUENCE, "--green-contexts", "--sm-partition", sms,
                ],
                samples,
            )
            validate_csv(path, samples, GREEN_THREADS)
            print(f"[{configuration}/{total_configurations}] Completed: {path}", flush=True)
    return green_sm_counts


def parse_args():
    root = Path(__file__).resolve().parent
    artifact_root = root.parents[2]
    default_output = Path(
        os.environ.get("RTSS_RESULTS", artifact_root / "results" / "figure_8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "plot", "preflight"), nargs="?", default="run")
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument(
        "--samples",
        type=lambda value: positive_integer(value, "--samples"),
        default=DEFAULT_SAMPLES,
        help=f"recorded samples for each measurement configuration (default: {DEFAULT_SAMPLES})",
    )
    parser.add_argument(
        "--executable",
        type=Path,
        default=Path(
            os.environ.get(
                "RTSS_CUDA_BENCHMARK",
                Path(tempfile.gettempdir()) / "rtss_cuda_host_contention",
            )
        ),
    )
    return parser.parse_args(), root


def positive_integer(value, option):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{option} must be a positive integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"{option} must be a positive integer")
    return parsed


def main():
    args, root = parse_args()
    if args.action == "plot":
        plot_results(args.output)
        return

    select_cuda_driver_library()
    if args.executable.is_file():
        print(f"Using prebuilt benchmark: {args.executable}", flush=True)
    else:
        build(root / "cuda_host_contention.cu", args.executable)
    info = device_info(args.executable)
    print(
        f"GPU: {info['name']} (compute {info['compute_capability']}, "
        f"{info['sm_count']} SMs)",
        flush=True,
    )
    if args.action == "preflight":
        settings = scaled_green_sm_counts(info)
        print("Green Context settings: " + ", ".join(map(str, settings)))
        return

    print("Starting the 16 Figure 8 measurement configurations", flush=True)
    green_sm_counts = run_experiments(
        args.output, args.executable, info, args.samples
    )
    print("Measurements complete; generating Figure 8", flush=True)
    plot_results(args.output, green_sm_counts)
    print(f"Figure 8 outputs written under {args.output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"Command failed with exit code {error.returncode}", file=sys.stderr)
        raise SystemExit(error.returncode) from error
