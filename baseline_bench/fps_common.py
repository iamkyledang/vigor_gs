"""
Shared timing for the baseline FPS harnesses (fps_*.py): every method is timed the same way on the GPU this runs on.

    frames: test views of the method's own test split, rendered at the method's training resolution
    timed:  CUDA events around the per-view render call of the method's own render path (the work its render script
            does for one test image: deformation networks, rasterization / ray tracing, composition); moving the view's
            data to the GPU, saving and metrics are outside the timed region
    passes: `warmup` untimed passes over the test views, then `repeats` timed passes; FPS = 1000 / mean ms over all
            timed frames (the same rule as measure_fps.py / measure_fps_main.py of VIGOR-GS)

Before a measurement the GPU must be idle (wait_for_idle_gpu): another program on the GPU slows the frames down.
`python fps_common.py wait` runs only that wait (used by run_baseline_bench.sh before measure_fps_main.py).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

def _register_jit_extensions():
    """torch >= 2.x's cpp_extension.load() returns the built module without putting its build folder on sys.path, but
    nvdiffrast (`importlib.import_module('nvdiffrast_plugin')`) and nvdiffrec's renderutils (`import renderutils_plugin`)
    import it by name right after load(), which then fails with ModuleNotFoundError. Register the loaded module under its
    name so that import finds it (the build itself is unchanged)."""
    try:
        import torch.utils.cpp_extension as cpp_extension
    except Exception:  # noqa: BLE001
        return
    if getattr(cpp_extension.load, '_registers_module', False):
        return
    original = cpp_extension.load

    def load(name, *args, **kwargs):
        module = original(name, *args, **kwargs)
        if not isinstance(module, str):
            sys.modules.setdefault(name, module)
        return module

    load._registers_module = True
    cpp_extension.load = load


_register_jit_extensions()

IDLE_UTILIZATION = 10.0  # percent
IDLE_SAMPLES = 3  # consecutive idle readings
POLL_SECONDS = 15


def gpu_load():
    """Utilization (%) and memory in use (MB) from nvidia-smi, or None."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                             text=True, capture_output=True).stdout.strip().splitlines()[0]
        utilization, memory = (float(v) for v in out.split(','))
        return {'utilization_percent': utilization, 'memory_used_mb': memory}
    except Exception:  # noqa: BLE001
        return None


def wait_for_idle_gpu(label=''):
    """Block until the GPU utilization stays below IDLE_UTILIZATION for IDLE_SAMPLES readings (BENCH_NO_WAIT=1: skip)."""
    if os.environ.get('BENCH_NO_WAIT') == '1':
        return gpu_load()
    idle, announced = 0, False
    while True:
        load = gpu_load()
        if load is None:
            return None
        if load['utilization_percent'] < IDLE_UTILIZATION:
            idle += 1
            if idle >= IDLE_SAMPLES:
                if announced:
                    print(f'[fps] GPU idle again, measuring {label}', flush=True)
                return load
            time.sleep(2)
            continue
        idle = 0
        if not announced:
            print(f'[fps] GPU busy ({load["utilization_percent"]:.0f} %, {load["memory_used_mb"]:.0f} MB) before {label}: '
                  f'waiting until it is idle (another program would slow the frames down; BENCH_NO_WAIT=1 skips this)', flush=True)
            announced = True
        time.sleep(POLL_SECONDS)


def time_views(views, run, prepare=None, release=None, warmup=1, repeats=3):
    """Per-view CUDA-event times (ms): `prepare(view)` (untimed), `run(view)` (timed), `release(view)` (untimed)."""
    import torch

    def one(view, timed):
        item = prepare(view) if prepare else view
        if timed:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        run(item)
        if timed:
            end.record()
        torch.cuda.synchronize()
        if release:
            release(item)
        return begin.elapsed_time(end) if timed else None

    with torch.no_grad():
        for _ in range(warmup):
            for view in views:
                one(view, False)
        passes = [[one(view, True) for view in views] for _ in range(repeats)]
    return passes


def measure(label, views, run, size, out_path, extra=None, prepare=None, release=None, warmup=1, repeats=3):
    """Wait for an idle GPU, time the views, write the record to out_path and return it."""
    import torch

    if not views:
        raise RuntimeError(f'{label}: no test views')
    load = wait_for_idle_gpu(label)
    torch.cuda.reset_peak_memory_stats()
    passes = time_views(views, run, prepare, release, warmup, repeats)
    timed = np.concatenate([np.asarray(p) for p in passes])
    record = {
        'label': label, 'gpu': torch.cuda.get_device_name(), 'size': list(size), 'frames': len(views),
        'warmup_passes': warmup, 'timed_passes': repeats,
        'mean_ms': float(timed.mean()), 'std_ms': float(timed.std()), 'median_ms': float(np.median(timed)),
        'fps': 1000.0 / float(timed.mean()), 'fps_per_pass': [1000.0 / float(np.mean(p)) for p in passes],
        'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20, 'gpu_before': load,
        'measured': time.strftime('%Y-%m-%d %H:%M:%S %z'), **(extra or {}),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2))
    print(f'[fps] {label}: {record["fps"]:.3f} FPS ({record["mean_ms"]:.1f} ± {record["std_ms"]:.1f} ms, '
          f'{len(views)} views x {repeats}, {size[0]}x{size[1]}) -> {out_path}', flush=True)
    return record


def with_argv(model_path, source_path, extra=()):
    """sys.argv for a 3DGS-style get_combined_args: the run's saved cfg_args, with this machine's scene path."""
    sys.argv = [sys.argv[0], '-m', str(model_path), '-s', str(source_path), *extra]


if __name__ == '__main__':
    if sys.argv[1:] == ['wait']:
        wait_for_idle_gpu(os.environ.get('BENCH_LABEL', ''))
    else:
        raise SystemExit('usage: python fps_common.py wait')
