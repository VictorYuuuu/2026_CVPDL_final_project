"""Run one server command with wall time and sampled whole-GPU VRAM telemetry."""
import argparse
import os
from datetime import datetime, timezone
import subprocess
import time
from pathlib import Path
from .common import write_json


def monitored_gpu_id():
    return os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, help='New per-command telemetry directory')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command:
        p.error('Missing command after --')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    start, tick, peak, code, samples = datetime.now(timezone.utc).isoformat(), time.perf_counter(), 0, 1, 0
    gpu_id = monitored_gpu_id()
    try:
        with (out / 'stdout.log').open('x', encoding='utf-8') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    gpu = subprocess.run(['nvidia-smi', f'--id={gpu_id}', '--query-gpu=memory.used',
                                          '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
                    peak = max(peak, int(gpu.stdout.strip()))
                    samples += 1
                    code = process.poll()
                    if code is not None:
                        break
                    time.sleep(1)
            except BaseException:
                process.terminate()
                process.wait()
                code = 1
                raise
    finally:
        write_json(out / 'telemetry.json', dict(command=command, cwd=str(Path.cwd()), start_utc=start,
                   end_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - tick,
                   exit_code=code, peak_whole_GPU_used_MiB=peak, memory_samples_N=samples,
                   sampling_seconds=1, monitored_gpu_id=gpu_id,
                   caveat='Whole GPU usage; brief peaks between samples can be missed.'))
    raise SystemExit(code)


if __name__ == '__main__':
    main()
