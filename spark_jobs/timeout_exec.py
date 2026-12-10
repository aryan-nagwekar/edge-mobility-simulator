"""Run a subprocess with a timeout and optional Mac benchmark telemetry."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import time


class Telemetry:
    """Record one-minute load at launch and every 30 seconds during a trial."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.samples = []
        listing = subprocess.check_output(["/bin/ps", "-A", "-o", "pid=,pcpu=,comm="],
                                          universal_newlines=True)
        processes = []
        for line in listing.splitlines():
            fields = line.split(None, 2)
            if len(fields) == 3:
                processes.append(dict(pid=int(fields[0]), cpu_percent=float(fields[1]), command=fields[2]))
        top = sorted(processes, key=lambda item: item["cpu_percent"], reverse=True)[:5]
        (self.directory / "top_cpu_start.json").write_text(json.dumps(top, indent=2) + "\n")
        self.sample()

    def sample(self):
        """Append a timestamped one-minute load sample."""
        record = dict(unix_s=time.time(), elapsed_s=time.monotonic() - self.started,
                      load_1m=os.getloadavg()[0])
        self.samples.append(record)
        file_path = self.directory / "load_samples.csv"
        with file_path.open("a") as stream:
            writer = csv.DictWriter(stream, fieldnames=["unix_s", "elapsed_s", "load_1m"])
            if len(self.samples) == 1:
                writer.writeheader()
            writer.writerow(record)

    def finalize(self):
        """Persist the arithmetic mean and number of readings for reporting."""
        values = [row["load_1m"] for row in self.samples]
        return dict(start_load_1m=values[0], mean_load_1m=sum(values)/len(values),
                    n_load_samples=len(values), telemetry_interval_s=30)


def run(args):
    """Execute one attempt, forwarding TERM and retaining its telemetry on exit."""
    measure = Telemetry(args.telemetry_dir) if args.telemetry_dir else None
    deadline = time.monotonic() + args.timeout
    next_sample = measure.started + 30 if measure else deadline
    with subprocess.Popen(args.command, start_new_session=True) as proc:
        def forward(signum, _frame):
            if proc.poll() is None:
                os.killpg(proc.pid, signum)
        signal.signal(signal.SIGTERM, forward)
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    forward(signal.SIGTERM, None)
                    try:
                        proc.wait(timeout=args.kill_after)
                    except subprocess.TimeoutExpired:
                        forward(signal.SIGKILL, None)
                        proc.wait()
                    return 124
                try:
                    return proc.wait(timeout=min(remaining, max(0, next_sample-time.monotonic())))
                except subprocess.TimeoutExpired:
                    if measure and time.monotonic() >= next_sample and proc.poll() is None:
                        measure.sample()
                        next_sample += 30
        except KeyboardInterrupt:
            forward(signal.SIGTERM, None)
            raise
        finally:
            if measure:
                summary = measure.finalize()
                summary["child_exit"] = proc.poll()
                (measure.directory / "telemetry.json").write_text(
                    json.dumps(summary, indent=2) + "\n")


def main():
    """Parse command options and return the application exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kill-after", type=float, default=20)
    parser.add_argument("--telemetry-dir")
    parser.add_argument("timeout", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
