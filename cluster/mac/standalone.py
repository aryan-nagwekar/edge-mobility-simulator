"""Run EC+ benchmark pilots or repetitions on native macOS standalone Spark."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen


def _unused_port(assigned):
    while True:
        with socket.socket() as candidate:
            candidate.bind(("127.0.0.1", 0))
            port = candidate.getsockname()[1]
        if port not in assigned:
            assigned.add(port)
            return port


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _runtime():
    if platform.system() != "Darwin":
        raise ValueError("the native Mac benchmark requires macOS")
    hardware = subprocess.check_output(["/usr/bin/uname", "-m"], text=True).strip()
    physical = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.physicalcpu"], text=True))
    p_cores = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True))
    e_cores = physical - p_cores
    if e_cores:
        measured_e = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.perflevel1.physicalcpu"], text=True))
        if measured_e != e_cores:
            raise ValueError("physical core totals do not match the P/E split")
    java = Path(os.environ["JAVA_HOME"]) / "bin/java"
    info = subprocess.check_output([str(java), "-XshowSettings:properties", "-version"],
                                   text=True, stderr=subprocess.STDOUT)
    detected = re.search(r"os.arch = (\S+)", info).group(1)
    aliases = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x86_64", "amd64": "x86_64"}
    if any(aliases.get(item) != aliases.get(hardware) for item in (platform.machine(), detected)):
        raise ValueError("Python and the JVM must match the Mac hardware architecture")
    import pyspark
    if not pyspark.__version__.startswith("3.5."):
        raise ValueError("the Mac benchmark requires PySpark 3.5")
    return physical, hardware, pyspark.__version__, p_cores, e_cores


def _require_ac():
    status = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], text=True)
    if "'AC Power'" not in status.splitlines()[0]:
        raise RuntimeError("AC power is required for the controlled Mac benchmark")


def _wait_for_load(out):
    """Wait at most five minutes for one-minute load below 2 before a trial."""
    deadline = time.monotonic() + 300
    while True:
        _require_ac()
        load = os.getloadavg()[0]
        if load < 2 or time.monotonic() >= deadline:
            with (out / "load_gate.log").open("a") as stream:
                stream.write(f"{time.time():.3f} load_1m={load:.2f} gate={'below_2' if load < 2 else '5_minute_limit'}\n")
            return
        time.sleep(min(15, max(0, deadline - time.monotonic())))


def _run_measurement(command, env, controlled):
    if controlled:
        _require_ac()
    with subprocess.Popen(command, env=env, start_new_session=True) as process:
        try:
            while True:
                try:
                    code = process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if controlled:
                        _require_ac()
                    continue
                if controlled:
                    _require_ac()
                if code:
                    raise subprocess.CalledProcessError(code, command)
                break
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            raise


def _update_summary(out, env):
    if not any(out.glob("*/metrics.json")):
        return
    subprocess.run([sys.executable, "-m", "spark_jobs.collect_metrics", "--combine",
                    str(out), "--out", str(out / "results.csv")], env=env, check=True)


def run_level(args, executors, operations, env):
    """Start isolated worker JVMs, perform requested measurements, and shut them down."""
    work = args.out / "standalone" / f"e{executors}"
    work.mkdir(parents=True, exist_ok=True)
    assigned = set()
    listen, ui = _unused_port(assigned), _unused_port(assigned)
    spark = Path(sys.executable).parent / "spark-class"
    host = f"spark://127.0.0.1:{listen}"
    with ExitStack() as stack:
        def start(class_name, options, logname):
            stream = stack.enter_context((work / logname).open("a"))
            proc = subprocess.Popen([str(spark), class_name, *options], stdout=stream,
                                    stderr=subprocess.STDOUT, env=env)
            stack.callback(_stop, proc)
            return proc

        master = start("org.apache.spark.deploy.master.Master",
                       ["--host", "127.0.0.1", "--port", str(listen), "--webui-port", str(ui)],
                       "master.log")
        workers = []
        for index in range(executors):
            directory = work / f"worker-{index + 1}"
            directory.mkdir(exist_ok=True)
            workers.append(start("org.apache.spark.deploy.worker.Worker",
                ["--host", "127.0.0.1", "--port", str(_unused_port(assigned)),
                 "--webui-port", str(_unused_port(assigned)), "--cores", "1",
                 "--memory", args.worker_memory, "--work-dir", str(directory), host],
                f"worker-{index + 1}.log"))
        for _ in range(90):
            if master.poll() is not None or any(worker.poll() is not None for worker in workers):
                raise RuntimeError(f"a Spark JVM exited. Inspect {work}")
            try:
                with urlopen(f"http://127.0.0.1:{ui}/json/", timeout=2) as response:
                    status = json.load(response)
                alive = [worker for worker in status["workers"] if worker["state"] == "ALIVE"]
                if len(alive) == executors and all(worker["cores"] == 1 for worker in alive):
                    break
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"workers did not register. Inspect {work}")
        for mode, rep, extra in operations:
            tag = f"pilot-{extra['EDGE_PILOT_RUNS']}-r{rep}" if mode == "pilot" else f"{mode}-e{executors}-r{rep}"
            recorded = args.out / tag / "metrics.json"
            if recorded.exists():
                result = json.loads(recorded.read_text())
                if (result.get("platform") != env["EDGE_BENCH_LABEL"] or result.get("E") != executors
                        or result.get("n_load_samples", 0) < 1):
                    raise ValueError(f"incompatible existing measurement at {recorded}")
                continue
            if args.require_ac:
                _wait_for_load(args.out)
            _run_measurement(["bash", "spark_jobs/bench.sh", mode, str(executors), str(rep)],
                             dict(env, EDGE_SPARK_MASTER=host, **extra), args.require_ac)
            if args.require_ac:
                _update_summary(args.out, env)
            if args.require_ac and mode == "strong" and executors == 1 and rep == 1:
                wall = json.loads(recorded.read_text())["wall_s"]
                if not 1200 <= wall <= 2400:
                    print(f"B1 E=1 wall time {wall:.1f}s is outside the 20–40 minute sizing window", flush=True)


def _serial(args, env, rep):
    work = args.out / f"serial-e1-r{rep}"
    destination = work / "metrics.json"
    if destination.exists():
        return
    telemetry = work / f"telemetry-{int(time.time())}"
    _run_measurement([sys.executable, "-m", "spark_jobs.timeout_exec", "--telemetry-dir", str(telemetry),
                      os.environ.get("EDGE_TIMEOUT_S", "7200"), "bash", "spark_jobs/bench.sh",
                      "serial", "1", str(rep)], env, args.require_ac)
    metrics = json.loads(destination.read_text())
    observed = json.loads((telemetry / "telemetry.json").read_text())
    metrics.update({name: observed[name] for name in
                    ("start_load_1m", "mean_load_1m", "n_load_samples", "telemetry_interval_s")})
    metrics["telemetry_dir"] = telemetry.name
    destination.write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    """Run calibration pilots, a specific measurement, or the full Mac benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("bench/mac"))
    parser.add_argument("--worker-memory", default="768m")
    parser.add_argument("--mode", choices=["pilot", "strong", "weak", "overhead", "serial", "full"],
                        default="pilot")
    parser.add_argument("--pilot-runs", type=int, nargs=2, default=[120, 480])
    parser.add_argument("--executors", type=int, default=1)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--target-s", type=int, default=1800)
    parser.add_argument("--require-ac", action="store_true")
    args = parser.parse_args()
    if args.require_ac:
        _require_ac()
    physical, hardware, version, p_cores, e_cores = _runtime()
    levels = [e for e in (1, 2, 4, 8) if e <= physical]
    if args.executors not in levels:
        parser.error(f"supported levels on this Mac are {levels}")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    label = f"single-node, {physical} physical cores"
    metadata = dict(platform=label, physical_cores=physical, architecture=hardware,
                    pyspark=version, executors=levels, p_cores=p_cores, e_cores=e_cores,
                    require_ac=args.require_ac)
    (args.out / "machine.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, sort_keys=True), flush=True)
    spec = args.out / "B1-calibrated.json"
    env = dict(os.environ, EDGE_BENCH_DIR=str(args.out), EDGE_BENCH_LABEL=label,
               EDGE_PHYSICAL_CORES=str(physical), EDGE_P_CORES=str(p_cores), EDGE_E_CORES=str(e_cores),
               EDGE_ANALYSIS_PYTHON=sys.executable,
               EDGE_REQUIRE_AC="1" if args.require_ac else "0",
               EDGE_MEASURE_LOAD="1",
               EDGE_B1_SPEC=str(spec), EDGE_EXECUTOR_MEMORY=args.worker_memory,
               PYSPARK_PYTHON=sys.executable, SPARK_LOCAL_IP="127.0.0.1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    if args.require_ac:
        env.setdefault("SPARK_DAEMON_MEMORY", "256m")
        env.setdefault("SPARK_DAEMON_JAVA_OPTS", "-XX:ActiveProcessorCount=2")
    env["MPLCONFIGDIR"] = str(args.out / ".matplotlib")
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    if args.mode == "pilot":
        sizes = sorted(args.pilot_runs)
        run_level(args, 1, [("pilot", 1, {"EDGE_PILOT_RUNS": str(size)}) for size in sizes], env)
        subprocess.run([sys.executable, "-m", "spark_jobs.benchmark_spec", "--template",
                        "experiments/B1.json", "--out", str(spec), "--target-s", str(args.target_s),
                        "--pilot", *[str(args.out / f"pilot-{size}-r1/metrics.json") for size in sizes]],
                       env=env, check=True)
    elif args.mode == "full":
        if not spec.is_file():
            parser.error("generate or copy B1-calibrated.json before running the full suite")
        for mode in ("strong", "weak"):
            for executors in levels:
                run_level(args, executors, [(mode, rep, {}) for rep in (1, 2, 3)], env)
        if 8 in levels:
            run_level(args, 8, [("overhead", 1, {})], env)
        from analysis.benchmark_validity import flagged, publish
        rerun_out = args.out / "validation_reruns"
        for (mode, executors), reasons in sorted(flagged(args.out).items()):
            print(f"Rerun {mode} E={executors}: {', '.join(reasons)}", flush=True)
            rerun_args = argparse.Namespace(**vars(args))
            rerun_args.out = rerun_out
            run_level(rerun_args, executors, [(mode, rep, {}) for rep in (1, 2, 3)],
                      dict(env, EDGE_BENCH_DIR=str(rerun_out)))
        publish(args.out)
        subprocess.run([sys.executable, "-m", "analysis.make_mac_scaling", "--bench", str(args.out)],
                       env=env, check=True)
        _serial(args, env, 1)
        publish(args.out)
    elif args.mode == "serial":
        _serial(args, env, args.rep)
    else:
        run_level(args, args.executors, [(args.mode, args.rep, {})], env)
    if args.mode != "full":
        _update_summary(args.out, env)


if __name__ == "__main__":
    main()
