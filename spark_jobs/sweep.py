"""Run an idempotent, partitioned Spark placement sweep on Spark 2.4 or 3.5."""
import argparse
from collections import defaultdict
from functools import partial
import hashlib
import heapq
import json
import os
import subprocess
import time

from edgesim.config import expand_experiment
from edgesim.simulate import run_episode


_STRINGS = ("config_id", "experiment", "topology", "mobility", "trace_split", "strategy",
            "host", "status", "error", "trace_json", "solver", "cap_mode", "sync_mode")
_INTS = ("n_players", "seed", "path_seed", "policy_seed", "T", "cap", "n_migrations",
         "solver_iters", "spark_partition", "max_players_per_edge", "n_aps", "n_edges", "grid_size", "edge_stride")
_FLOATS = ("rho", "beta_dist", "sigma", "gamma", "lambda_load", "total_cost", "cost_per_slot",
           "tx_cost", "mig_cost", "sync_cost", "load_cost", "migrations_per_player",
           "mean_latency_ms", "p95_latency_ms", "solver_time_s", "sim_time_s",
           "overflow_rate", "overflow_players_per_slot")
_FIELDS = _STRINGS + _INTS + _FLOATS


def cache_key(config):
    """Return sortable solver dependencies from one serialized config."""
    strategy = config["strategy"]
    if strategy in ("Never", "Always", "Myopic"):
        return "baseline"
    joint = strategy == "MDP-optimal" and config["n_players"] == 2
    fields = ("topology", "topology_path", "metric", "grid_size", "edge_stride", "mobility",
              "p_stay", "alpha", "rho", "beta_dist", "gamma", "solver")
    if joint:
        fields += ("sigma", "lambda_load", "cap", "cap_mode", "sync_mode", "worlds", "joint_state_limit")
    return json.dumps([joint] + [config.get(key) for key in fields], sort_keys=True)


def partition_configs(configs, count, layout):
    """Group solver keys and distribute batches across partitions."""
    if layout == "grouped":
        ordered = sorted(configs, key=cache_key)
        return [ordered[i * len(ordered) // count:(i + 1) * len(ordered) // count]
                for i in range(count)]
    if layout == "hash":
        buckets = [[] for _ in range(count)]
        for config in sorted(configs, key=cache_key):
            token = "{}:{}".format(cache_key(config), config["seed"])
            bucket = int(hashlib.sha1(token.encode("utf-8")).hexdigest(), 16) % count
            buckets[bucket].append(config)
        return buckets
    by_key = defaultdict(list)
    for config in configs:
        by_key[cache_key(config)].append(config)
    batches = []
    target = max(1, (len(configs) + count * 4 - 1) // (count * 4))
    for key, group in sorted(by_key.items()):
        for start in range(0, len(group), target):
            batch = group[start:start + target]
            first = batch[0]
            solver_weight = 0
            if key.startswith("[true,"):
                solver_weight = 8000
            elif key != "baseline":
                solver_weight = 400
            work = sum(config["T"] * config["n_players"] for config in batch)
            if first.get("solver") == "naive":
                solver_weight *= 20
            batches.append((work + solver_weight, key, batch))
    buckets = [[] for _ in range(count)]
    queue = [(0, index) for index in range(count)]
    heapq.heapify(queue)
    for work, _, batch in sorted(batches, key=lambda item: (-item[0], item[1])):
        current, index = heapq.heappop(queue)
        buckets[index].extend(batch)
        heapq.heappush(queue, (current + work, index))
    return buckets


def run_partition(buckets, data_root=None):
    """Yield schema-compatible tuples with each run's Spark partition ID."""
    from pyspark import TaskContext
    partition = TaskContext.get().partitionId()
    for bucket in buckets:
        for config in bucket:
            result = run_episode(config, data_root=data_root)
            result["spark_partition"] = partition
            trace = result.pop("trace", None)
            if trace is not None:
                result["trace_json"] = json.dumps(trace, separators=(",", ":"))
            converters = ((str, _STRINGS), (int, _INTS), (float, _FLOATS))
            for convert, keys in converters:
                for key in keys:
                    if result.get(key) is not None:
                        result[key] = convert(result[key])
            yield tuple(result.get(key) for key in _FIELDS)


def _schema():
    from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType
    families = ((StringType, _STRINGS), (LongType, _INTS), (DoubleType, _FLOATS))
    return StructType([StructField(name, kind(), True) for kind, names in families for name in names])


def _existing_ids(spark, output):
    sc = spark.sparkContext
    path = sc._jvm.org.apache.hadoop.fs.Path(output)
    if not path.getFileSystem(sc._jsc.hadoopConfiguration()).exists(path):
        return set()
    return set(row.config_id for row in spark.read.parquet(output).select("config_id").toLocalIterator())


def _git_commit():
    value = os.environ.get("EDGE_GIT_COMMIT")
    if value:
        return value
    try:
        return subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode("ascii").strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    """Expand a JSON grid, execute tasks and append partitioned Parquet and run metadata."""
    from pyspark.sql import SparkSession
    entered = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root", default=os.getcwd())
    parser.add_argument("--meta-dir", default="runs_meta")
    parser.add_argument("--partitions", type=int)
    parser.add_argument("--executors", type=int, default=1)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--layout", choices=["grouped", "interleaved", "hash"], default="interleaved")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--started-unix", type=float)
    parser.add_argument("--start-load-1m", type=float)
    args = parser.parse_args(argv)
    partitions = args.partitions or 4 * args.executors * args.cores
    if min(partitions, args.executors, args.cores) < 1:
        parser.error("partitions, executors and cores must be positive")
    with open(args.exp, encoding="utf-8") as stream:
        spec = json.load(stream)
    configs = {config.config_id: config.to_dict() for config in expand_experiment(spec)}
    spark = SparkSession.builder.appName("EC+ " + spec["experiment"]).getOrCreate()
    sc = spark.sparkContext
    try:
        existing = _existing_ids(spark, args.out) if args.resume else set()
        pending = [configs[key] for key in sorted(configs) if key not in existing]
        print("Experiment {}: expanded {}, pending {}, partitions {}, layout {}".format(
            spec["experiment"], len(configs), len(pending), partitions, args.layout), flush=True)
        if pending:
            buckets = partition_configs(pending, partitions, args.layout)
            sc.setJobGroup("edge-placement-sweep", "EC+ episode simulation and Parquet write")
            episodes = sc.parallelize(buckets, numSlices=partitions).mapPartitions(
                partial(run_partition, data_root=os.path.abspath(args.data_root)))
            episodes.setName("edge-placement-episodes")
            frame = spark.createDataFrame(episodes, _schema(), verifySchema=True)
            frame.write.mode("append").partitionBy("experiment", "strategy").parquet(args.out)
        os.makedirs(args.meta_dir, exist_ok=True)
        meta = dict(application_id=sc.applicationId, spark_version=spark.version, master=sc.master,
                    executors=args.executors, cores=args.cores,
                    executor_memory=sc.getConf().get("spark.executor.memory", "default"),
                    expanded=len(configs), written=len(pending), partitions=partitions,
                    layout=args.layout, wall_s=time.time() - (args.started_unix or entered),
                    git_commit=_git_commit(), start_load_1m=args.start_load_1m)
        path = os.path.join(args.meta_dir, sc.applicationId + ".json")
        with open(path + ".tmp", "w", encoding="utf-8") as stream:
            json.dump(meta, stream, indent=2, sort_keys=True)
        os.rename(path + ".tmp", path)
        print(json.dumps(meta, sort_keys=True), flush=True)
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    main()
