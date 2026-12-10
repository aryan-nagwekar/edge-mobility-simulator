# Course Docker environment

Start Docker Desktop, then start the course containers from the existing Compose checkout.

```sh
cd ~/foo/docker-spark
docker compose up -d master worker
docker exec docker-spark_master_1 python3 --version
docker exec docker-spark_master_1 python3 -c 'import numpy; print(numpy.__version__)'
```

The target image is `gettyimages/spark` (linux/amd64), with Spark 2.4.1, Hadoop 3.0.0, Python 3.5 and Java 8. If the image lacks NumPy, install the Tier A requirements in both containers.

```sh
for container in docker-spark_master_1 docker-spark_worker_1; do
  docker exec -i "$container" python3 -m pip install -r /dev/stdin < requirements-tierA.txt
done
```

Run the install commands and `make test-py35` from the project root. The check stages Python sources and Tier A tests in a temporary container directory and removes that directory on exit. The Phase 1 serial simulator runs directly in Python.

The course master UI is at `http://localhost:8090`, worker UI at `http://localhost:8081`, and Spark application UI at `http://localhost:4040`. The master URL inside the containers is `spark://master:7077`. The shared mount is `/tmp/data`.

## Spark correctness sweep

Install NumPy in the master and worker before running `make sweep-docker` from the project. The wrapper stages its files under `/tmp/data/edge/$EDGE_RUN_ID`, sets Spark event logging, wraps the submit in a timeout, and retries one timeout with resume enabled. Run the same command again to verify zero additional rows. Set `EDGE_SPARK_MASTER='local[2]'` and a distinct `EDGE_RUN_ID` to test local Spark scheduling.

The mounted output contains `results/`, `runs_meta/` and `events/`. For maps, place processed files at the relative path specified in the experiment under the mount’s `edge/` directory. The Docker measurements are correctness evidence for a single worker.
