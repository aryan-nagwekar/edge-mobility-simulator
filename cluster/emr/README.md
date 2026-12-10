# Amazon EMR fallback

Stage `dist/edgesim.zip`, `spark_jobs/sweep.py` and `experiments/E3.json` under the code prefix, preserving those paths. Replace BUCKET in the steps file, and set remaining AWS variables to resources authorized for this project. The EC2 instance profile must be able to read the project inputs and write output, event logs and metadata. Create the event-log prefix before submission. Choose an EMR 7.x release that provides Spark 3.5 and confirm worker Python has NumPy.

```sh
aws emr create-cluster --name "EC+ placement" --release-label "$EMR_RELEASE" \
  --applications Name=Spark --service-role "$EMR_SERVICE_ROLE" \
  --ec2-attributes "InstanceProfile=$EMR_INSTANCE_PROFILE,SubnetId=$EMR_SUBNET_ID" \
  --instance-groups "InstanceGroupType=MASTER,InstanceType=$EMR_INSTANCE_TYPE,InstanceCount=1" \
    "InstanceGroupType=CORE,InstanceType=$EMR_INSTANCE_TYPE,InstanceCount=8" \
  --log-uri "$EMR_LOG_URI" --steps "file://cluster/emr/steps.json" --auto-terminate
```

The supplied step runs E3. For E5 and the map portion of E6, stage processed map files at the same absolute path on every node and pass that root with `--data-root`. Prepare repeatable B1–B3 allocations separately so the executor count is controlled.

UNVERIFIED: This fallback was prepared from the [AWS Spark step documentation](https://docs.aws.amazon.com/emr/latest/ReleaseGuide/emr-spark-submit-step.html) and has not been launched.
