Orthogonal school competition
=============================

This is the evaluation harness for the 2026/27 competition of the
[Orthogonal school](https://www.elicsir.it/en/orthogonal-school), focusing
on *filtered* approximate k-nearest neighbors search. The full rules (in
Italian) are in [`guidelines/2627/progetto.typ`](guidelines/2627/progetto.typ).


The problem
-----------

Every point of a dataset carries a (possibly empty) set of integer *labels*.
A query is a vector together with a *filter* made of one or two labels, with
AND semantics: a point satisfies the filter if it has all of its labels.
The answer to a query is the set of the k = 100 points closest to the query
vector in Euclidean distance, *among the points that satisfy the filter*.
Returning a point that does not satisfy the filter counts as an error.

Filter selectivities range from about 0.01% to 50% of the dataset, so a good
solution adapts its strategy to each query.


Dataset format
--------------

Datasets are HDF5 files laid out as follows:

```
/train                  (float32, shape = [N, D])       # the points
/train_labels/indptr    (int64,   shape = [N + 1])      # point labels (CSR)
/train_labels/indices   (int32,   shape = [nnz_train])
/test                   (float32, shape = [n_queries, D])  # query vectors
/test_filters/indptr    (int64,   shape = [n_queries + 1]) # query filters (CSR)
/test_filters/indices   (int32,   shape = [nnz_test])
/neighbors              (int64,   shape = [n_queries, K])  # filtered ground truth ids
/distances              (float32, shape = [n_queries, K])  # ... and distances
```

The labels of point `i` are `indices[indptr[i]:indptr[i+1]]`, and likewise for
the filter of query `j`; both are sorted and without repetitions.


Submission format
-----------------

A submission consists of a docker image that extends the
[base image](Dockerfile) of the competition. Such image should contain two
files:

- `/app/algorithm.py`: a python module defining an `Algorithm` class with
  three methods:
    - `fit(train, train_labels, **index_params)` builds the index. `train` is
      a float32 array of shape `[N, D]`; `train_labels` is a boolean
      `scipy.sparse.csr_matrix` of shape `[N, L]`, where `train_labels[i, l]`
      is true iff point `i` has label `l`;
    - `query(query, filter, k, **query_params)` answers a single query.
      `query` is a float32 vector of shape `[D]` and `filter` an int32 array
      with the one or two labels of the filter. It must return exactly `k`
      ids of points satisfying the filter, in any order;
    - `get_n_distances()` returns the number of distances computed since the
      instantiation of the algorithm.
- `/app/scenarios.yaml`: a configuration file that specifies the parameters of
  the algorithm for each execution scenario and, possibly, dataset.

The `template` directory gives a customizable template for the submissions.
In particular, [`algorithm.py`](template/algorithm.py) (a simple exact
pre-filtering implementation) and [`scenarios.yaml`](template/scenarios.yaml)
are of direct interest. The [`Dockerfile`](template/Dockerfile) gives an
example to build the submission image.

The base image provides `numpy`, `scipy`, `h5py` and `pyyaml`, and contains
the [`harness.py`](harness.py) script that loads the data, builds the index,
runs the queries and measures times. Submissions must not override it.

Libraries implementing complete nearest neighbor search approaches (filtered
or not), such as `faiss`, `hnswlib`, `usearch` or `DiskANN`, are not allowed.
Linear algebra and general-purpose data structure libraries (e.g. compressed
bitmaps) are fine.


Reference baseline
------------------

[`competitors/faiss-ivf-filter`](competitors/faiss-ivf-filter) is an organizer
baseline, a port of the FAISS baseline of the NeurIPS'23 Big-ANN filter track.
For each query it computes exactly how many points satisfy the filter: below a
threshold it scans them exhaustively, otherwise it searches an IVF index
restricted to the matching points, probing more lists for more selective
filters. Since it uses `faiss` it would not be an admissible submission;
when run under the team name `faiss-ivf-filter-baseline` (as in the configs)
it is excluded from the leaderboards.

Note that `competitors/` is in `.gitignore`: files of the baseline must be
added with `git add -f`.

To build the base image, the template and the baseline:

```
just build-all-containers
```


Running the competition
-----------------------

Assuming datasets are in the `datasets` directory, for a team `team` with a
docker image `team-image` we can run the benchmark with the following command:

```
python evaluator.py evaluate --team team --image team-image \
                             --dataset datasets/data-file.hdf5
```

The evaluator:
  1. Extracts scenarios.yaml from the image (without running it) to discover
     scenario names.
  2. Spawns one fresh container per scenario, passing SCENARIO_NAME so the
     harness runs exactly that configuration.
  3. While the container runs, polls Docker's memory stats in a background
     thread to record the true peak RSS (cgroup-based, includes all C heap).
  4. Reads the flat results.hdf5 written by the harness and computes metrics.
     A returned id counts towards recall only if it satisfies the query
     filter, is a valid point id, and is not repeated in the answer.
  5. Stores one DB row per scenario.

To evaluate several teams on several datasets, list them in a TOML config
(see [`config.toml`](config.toml)) and run

```
python evaluator.py run --config config.toml
```

The leaderboards are printed with

```
python evaluator.py leaderboard --db results.db
```


Running on AWS
--------------

By default the containers run on the local Docker daemon. To instead run them on
an EC2 instance of a chosen type, add a `[runner]` block to the config (see the
commented example in `config.toml`) and run with the config-driven command:

```
python evaluator.py run --config config.toml --backend aws
```

With the AWS backend the evaluator provisions **one** EC2 instance of the
configured `instance_type`, runs every (team × dataset × scenario) container on
it, and terminates it when finished. Specifically it:
  1. launches the instance (boto3) with an existing key pair and security group;
  2. downloads the config's datasets onto the host over HTTP from
     `datasets_base_url` (default: the organizer's self-hosted directory);
  3. ships each locally-built competitor image to the host with `docker save` /
     `docker load` over SSH;
  4. runs the containers on the remote daemon (reached via an SSH-forwarded
     Docker socket) and copies each `results.hdf5` back — the measurement logic
     is identical to the local backend, so numbers are comparable;
  5. terminates the instance (set `terminate_after = false` to keep it).

Prerequisites: valid AWS credentials in the environment (e.g. `AWS_PROFILE`), an
existing EC2 **key pair** whose private key is at `key_path`, a **security group**
allowing inbound SSH from wherever you run the evaluator, and an Ubuntu **AMI**
(Docker is installed by user-data if absent). The `--backend` flag
overrides whatever the config specifies.

See [`AWS.md`](AWS.md) for which instance type and AMI to pick — in particular
for GPU runs, where the default user-data does *not* install NVIDIA drivers —
and for how peak RAM and VRAM are measured on the instance.

### Setting up an AWS profile

The runner authenticates through `boto3`, which reads a named **profile** from
`~/.aws/credentials` and `~/.aws/config`. To create one:

1. In the AWS console, go to **IAM → Users → your user → Security credentials →
   Create access key**, choose the *Command Line Interface (CLI)* use case, and
   copy the **Access Key ID** and **Secret Access Key** (the secret is shown
   once). The identity needs EC2 permissions — `AmazonEC2FullAccess` is the
   simplest managed policy for testing.

2. Add the keys to `~/.aws/credentials`:

   ```ini
   [orthogonal]
   aws_access_key_id = AKIA...
   aws_secret_access_key = ...
   ```

   and the default region to `~/.aws/config`:

   ```ini
   [profile orthogonal]
   region = eu-west-1
   ```

   (Or run `aws configure --profile orthogonal` if you have the AWS CLI — it
   writes the same two files. The CLI is not required; `boto3` reads the files
   directly.)

3. Select the profile before running the evaluator:

   ```fish
   set -x AWS_PROFILE orthogonal        # fish
   # export AWS_PROFILE=orthogonal      # bash/zsh
   ```

4. Verify it authenticates:

   ```
   python -c "import boto3; print(boto3.Session().client('sts').get_caller_identity()['Arn'])"
   ```

   An `arn:aws:iam::...` line means the runner can reach AWS. If your
   organization uses **AWS SSO / Identity Center** instead of IAM access keys,
   configure the profile with `aws sso login` and set `AWS_PROFILE` the same way.


Championships
-------------

Each dataset is a race of the tournament. In each race the first seven teams
of every championship get 10, 8, 6, 4, 3, 2 and 1 points respectively; points
are summed over all datasets. Submissions are ranked in the following
championships:

- _Sherlock Holmes_: the fastest approach achieving average recall at least
  0.95 wins;
- _Marie Kondo_: the fastest approach at building the index, in a
  configuration that achieves average recall at least 0.95;
- _No one left behind_ (_Saving Private Ryan_): the fastest approach such that
  at least 950 queries out of 1000 have recall at least 0.9.

A team failing the recall criterion of a championship on a dataset gets no
points for that dataset in that championship.


Scenarios
---------

The submissions will be run in different scenarios, each in its own
container so that peak memory is measured independently:

- `high_recall`: submissions should aim for an average recall of at least
  0.95. This scenario is used for the _Sherlock Holmes_ and _Marie Kondo_
  prizes;
- `tail`: submissions should aim for at least 95% of queries with recall at
  least 0.9. This scenario determines the _No one left behind_ prize.

Every scenario must have a `default` block in `scenarios.yaml`; blocks named
after a dataset (the HDF5 file name without extension) override it.
