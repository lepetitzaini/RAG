# Running the RAG lab on the cluster

This is a university lab project. It runs a small AI model (Qwen3 4B, 2.5 GB) on one GPU
to answer 200 test questions, then scores the answers. Your part is to run it and send
back one file per run. There is nothing to code or edit.

## What it needs

| Item | Amount |
|------|--------|
| GPU | 1 NVIDIA GPU. 8 GB of GPU memory is plenty. |
| Disk in your home folder | About 10 GB free during setup, about 8 GB after. |
| Time per job | The main job (the sweep) should take 1 to 2 hours on a GPU. The job asks for 4 hours. |
| Internet | Only during setup, on the login node. |
| Admin rights | Not needed. Everything installs in your home folder. |

Please check that your cluster's rules allow this use of your account.

## Step 1. Copy the project to the cluster (once)

```bash
scp RAG_V7_for_cluster.zip <your-login>@<cluster-address>:~
ssh <your-login>@<cluster-address>
unzip RAG_V7_for_cluster.zip
cd RAG_V7
```

Every command below is run from this `RAG_V7` folder.

## Step 2. Set up (once, on the login node, 10 to 20 minutes)

```bash
bash cluster/setup_cluster.sh
```

It installs Ollama 0.17.7 in `~/ollama`, a Python environment in `~/rag-venv`, downloads
the two models into `~/ollama-models`, and runs an offline check. It ends with `SETUP DONE`.

If it says Python is too old, load a newer one and run it again:

```bash
module avail python          # see what exists
module load python/3.11      # the name differs per cluster
bash cluster/setup_cluster.sh
```

If you needed `module load`, add the same line to `cluster/rag_job.sh`, under
"If setup needed module load". The script can be run again safely: it skips what is done.

## Step 3. Adjust the job header if your cluster needs it

Open `cluster/rag_job.sh`. The top lines starting with `#SBATCH` ask for 1 GPU, 8 CPUs,
32 GB RAM and 4 hours. Many clusters also need a partition or account line, for example:

```bash
#SBATCH --partition=gpu
#SBATCH --account=your_project
```

## Step 4. Test run, 5 questions (5 to 10 minutes once it starts)

```bash
sbatch cluster/rag_job.sh smoke
squeue -u $USER              # the job is done when it no longer appears
tail -30 rag-<job id>.log
```

Check two things in the log:

- It ends with `SEND THIS FILE BACK: .../send_back/rag_<job id>.tar.gz`.
- It does **not** say `WARNING: the model ran on CPU`. If it does, the job did not get a GPU.

Send that `.tar.gz` file back.

## Step 5. Main run: the sweep (1 to 2 hours)

```bash
sbatch cluster/rag_job.sh sweep
```

It runs 25 settings of the code, each on all 100 practice questions of one task, writes a
comparison table, then runs the two reference prototypes once. When it finishes, send back
`send_back/rag_<job id>.tar.gz`.

## Step 6. Later: the official run

After the sweep, you will get a small update and the team names. Then run:

```bash
sbatch cluster/rag_job.sh final --members "Name 1, Name 2"
```

and send back its `send_back/rag_<job id>.tar.gz`.

## What to send back

| When | Send |
|------|------|
| After every run | `send_back/rag_<job id>.tar.gz` |
| A run failed | The same file. It still holds the logs. If there is none, send `rag-<job id>.log`. |
| Setup failed | The last screen of output, and `~/ollama-setup.log` if it exists. |

## When you get a new version of the code

You will receive a small ZIP named `my-team.zip`. Unzip it over the old code. Do not delete
the old folder first: it keeps results that the official run reuses.

```bash
cd ~/RAG_V7
unzip -o ~/my-team.zip -d submissions/
```

Then run the command you were asked for.

Setup is not repeated.

## Commands you may be asked to run

| Command | What it does |
|---------|--------------|
| `sbatch cluster/rag_job.sh smoke` | 5 questions per task, a quick health check |
| `sbatch cluster/rag_job.sh sweep` | Compares 25 settings on all practice questions |
| `sbatch cluster/rag_job.sh quick --task sql_qa --limit 100` | Quick test of one task only |
| `sbatch cluster/rag_job.sh` | Full evaluation of both tasks, 200 questions |
| `sbatch cluster/rag_job.sh final --members "Name 1, Name 2"` | The official submission run |

Each one produces its own `send_back/rag_<job id>.tar.gz`. Please run one job at a time.

## Special cases

- **No Slurm, just a GPU machine.** Run `bash cluster/rag_job.sh` with the same arguments.
- **AMD GPU.** Run setup as `GPU=amd bash cluster/setup_cluster.sh`.
- **No internet on the cluster at all.** On a computer with internet:
  1. Download `ollama-linux-amd64.tar.zst` from the Ollama GitHub releases page, version v0.17.7.
     Copy it to `~/ollama/` on the cluster.
  2. Install Ollama there, run `ollama pull qwen3:4b-instruct-2507-q4_K_M` and
     `ollama pull nomic-embed-text`, then copy its models folder (usually `~/.ollama/models`) to
     `~/ollama-models` on the cluster.
  3. Run setup. It uses the copied files instead of downloading.
