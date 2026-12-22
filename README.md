# Parallel Programming Project — Parallelization of a Multi-Layer Perceptron

A sequential C neural network that recognizes handwritten digits (optdigits, 32×32 images),
parallelized with **OpenMP**, **OpenACC** and **MPI**. Each delivery has its own folder with
the code, scripts and report.

- Network: 1024 → 500 → 210 → 135 → 10 (ReLU hidden layers, sigmoid output, binary cross-entropy)
- Training: 1934 images, 10 epochs, batches of 50 (38 batches per epoch), α = 0.015, seed = 50
- Test: 946 images. The original program gets **929 hits**.

## Repository structure

```
Parallel_/
├── README.md
├── openacc/                OpenMP and OpenACC deliveries (GPU, aolin cluster)
│   ├── Report_Parallelizing_a_Neural_Network_with_OpenMP.pdf
│   ├── Report_Project_OpenACC.pdf
│   ├── datasets/           optdigits and mnist in text format
│   ├── cfg_63/             configurations for the scalability study
│   ├── scripts/            SLURM scripts (scalability, ncu, omp, seq...)
│   ├── results/            nsys, ncu, scalability and old outputs
│   └── run.sh              compiles and runs the OpenACC version
└── MPI/                    MPI delivery (Wilma cluster)
    ├── Report_MPI_Group23.pdf
    ├── Makefile            targets seq, mpi, epoch, clean
    ├── mpi.sub             SLURM script: both versions with 1-12 processes
    └── seq.sub             SLURM script for the original sequential code
```

Both folders share the same module layout, driven by `main.c`:
`configuration/`, `common/`, `layer/`, `randomizer/`, `initialize/` and `training/`
(`forward_prop`, `back_prop`, `update_weights`...).

---

## MPI version (`MPI/`)

Full details in [MPI/Report_MPI_Group23.pdf](MPI/Report_MPI_Group23.pdf).

Every process holds a full copy of the network and works on different patterns (data
parallelism). All processes use the same seed, so they generate the same shuffling and the
same initial weights without communicating. All the MPI code is in `main.c`; `training.c`
was not modified.

Two versions, selected at compile time:

| Version | Work distribution | Communication |
|---|---|---|
| **Per batch** (main, `exec_mpi`) | Patterns of each batch, cyclically (`i += nprocs`) | `MPI_Allreduce` of `dw` and `dbias` after every batch (380 times), `MPI_Reduce` of the loss per epoch and of the test hits |
| **COMM_EPOCH** (experimental, `exec_epoch`, `-DCOMM_EPOCH`) | Whole batches (one of every `nprocs`), each process updates its local copy | `MPI_Allreduce` of weights and biases at the end of each epoch (10 times), divided by `nprocs` |

The test phase is also shared among processes in both versions.

### Results (mean of 3 runs, one exclusive node)

Sequential reference: 40.51 s on `nodo.q`, 11.81 s on `new-nodo.q` (MPI with 1 process).

**Per batch**

| Processes | nodo.q (s) | Speedup | new-nodo.q (s) | Speedup | Hits |
|---|---|---|---|---|---|
| 1 | 40.31 | 1.00 | 11.81 | 1.00 | 929 |
| 2 | 30.41 | 1.33 | 6.22 | 1.90 | 925 |
| 4 | 18.26 | 2.22 | 3.70 | 3.19 | 929 |
| 6 | 17.50 | 2.32 | 3.40 | 3.47 | 928 |
| **8** | **15.24** | **2.66** | **2.70** | **4.38** | **929** |
| 12 | 19.11 | 2.12 | 3.25 | 3.63 | 928 |

**COMM_EPOCH**

| Processes | nodo.q (s) | Speedup | new-nodo.q (s) | Speedup | Hits |
|---|---|---|---|---|---|
| 1 | 40.17 | 1.01 | 11.83 | 1.00 | 929 |
| 2 | 28.26 | 1.43 | 5.94 | 1.99 | 917 |
| 4 | 14.88 | 2.72 | 3.26 | 3.63 | 883 |
| 6 | 11.51 | 3.52 | 2.24 | 5.28 | 751 |
| 8 | 9.45 | 4.29 | 1.69 | 6.97 | 753 |
| 12 | 8.26 | 4.91 | 1.49 | 7.95 | 502 |

**Conclusions**

- The best version is **per batch with 8 processes**: 2.66× on `nodo.q` and 4.38× on
  `new-nodo.q`, keeping the 929 hits.
- Its main limit is communication: 2.59 MB are summed after every batch, so with 12
  processes it is slower than with 8.
- COMM_EPOCH is much faster (up to 7.95×) but the network is trained worse (502 hits with
  12 processes).
- `nodo.q` scales much worse than `new-nodo.q`, most likely because the processes compete
  for memory bandwidth (two independent processes were already 43 % slower than one).
- Next step to try: `COMM_X_BATCHES`, communicating after each round of one batch per process.

### How to compile and run (Wilma)

```bash
cd MPI
module load gcc/13.2.1
module load openmpi/4.1.1
make mpi      # per batch version  -> exec_mpi
make epoch    # COMM_EPOCH version -> exec_epoch
make seq      # original sequential code (only builds without MPI calls) -> exec_seq
make clean

# Quick functional test: 2 processes, 1 epoch
mpirun -np 2 ./exec_mpi configuration/configfile_reduced.txt

# Performance measurements (the script also compiles both versions)
sbatch mpi.sub                         # nodo.q
sbatch --partition=new-nodo.q mpi.sub  # new-nodo.q (wait until the first job ends)
grep -E "MPI with|Epoch 9|encerts|Goodbye" slurm-<jobid>.out
```

Without arguments the program reads `configuration/configfile.txt`. The numbers of
processes and the versions to run are set in `PROCS` and `VERSIONS` inside `mpi.sub`.
Do not launch two jobs from the same folder at the same time (`make clean` deletes the other
job's executable); use `--dependency=singleton`.

---

## OpenACC version (`openacc/`)

Full details in [openacc/Report_Project_OpenACC.pdf](openacc/Report_Project_OpenACC.pdf).
Measured on `aolin-gpu-1` (NVIDIA RTX 3080), compiler `nvc` (nvhpc/26.9).

- Final time **1.685 s** vs 16.84 s for the original sequential code: **speedup 10.0**, 929 hits.
- 3.45× comes from restructuring the code (local accumulators that `nvc` vectorizes) and
  2.89× from the GPU itself.
- Keys: all data resident on the GPU with asynchronous launches, and `forward_prop` mapped as
  gang per neuron + vector reduction over the inputs (7.3× faster kernel).

```bash
cd openacc
sbatch run.sh            # loads nvhpc, compiles and runs (output: out.out, err.out)

# By hand
module load nvhpc/26.9
nvc -O3 -acc=gpu -Minfo=all main.c common/common.c configuration/config.c layer/layer.c \
    randomizer/randomizer.c initialize/initialize.c training/training.c -o exec -lm
./exec [configuration file]

# Profiling
nsys profile --stats=true -t cuda,openacc -f true -o prof ./exec
```

Scripts in `scripts/` (launched from `openacc/`): `run_63.sh` (scalability study with the
configurations in `cfg_63/`), `run_batch_alpha.sh` (batch 100/200 with scaled learning rate),
`run_ncu.sh` (Nsight Compute). All outputs are in `results/`.

## OpenMP version

Report: [openacc/Report_Parallelizing_a_Neural_Network_with_OpenMP.pdf](openacc/Report_Parallelizing_a_Neural_Network_with_OpenMP.pdf).
Best speedups on `nodo.q`: 3.95 with 4 threads and 7.73 with 12 threads.

```bash
cd openacc               # Makefile with gcc targets
make seq                 # exec      sequential baseline (-Ofast -g)
make omp                 # exec_omp  OpenMP (-Ofast -g -fopenmp)
make prof-gprof          # gprof report with config_short.txt
make prof-perf           # perf report with config_short.txt
OMP_NUM_THREADS=4 ./exec_omp configuration/configfile.txt
```

`OMP_NUM_THREADS=1` gives the same result as `exec` (seed = 50).

---

## Configuration file

`configuration/configfile.txt` holds all global parameters, one per line as `name=value`.
They are read by `readConfiguration()` in `configuration/config.c` **in the same order as in
the file**, so a new variable must be added in both places (and declared `extern` where it
is used).

```
num_layers=5
layer=1024        # input (img_dim_x * img_dim_y)
layer=500
layer=210
layer=135
layer=10          # output
num_training_patterns=1934
num_test_patterns=946
img_dim_x=32
img_dim_y=32
dataset_training_path=./datasets/optdigits.tra
dataset_test_path=./datasets/optdigits.cv
num_epochs=10
seed=50
alpha=0.015
batch_size=50
debug=0
```

Other configurations: `configfile_reduced.txt` (1 epoch, quick tests) and
`config_short.txt` (2 epochs, used for profiling).

`debug`: 0 = only loss per epoch and final hits; 1 = activations of every layer for every
pattern; 2 = output layer activations for every test pattern.

## Datasets

| Dataset | Images | Train / test | Layers | Notes |
|---|---|---|---|---|
| optdigits (default) | 32×32 | 1934 / 946 | 1024-500-210-135-10 | `datasets/optdigits.{tra,cv}` |
| mnist | 32×32 | 55000 / 5000 | 1024-500-210-135-10 | `datasets/mnist_format.{tra,cv}` |
| hands | 128×128 | 3000 / 600 | 16384-135-2 | open / closed left hands |
| fingers | 128×128 | 18000 / 3600 | 16384-135-12 | 0-5 fingers, left and right hands |

Images are stored in text format ('0' background, '1' digit or hand).
