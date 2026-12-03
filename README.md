# GeneWeaver: Distributed GPU-Accelerated CRISPR Alignment Engine

## Overview

Searching large genomes for unintended off-target CRISPR DNA mutations requires evaluating high volumes of sequence windows against a guide RNA (gRNA) within a mismatch threshold. GeneWeaver uses a staged engineering architecture:

1. **FASTA Ingestion & Encoding:** Streams and encodes `.fasta` / `.fa` / `.fna` sequences into compact `uint8` arrays (`A/C/G/T` mapped to `0..3` and ambiguous/non-ACGT bases such as `N` mapped safely to prevent false matches).
2. **CPU Baseline & Parity Reference:** Provides a deterministic sliding-window baseline aligner for correctness verification and speedup benchmarking.
3. **Shared-Memory CUDA & Dask Distributed Alignment:** Stages target window tiles and gRNA bases in CUDA shared memory (`cuda.shared.array` + `cuda.syncthreads()`) on NVIDIA GPUs (validated on Tesla T4, CC 7.5) and distributes overlap-padded sequence partitions across workers with Dask to target a **3-minute (`180s`) scan SLA**.
4. **Biological Severity Scoring & Multi-Surface UI:** Ranks candidate off-target sites using SpCas9 PAM motif (`NGG` / `NAG`) and 3' seed-region mismatch weighting, exposing results in a Textual terminal UI (`GeneWeaverTUI`) with red-highlighted DNA mismatches, an interactive web workbench (`web/index.html`), and SQLite / JSON telemetry exports.

## System Architecture

GeneWeaver separates genomic ingestion, distributed partition scheduling, shared-memory GPU window alignment, biological risk scoring, and operator interfaces so each stage scales independently toward the **180-second (`3m`) SLA**:

```text
+-------------------------------------------------------------------+
| FASTA Input (.fasta / .fa / .fna) & 20-bp gRNA Probe              |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| parser/fasta_loader.py                                            |
| - Streams FASTA records & maps A/C/G/T -> 0..3, N/ambiguous -> 4 |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| alignment/dask_gpu_aligner.py                                     |
| - Partitions sequence with (grna_len - 1) overlap padding         |
| - Schedules chunks across Dask workers & deduplicates boundaries    |
+-------------------------------------------------------------------+
                 |                                   |
                 v (Parity / Fallback)               v (GPU Execution)
+---------------------------------+  +------------------------------+
| alignment/cpu_baseline.py       |  | alignment/gpu_aligner.py     |
| - Deterministic CPU reference   |  | - @cuda.jit shared memory    |
| - Baseline runtime & parity     |  |   (tile_target + tile_grna)  |
+---------------------------------+  | - Tesla T4 (sm_75) execution |
                 |                   +------------------------------+
                 +-----------------+                 |
                                   v                 v
                 +--------------------------------------------------+
                 | alignment/scoring.py & alignment/fasta_scan.py   |
                 | - Detects NGG / NAG PAM motifs & seed mismatches |
                 | - Computes severity_score & 180s SLA telemetry   |
                 +--------------------------------------------------+
                                   |
                 +-----------------+-----------------+
                 v                                   v
+---------------------------------+  +------------------------------+
| storage/db.py & benchmarks/     |  | ui/tui.py & web/index.html   |
| - SQLite run/hit persistence    |  | - Textual TUI (red mismatch  |
| - benchmark_data.json export    |  |   tiles) & web workbench     |
+---------------------------------+  +------------------------------+
```

### Key Design Decisions
* **Overlap-padded Dask partitioning:** Padding adjacent partitions by `grna_len - 1` bases prevents missed candidate windows across partition boundaries before deduplicating hits by genomic offset.
* **Shared-memory staging on Tesla T4:** Staging contiguous target tiles (`THREADS_PER_BLOCK + MAX_GRNA_LEN`) and gRNA bases in `cuda.shared.array` reduces repeated global VRAM reads during sliding-window mismatch checks.
* **PAM and seed-weighted scoring:** Combines base mismatch count, 3' seed-region mismatch penalties, and downstream PAM motif context (`NGG` vs. `NAG`) to rank off-target cleavage risk.

## Weekly Progress

| Milestone | Focus Area | Key Deliverables & Outcomes |
| :--- | :--- | :--- |
| **Week 1** | FASTA Ingestion & CPU Baseline | Built FASTA sequence loading and `uint8` encoding (`A/C/G/T/N`), implemented the deterministic CPU sliding-window baseline (`alignment/cpu_baseline.py`), and established SQLite run/hit logging (`storage/db.py`). |
| **Week 2** | Numba CUDA Kernel & Web Workbench | Implemented `@cuda.jit` GPU alignment on NVIDIA Tesla T4 (`alignment/gpu_aligner.py`) with CPU parity checks and created the browser workbench (`web/index.html`) for timing comparisons and alignment inspection. |
| **Week 3** | Dask Scaling, Scoring, TUI & Shared Memory | Added Dask overlap partitioning (`alignment/dask_gpu_aligner.py`), PAM/seed severity scoring (`alignment/scoring.py`), end-to-end FASTA scan runner with `180s` SLA tracking (`alignment/fasta_scan.py`), Textual TUI with red mismatch highlighting (`ui/tui.py`), and shared-memory staging in `crispr_align_kernel`. |

## Requirements

- **Python 3.10+** (developed locally in a Windows virtual environment and executed/benchmarked in Google Colab)
- **NumPy** for array operations and `uint8` sequence encoding
- **Dask** for distributed partition scheduling with boundary overlap handling
- **BioPython** (`Bio.SeqIO`) for FASTA sequence parsing and handling
- **Numba** (`numba.cuda`) for shared-memory `@cuda.jit` kernel execution and GPU availability checks
- **Textual / Rich** for the interactive terminal UI (`GeneWeaverTUI`) and formatted telemetry
- **SQLite3** (Python standard library) for persisting benchmark runs, scan telemetry, and off-target hits
- **NVIDIA GPU with CUDA support** (such as an NVIDIA Tesla T4 in Google Colab) for GPU acceleration, with safe CPU / non-GPU fallback when CUDA is unavailable

## Project Structure

```text
GeneWeaver/
├── alignment/
│   ├── cpu_baseline.py         # CPU sliding-window aligner & benchmark execution helper
│   ├── gpu_aligner.py          # Shared-memory @cuda.jit kernel, GPU check & distributed wrapper
│   ├── dask_gpu_aligner.py     # Dask overlap partitioning, boundary deduplication & worker execution
│   ├── scoring.py              # DNA encoding, PAM (NGG/NAG) detection & seed mismatch severity scoring
│   └── fasta_scan.py           # End-to-end FASTA off-target scan runner & 3-minute SLA telemetry
├── benchmarks/                 # Benchmark runners and throughput/latency scripts
├── dashboard/                  # Dashboard helpers and telemetry aggregation
├── data/
│   ├── mock_genome.fasta       # Synthetic FASTA sequence generated for testing
│   └── geneweaver.db           # SQLite database storing benchmark runs & alignment hits
├── parser/
│   ├── __init__.py
│   └── fasta_loader.py         # FASTA loader & uint8 sequence encoder (handles 'N'/ambiguous bases)
├── scheduler/                  # Partitioning & scheduling utilities
├── storage/
│   └── db.py                   # SQLite schema initialization & run/hit persistence helpers
├── tests/                      # pytest unit, parity, pipeline, and TUI test suites
├── ui/
│   ├── __init__.py
│   └── tui.py                  # Textual TUI (GeneWeaverTUI) with red-highlighted base mismatches
├── web/
│   └── index.html              # Interactive browser workbench for FASTA scanning, SLA & hit inspection
├── colab_runner.ipynb          # Google Colab notebook for Tesla T4 CUDA & Dask execution
├── config.py                   # Project configuration constants
├── requirements.txt            # Project dependencies
└── README.md
```

## Running Tests & Workbenches

### Local Unit Tests (`pytest`)
```powershell
$env:PYTHONPATH="."
pytest -v
```

### Interactive Web Workbench
```powershell
python -m http.server 8080 --directory web
```
Open `http://localhost:8080` in your browser to load a `.fasta` file or test slice, inspect 3-minute SLA status, filter off-target sites, and view base-by-base alignments and PAM motifs.

### Google Colab (Tesla T4)
Pull the latest repository changes in Colab (`git -C /content/GeneWeaver pull origin main`) and run `colab_runner.ipynb` or `run_fasta_off_target_scan` with the shared-memory CUDA kernel to verify alignment parity and benchmark scan times against the `180s` SLA.