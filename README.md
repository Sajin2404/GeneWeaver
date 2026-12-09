# GeneWeaver: Distributed GPU-Accelerated CRISPR Alignment Engine

## Overview

Searching large genomes for unintended off-target CRISPR DNA mutations requires evaluating high volumes of sequence windows against a guide RNA (gRNA) within a mismatch threshold. GeneWeaver uses a staged engineering architecture:

1. **FASTA Ingestion & Encoding:** Streams and encodes `.fasta` / `.fa` / `.fna` sequences into compact `uint8` arrays (`A/C/G/T` mapped to `0..3` and ambiguous/non-ACGT bases such as `N` mapped safely to prevent false matches).
2. **CPU Baseline & Parity Reference:** Provides a deterministic sliding-window baseline aligner (`CPUBaselineAlignment`, `run_cpu_benchmark`) for correctness verification and speedup benchmarking.
3. **Shared-Memory CUDA & Dask Distributed Alignment:** Stages target window tiles and gRNA bases in CUDA shared memory (`cuda.shared.array` + `cuda.syncthreads()`) on NVIDIA GPUs (validated on Tesla T4, `sm_75`, CUDA 13.0) and distributes overlap-padded sequence partitions across workers with Dask to target a **3-minute (`180s`) scan SLA**.
4. **Biological Severity Scoring, CLI & Multi-Surface UI:** Ranks candidate off-target sites using SpCas9 PAM motif (`NGG` / `NAG`) and 3' seed-region mismatch weighting, exposes multi-mode execution via `run_app.py` (`off-target`, `benchmark`, `batch-grna`, `inspect`), and renders results in a Textual terminal UI (`GeneWeaverTUI`) with red-highlighted DNA mismatches, an interactive web workbench (`web/index.html`), and SQLite / JSON telemetry exports.

## System Architecture

GeneWeaver separates genomic ingestion, distributed partition scheduling, shared-memory GPU window alignment, biological risk scoring, CLI orchestration, and operator interfaces so each stage scales independently toward the **180-second (`3m`) SLA**:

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
| storage/db.py & benchmarks/     |  | run_app.py, ui/tui.py & web/ |
| - SQLite run/hit persistence    |  | - CLI modes, TUI red-highlight|
| - JSON reports & logs/          |  |   tiles & web workbench      |
+---------------------------------+  +------------------------------+
```

### Key Design Decisions
- **Overlap-padded Dask partitioning:** Padding adjacent partitions by `grna_len - 1` bases prevents missed candidate windows across partition boundaries before deduplicating hits by genomic offset.
- **Shared-memory staging on Tesla T4:** Staging contiguous target tiles (`THREADS_PER_BLOCK + MAX_GRNA_LEN`) and gRNA bases in `cuda.shared.array` reduces repeated global VRAM reads during sliding-window mismatch checks.
- **PAM and seed-weighted scoring:** Combines base mismatch count, 3' seed-region mismatch penalties, and downstream PAM motif context (`NGG` vs. `NAG`) to rank off-target cleavage risk.
- **Defensive report & CLI handling:** `run_app.py` validates inputs, enforces exit codes (`0` success, `1` runtime/SLA error, `2` validation error), writes logs to `logs/geneweaver.log` via `app_core/logging_setup.py`, and `GeneWeaverTUI` uses safe `.get(...)` fallbacks for optional report metadata.

## Weekly Progress

| Week | Focus Area | Detailed Deliverables, Engineering Changes & Outcomes |
| :--- | :--- | :--- |
| **Week 1** | FASTA Ingestion, CPU Baseline & SQLite Storage | Built streaming FASTA sequence loading and `uint8` nucleotide encoding (`A/C/G/T -> 0..3`, ambiguous/non-ACGT bases such as `N` safely handled in `parser/fasta_loader.py`), implemented the deterministic CPU sliding-window baseline (`alignment/cpu_baseline.py`) for correctness verification and speedup benchmarking, and set up SQLite run and hit persistence (`storage/db.py`). |
| **Week 2** | Numba CUDA Alignment Kernel & Web Workbench | Authored `@cuda.jit` GPU alignment routines in `alignment/gpu_aligner.py` targeting NVIDIA Tesla T4 (`sm_75`) GPUs in Google Colab with CPU parity checks and safe non-GPU fallback handling; built the interactive web workbench (`web/index.html`) to test FASTA inputs, inspect off-target hits, monitor timing, and visualize alignment results. |
| **Week 3** | Dask Partitioning, Biological Scoring & TUI | Implemented Dask overlap-padded partitioning (`alignment/dask_gpu_aligner.py`) with `(grna_len - 1)` boundary overlap and hit deduplication across partitions; added biological severity scoring (`alignment/scoring.py`) combining PAM motif detection (`NGG` / `NAG`) and 3' seed-region mismatch weighting wired into end-to-end FASTA scan telemetry (`alignment/fasta_scan.py`) for the **180-second (`3m`) SLA**; built the Textual terminal dashboard (`ui/tui.py`) displaying scan summary metrics and a sortable/filterable off-target hits `DataTable`. |
| **Week 4** | CUDA Shared-Memory Optimization, TUI Hardening, CLI Runner & T4 Validation | Refined `crispr_align_kernel` (`alignment/gpu_aligner.py`) to stage `tile_target` (`SHARED_TILE_LEN = THREADS_PER_BLOCK + MAX_GRNA_LEN`) and `tile_grna` (`MAX_GRNA_LEN`) in `cuda.shared.array`, pad out-of-bounds/halo slots cleanly with `255`, synchronize via `cuda.syncthreads()`, and exit early once `mismatches > max_mismatches`; upgraded `GeneWeaverTUI` (`ui/tui.py`) with `#mutation-inspector` red base mismatch highlighting, sort/filter bindings (`s`, `f`, `r`, `q`), and safe `.get(...)` report fallbacks; added `run_app.py` and `app_core/logging_setup.py` for multi-mode execution (`off-target`, `benchmark`, `batch-grna`, `inspect`), `--backend`, and `--strict-sla`; passed all 5 `pytest` tests and benchmarked 5 Mbp in `5.8995s` (`~847,530 bp/s`, `within_3m_sla: True`) on Tesla T4. |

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
├── app_core/
│   ├── __init__.py
│   └── logging_setup.py        # Centralized console & rotating file logger setup (logs/geneweaver.log)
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
├── run_app.py                  # Unified CLI runner supporting off-target, benchmark, batch-grna & inspect modes
├── colab_runner.ipynb          # Google Colab notebook for Tesla T4 CUDA & Dask execution
├── config.py                   # Project configuration constants
├── requirements.txt            # Project dependencies
└── README.md
```

## Running Tests, CLI Modes & Workbenches

### Local Unit Tests (`pytest`)
```powershell
$env:PYTHONPATH="."
pytest -v
```

### Multi-Mode CLI (`run_app.py`)
- **Off-target scan (with TUI in an interactive TTY or `--no-tui` for JSON summary):**
  ```powershell
  $env:PYTHONPATH="."
  python run_app.py --mode off-target --fasta data/mock_genome.fasta --grna ACGTACGTACGTACGTACGT --max-mismatches 3 --strict-sla --out-json data/last_scan_report.json
  ```
- **Benchmark & CPU-GPU parity check:**
  ```bash
  PYTHONPATH=. python run_app.py --mode benchmark --fasta data/bench_genome.fasta --grna ACGTACGTACGTACGTACGT --parity-check --strict-sla --out-json data/bench_report.json
  ```
- **Batch gRNA screening:**
  ```bash
  PYTHONPATH=. python run_app.py --mode batch-grna --fasta data/bench_genome.fasta --grnas "ACGTACGTACGTACGTACGT,TGCATGCATGCATGCATGCA" --no-tui --out-json data/batch_report.json
  ```
- **FASTA or report inspection:**
  ```bash
  PYTHONPATH=. python run_app.py --mode inspect --fasta data/bench_genome.fasta
  PYTHONPATH=. python run_app.py --mode inspect --report-json data/last_scan_report.json
  ```

### Interactive Web Workbench
```powershell
python -m http.server 8080 --directory web
```
Open `http://localhost:8080` in your browser to load a `.fasta` file or test slice, inspect 3-minute SLA status, filter off-target sites, and view base-by-base alignments and PAM motifs.

### Google Colab Execution Guide (NVIDIA Tesla T4)

Because local Windows development environments may lack an NVIDIA GPU, GeneWeaver uses **Google Colab** (`colab_runner.ipynb`) for `@cuda.jit` shared-memory execution, CPU-vs-GPU parity verification, and **180-second (`3m`) SLA** benchmarking.

#### 1. Enable T4 GPU Runtime & Verify Hardware
1. Open `colab_runner.ipynb` (or a new Colab notebook).
2. Navigate to **Runtime > Change runtime type**, set **Hardware accelerator** to **GPU** (Tesla T4, `sm_75`, 16 GB VRAM), and save.
3. Verify the GPU and Numba CUDA driver visibility:
   ```bash
   !nvidia-smi
   ```
   ```python
   from alignment.gpu_aligner import is_cuda_available
   from numba import cuda

   print("CUDA available:", is_cuda_available())
   if cuda.is_available():
       dev = cuda.get_current_device()
       print("Device:", dev.name, "| Compute capability:", dev.compute_capability)
   ```

#### 2. Clone Repository & Pull Latest Changes
Colab's `/content` workspace is ephemeral and resets when the runtime recycles. Clone on a fresh runtime or pull the latest updates from `main`:
```bash
%cd /content
!git clone https://github.com/Sajin2404/GeneWeaver.git
%cd /content/GeneWeaver
!pip install -q -r requirements.txt
```

On subsequent sessions:
```bash
%cd /content/GeneWeaver
!git pull origin main
```

#### 3. Run Parity Checks & 180s SLA Benchmarks
- **CPU vs. GPU Parity:** Run `!PYTHONPATH=. pytest -v` in Colab to verify identical `(position, mismatches)` hits between `alignment/cpu_baseline.py` and the shared-memory `crispr_align_kernel`.
- **CLI Benchmark & SLA Timing:** Run `run_app.py --mode benchmark --parity-check --strict-sla --no-tui` after warming up the Numba CUDA kernel so initial PTX compilation overhead is separated from steady-state throughput, and verify `elapsed_sec < 180.0`.
- **Reference Benchmark (Tesla T4):** A `5,000,000` bp single-contig scan (`max_mismatches=3`, `1` worker, `1` partition) completed in `5.8995s` (`~847,530 bp/s`, `within_3m_sla: True`).

#### 4. Persist SQLite Telemetry Across Sessions
Because `/content` is cleared when a Colab session disconnects or times out, copy `data/geneweaver.db` and benchmark exports to Google Drive after benchmarking:
```python
from pathlib import Path
import shutil
from google.colab import drive

drive.mount("/content/drive")
out_dir = Path("/content/drive/MyDrive/GeneWeaver_runs")
out_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2("/content/GeneWeaver/data/geneweaver.db", out_dir / "geneweaver.db")
```

> **Note:** Use Google Colab notebooks for CUDA/Dask execution, parity tests, and SLA benchmarking; run `GeneWeaverTUI` (`run_app.py --mode off-target` or `ui/tui.py`) inside a local interactive terminal session where Textual can render the live keyboard-driven dashboard.