# Histopathology Transfer-Learning Pipeline (Snakemake + Nextflow + Docker)

This repo re-engineers the pipeline from my 2020 internship project at Omics
Data Automation ([original repo](https://github.com/imxiaow/Deep-Learning-Based-Analysis-on-Histopathology-Images-of-Lung-Cancer):
preprocess digital pathology slides with OpenCV → transfer learning with a
Keras CNN → evaluate with AUC) using the workflow-orchestration, containerization,
and cloud-deployment conventions that 2026 bioinformatics-engineer job postings
now expect, and that weren't part of the original project.

**Same pipeline logic, current tooling:**

| Stage | Original (2020) | This version |
|---|---|---|
| Orchestration | manual, run stage-by-stage | Snakemake DAG (`Snakefile`) + equivalent Nextflow DSL2 (`nextflow/main.nf`) |
| Preprocessing | OpenCV resize/normalize, ad hoc script | `scripts/preprocess.py`, a Snakemake/Nextflow rule/process |
| Model | GoogLeNet-Inception V3 / InceptionResNetV2 transfer learning | Same recipe, parameterized (`scripts/train_transfer_learning.py`) — swap `--backbone` |
| Environment | local Python env | `Dockerfile`, reproducible anywhere |
| Deployment target | local machine | `nextflow.config` includes an `awsbatch` profile stub |

## Two orchestration engines, on purpose
Some postings ask specifically for **Nextflow** (more common in pharma/biotech),
others for **Snakemake** (more common in academic/core-facility settings). This
repo has both, wired to the same underlying `scripts/`, so either keyword match
is backed by real, structured code — not just a resume bullet.

## Honest caveats (read before using this in an interview)
1. **No real slide data.** The original project used a Providence Health
   dataset that isn't publicly redistributable, so `scripts/generate_synthetic_data.py`
   creates small synthetic tiles (random noise, with a faint circle injected
   for the positive class) so this pipeline is runnable and verifiable by
   anyone. Swap in real tiled slides (e.g. via OpenSlide) to point it at
   genuine data.
2. **No pretrained ImageNet weights in the build sandbox.** This pipeline was
   built inside a network-restricted environment that couldn't reach
   `storage.googleapis.com` (where Keras fetches ImageNet weights) or
   `get.nextflow.io` (the Nextflow installer). So:
   - The **Snakemake** version *was* run end-to-end in that sandbox with
     `--weights none`, verified working, and produced `results/evaluation_report.json`
     (chance-level AUC — expected, since it's a tiny synthetic dataset trained
     from random initialization, not a benchmark result).
   - The **Nextflow** version (`nextflow/main.nf`) is written to the same spec
     but was *not* executed in that sandbox, since the Nextflow CLI itself
     couldn't be installed there. Install it anywhere with normal internet
     access (`curl -s https://get.nextflow.io | bash`) and it should run
     against the same scripts without changes.
3. **To reproduce something like the original project's real result** (AUC
   0.5 → 0.74), run with real slide data and `--backbone InceptionResNetV2
   --weights imagenet` on a machine/CI runner with internet access — this
   freezes the pretrained backbone (classic transfer learning) instead of
   training from random initialization.

## Running it
```bash
# Snakemake (verified working in the build environment)
pip install -r requirements.txt
snakemake --cores 1

# Nextflow (same scripts, not yet run — needs an unrestricted environment)
curl -s https://get.nextflow.io | bash
./nextflow run nextflow/main.nf -profile standard

# Docker (either engine, fully reproducible environment)
docker build -t histopath-pipeline .
docker run --rm -v $(pwd)/results:/pipeline/results histopath-pipeline --cores 1
```

## Why this exists
Built to close a specific, named gap: production bioinformatics-engineer
postings in 2026 treat Nextflow/Snakemake + containerization + cloud
deployment as baseline requirements. My hands-on bioinformatics work (OICR,
U of T, Omics Data Automation) predates that tooling by several years. This
repo takes a real pipeline I already built once and rebuilds it with current
conventions, instead of just listing the keywords on a resume.
