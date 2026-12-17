# DynEdit

## DynEdit: Dynamic Entropy-Guided Sequential Editing for Large Language Models 

### Accepted by NeurIPS 2026

DynEdit is a long-form knowledge editing framework built on the AnyEdit codebase. It adapts the editing schedule and optimization strength to the uncertainty of each target token, helping an editor preserve important facts across extended answers.

![DynEdit overview from Figure 1 of the paper](image/dynedit_overview.png)

## What DynEdit contributes

Long-form targets contain a mixture of predictable language and difficult, information-dense facts. Fixed sliding windows treat those regions uniformly, which can leave important entities, dates, and locations under-optimized. DynEdit uses token entropy from the pre-edit model as a signal for allocating editing effort.

- **Entropy-guided dynamic sliding.** DynEdit uses a larger stride through low-entropy regions and a denser stride through high-entropy regions. This revisits difficult spans more often while retaining the existing editor's parameter update rule.
- **Entropy-guided token weighting.** Within each focus window, the loss gives higher-entropy target tokens stronger weight. A lower-weight suffix objective also considers the remaining target, helping maintain future sequence continuation.
- **Backbone-compatible design.** The repository implements DynEdit variants on MEMIT, UnKE, and AlphaEdit backbones. The MEMIT-based method is named `MEMIT_Dyn`, the UnKE-based variant `unke_Dyn`, and the AlphaEdit-based variant `AlphaEdit_Dyn`.
- **Evaluation across editing settings.** The paper evaluates UnKEBench, CounterFact, MQuAKE, and EditEverything with Llama-3-8B and Qwen-2.5-7B, and reports additional Qwen-3-8B results in the appendix.

The method and results below are from the [DynEdit paper](2610.34768v2.pdf). This project builds on [AnyEdit](https://github.com/jianghoucheng/AnyEdit). The README layout follows the project introductions used by [CoT2Edit](https://github.com/FredJDean/CoT2Edit) and [KGMET](https://github.com/FredJDean/KGMET).

## Main results

Table 1 compares editing performance on UnKEBench, CounterFact, and MQuAKE. The paper uses `DynEdit` for the MEMIT-backed variant and `DynEdit*` for the UnKE-backed variant.

![Table 1. Editing results on UnKEBench, CounterFact, and MQuAKE](image/main_editing_results.png)

On the long-form, diverse-format EditEverything benchmark, DynEdit improves results across math, code, poetry, news, and chemistry for both Qwen-2.5-7B and Llama-3-8B.

![Table 2. Results on diverse-format knowledge editing](image/diverse_format_results.png)

The paper also evaluates general capabilities on MMLU and IFEval after editing.

![Table 3. General capability results](image/general_ability_results.png)

The paper reports up to **+14.0 BLEU** on paraphrase queries in its main benchmark discussion, and up to **+27.03 Rouge-L** on the math portion of EditEverything compared with AnyEdit. Full results, ablations, length analysis, and efficiency measurements are in the paper.

## Repository structure

```text
DynEdit/
├── AlphaEdit_Dyn/       # AlphaEdit-backed DynEdit
├── MEMIT_Dyn/           # MEMIT-backed DynEdit
├── unke_Dyn/            # UnKE-backed DynEdit
├── hparams/             # Model and editor configurations
├── experiments/         # Evaluation entry point
├── dsets/               # Dataset readers
├── util/                # Model tracing, statistics, and shared helpers
├── data/                # Datasets and statistics expected at runtime
├── image/               # Paper figures and result-table crops
└── 2610.34768v2.pdf     # Paper
```

## Environment

The implementation follows the AnyEdit environment and evaluation pipeline. The paper reports experiments on one NVIDIA H20 GPU with 96 GB memory. Use a Python 3.10 or 3.11 environment and a PyTorch 2.x build compatible with the CUDA driver on your machine. Keep the PyTorch/CUDA build supplied by your GPU task image when one is already provided. The repository does not pin a single PyTorch wheel because the appropriate CUDA build depends on the host driver.

Create an environment and install the project dependencies:

```bash
conda create -n dynedit python=3.10 -y
conda activate dynedit

# Retain the CUDA-compatible PyTorch build supplied by your environment.
# If PyTorch is not installed, install a PyTorch 2.x wheel matching your
# NVIDIA driver from https://pytorch.org/get-started/locally/.

python -m pip install \
  transformers==4.57.6 \
  datasets==2.21.0 \
  higher==0.2.1 \
  einops==0.8.1 \
  hydra-core==1.3.2 \
  'numpy>=1.26,<3' \
  'scipy>=1.14,<2' \
  'scikit-learn>=1.5,<2' \
  'matplotlib>=3.8,<4' \
  'spacy>=3.8,<4' \
  'nltk>=3.9,<4' \
  'PyYAML>=6,<7' \
  'tqdm>=4.66,<5' \
  'sentencepiece>=0.2,<1' \
  'protobuf>=4.25,<7'
```

The AnyEdit README lists an older environment (`torch==1.12.1`, `transformers==4.23.1`, and `datasets==1.18.3`). Those pins predate the Qwen-2.5/Qwen-3 model support used in this DynEdit tree. The dependency versions above follow the newer AnyEdit-compatible runtime used for this code. Do not replace a working container PyTorch build with a CUDA wheel that does not match the host driver.

The current source tree imports `anyedit_ablation` and `experiments.counterfact_metrics` from the extended AnyEdit evaluation code. Keep those modules available in the checkout used for evaluation.

Check the runtime before running an edit:

```bash
python - <<'PY'
import torch, transformers, datasets
print('torch:', torch.__version__)
print('torch CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('transformers:', transformers.__version__)
print('datasets:', datasets.__version__)
if not torch.cuda.is_available():
    raise SystemExit('CUDA is not available to PyTorch')
PY
```

## Data and model preparation

The evaluation entry point reads `globals.yml` from the repository root. Create it using the AnyEdit layout:

```yaml
RESULTS_DIR: "results"
DATA_DIR: "data"
STATS_DIR: "data/stats"
KV_DIR: "share/projects/rewriting-knowledge/kvs"
HPARAMS_DIR: "hparams"
REMOTE_ROOT_URL: "https://memit.baulab.info"
```

Place the model, tokenizer, and benchmark data where the task can access them. The model path passed to `--model_name` may be local. The `model_name` value in the selected hparams JSON must still match one of the names handled by the dataset prompt formatting, for example `Qwen2.5-7B-Instruct` or `Llama3-8B-Instruct`.

The repository expects the following data files:

```text
data/
├── alpaca_data.json
├── UnKE/final_data_v3.json       # for --ds_name unke
├── AKEW/CounterFact.json        # for --ds_name cf
├── AKEW/MQuAKE-CF.json          # for --ds_name mquake
├── editevery.json               # for --ds_name editevery
└── stats/                       # cached Wikipedia model statistics
```

Follow the [AnyEdit data preparation instructions](https://github.com/jianghoucheng/AnyEdit#dataset-download-and-preparation) for UnKE and AKEW. `alpaca_data.json` is also read by `experiments/evaluate_uns.py` for auxiliary examples. MEMIT- and AlphaEdit-based configurations use Wikipedia covariance statistics. The first run may download and cache the configured Wikipedia data unless the required statistics cache is already present.

## Run DynEdit

Run commands from the repository root so `globals.yml`, `hparams/`, and `data/` resolve correctly. The algorithm name selects the DynEdit backbone, and its hparams file is loaded from the matching subdirectory.

### MEMIT-backed DynEdit

```bash
python -m experiments.evaluate_uns \
  --alg_name MEMIT_Dyn \
  --model_name /path/to/Qwen2.5-7B-Instruct \
  --hparams_fname Qwen2.5-7B-Instruct.json \
  --ds_name unke \
  --dataset_size_limit 1000 \
  --num_edits 1
```

### UnKE-backed DynEdit

```bash
python -m experiments.evaluate_uns \
  --alg_name unke_Dyn \
  --model_name /path/to/Qwen2.5-7B-Instruct \
  --hparams_fname Qwen2.5-7B-Instruct.json \
  --ds_name unke \
  --dataset_size_limit 1000 \
  --num_edits 1
```

### AlphaEdit-backed DynEdit

```bash
python -m experiments.evaluate_uns \
  --alg_name AlphaEdit_Dyn \
  --model_name /path/to/Qwen2.5-7B-Instruct \
  --hparams_fname Qwen2.5-7B-Instruct.json \
  --ds_name unke \
  --dataset_size_limit 1000 \
  --num_edits 1
```

The supported dataset names are `unke`, `cf`, `mquake`, and `editevery`. Choose the matching JSON file from `hparams/<algorithm>/`. For example, a Qwen-2.5 MEMIT run uses `hparams/MEMIT_Dyn/Qwen2.5-7B-Instruct.json`; a Qwen-3 run uses `Qwen3-8B.json` where provided. Set `--dataset_size_limit` to `None` by omitting it to use the full dataset. The runner writes predictions to `output/` and expects to be launched with a working directory at the repository root.

`experiments/evaluate_uns.py` currently sets `CUDA_VISIBLE_DEVICES` near the top of the file. Change that value to the GPU assigned to your task before launching an experiment. The MEMIT- and UnKE-backed commands above match the DynEdit entry points directly. The AlphaEdit-backed implementation additionally requires the null-space projection tensor generated by the runner and the extended AnyEdit evaluation modules described above.

## Citation

```bibtex
@article{fu2026dynedit,
  title={DynEdit: Dynamic Entropy-Guided Sequential Editing for Large Language Models},
  author={Fu, Jinhu and Bai, Yan and Lou, Yihang and Sun, Li and Wu, Jiahong and Chu, Xiangxiang and Su, Sen},
  journal={arXiv preprint arXiv:2610.34768},
  year={2026}
}
```

## Acknowledgements

DynEdit is built on the [AnyEdit](https://github.com/jianghoucheng/AnyEdit) codebase and evaluation pipeline. We thank the authors of AnyEdit, MEMIT, UnKE, and AlphaEdit for their work and publicly available implementations.
