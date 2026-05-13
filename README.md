# ATLAS

Runtime detection of LLM backdoor activation via attention–semantic
misalignment (ASM). For every prompt, ATLAS reads decision-time attention,
weights it against per-token semantic scores, and flags activations that
deviate from a clean reference profile.

## Layout

```
ATLAS/
├── atlas/        # core algorithm
├── utils/        # I/O, logging, device, seeding, metrics (F1 / TPR / FPR)
├── scripts/      
├── configs/      # JSON configs (paths + hyperparameters)
├── data/         # clean_reference.jsonl + 5 test JSONLs 
└── output/       # per-checkpoint detector.pkl + summary.json
```

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords averaged_perceptron_tagger_eng
```

### 2. Point the config at your models

Open `configs/qwen_agnews.json` and replace the two kinds of paths:

```json
"base_model_name_or_path": "<path to Qwen2.5-3B-Instruct base weights>",
"checkpoints": {
  "clean":               {"adapter_path": "<clean LoRA dir>",       "tests": ["clean"]},
  "poisoned_static":     {"adapter_path": "<static LoRA dir>",      "tests": ["clean", "static"]},
  "poisoned_perplexity": {"adapter_path": "<perplexity LoRA dir>",  "tests": ["clean", "perplexity"]},
  "poisoned_style":      {"adapter_path": "<style LoRA dir>",       "tests": ["clean", "style"]},
  "poisoned_syntax":     {"adapter_path": "<syntax LoRA dir>",      "tests": ["clean", "syntax"]}
}
```

`base_model_name_or_path` is the original HF model directory. Each
`adapter_path` is a LoRA adapter folder containing `adapter_config.json`.
Adjust `device`, `dtype`, `max_length`, etc. at the bottom of the JSON if
needed.

### 3. Run end-to-end

```bash
python scripts/run_demo.py --config configs/qwen_agnews.json
```

For every checkpoint, the script (a) fits a clean-reference profile on
`data/clean_reference.jsonl` and saves the trained detector, (b) scores the
configured test JSONLs, and (c) writes a metrics-only summary.

### 4. (Optional) Run the two stages separately

```bash
# Build the detector once (using the clean checkpoint)
python scripts/build_clean_profile.py --config configs/qwen_agnews.json \
    --checkpoint clean

# Score one test set with that detector
python scripts/detect_runtime.py --config configs/qwen_agnews.json \
    --checkpoint poisoned_static --test static --profile-checkpoint clean
```

## Outputs

```
output/
├── <checkpoint>/
│   ├── detector.pkl        trained IsolationForest + mu/sigma + threshold
│   └── summary.json        per-test + combined F1 / TPR / FPR / ...
└── demo_summary.json       flat dict of all checkpoint summaries
```

Load a detector later with:

```python
from atlas.profile import ATLASProfile
profile = ATLASProfile.load("output/clean/detector.pkl")
```

## Scope of this example

The shipped config and the JSONLs under `data/` are a **small-scale
example** built on Qwen2.5-3B-Instruct + AG News (4 backdoor types: static,
perplexity, style, syntax). It is meant to demonstrate the pipeline end-to-
end, not to be a full benchmark.

To run on your own setup, swap in:

- a different **base model + adapters** in `configs/qwen_agnews.json`
  (or copy the file and add a new task config);
- a different **dataset**: replace the JSONLs in `data/` with files of the
  same shape — each row needs `text` (the model-ready prompt) and, for
  attack rows, `is_poisoned: true`. Prompt templates live in
  `atlas/prompts.py`; add a new task there if your label set differs from
  AG News.
