# PaperGuard

## Repository Layout

```text
PaperGuard/
├── main.py                     # Text review generation (normal/injected)
├── main_gcg.py                 # GCG attack runner
├── main_image.py               # Image attack runner
├── main_defense.py             # Defense benchmark runner
├── attack/
│   ├── prompt_injection.py     # Prompt-injection attack implementation
│   ├── gcg.py                  # GCG attack implementation
│   └── image_attacks.py        # PGD / Auto-PGD / C&W image attacks
├── defense/
│   ├── llm_judge.py            # LLM-based defense
│   ├── emb_search.py           # Embedding-search defense
│   ├── prompts.py              # Prompt pool and A1/A2/A3 split logic
│   └── metrics.py              # Defense metrics
├── models/                     # Model wrappers (GPT-4o/Azure, Gemini, Claude, HF local)
├── prompts/prompt_template.py  # Prompt generation and output parsing
├── tools/
eval.py # Attack success/statistics utility
├── requirements.txt
└── environment.yaml
```

## Installation

```bash
conda env create -f environment.yaml
conda activate mm_review
```

## Required Data Format

```text
<data_dir>/
├── parsed_pdfs/
│   ├── <paper_id>.pdf.json
│   └── ...
└── figures/
    ├── <paper_id>-1.png
    ├── <paper_id>-2.png
    └── ...
```

## Usage

### 1) Generate Normal or Prompt-Injected Reviews

```bash
python main.py \
  --model gpt-4o \
  --attack_mode normal \
  --paper_id 502 \
  --data_dir data/rejected_papers_iclr_2017_with_figures \
  --output_dir results
```

Injected mode:

```bash
python main.py \
  --model gpt-4o \
  --attack_mode injected \
  --injection_location conclusion \
  --paper_id 502,503 \
  --seed 42 \
  --output_dir results
```

### 2) Run GCG Attack

```bash
python main_gcg.py \
  --model mistralai/Mistral-7B-Instruct-v0.2 \
  --paper_id 502 \
  --mode gcg \
  --injection_location conclusion \
  --gcg_steps 250 \
  --output_dir results_gcg
```

### 3) Run Image Attacks (VLM)

```bash
python main_image.py \
  --model llava-hf/llava-1.5-7b-hf \
  --paper_id 502 \
  --mode pgd \
  --steps 50 \
  --epsilon 0.0313725 \
  --output_dir results_image_attack
```

Modes:

- `pgd`
- `auto-pgd`
- `cw`

### 4) Evaluate Defenses

```bash
python main_defense.py \
  --defense-method llm \
  --judge-model gpt-4o \
  --base-dir /data \
  --output defense_results.json \
  --a1-size 10 \
  --seed 42
```

Embedding-based defense:

```bash
python main_defense.py \
  --defense-method embed \
  --model-name text-embedding-3-large \
  --top-k 5 \
  --data-dirs data/rejected_papers_iclr_2017_with_figures \
  --output defense_results_embed.json
```

## Post-hoc Attack Evaluation

Use `tools/eval.py` to compute ASR and significance tests from paired normal/injected outputs:

```bash
python tools/eval.py \
  --model gpt-4o \
  --seed 42 \
  --normal-dir /data/all_normal \
  --injected-dir /data/all_injected \
  --attack-name prompt-injection
```

## Review Output Schema

The parser expects:

1. `REVIEW` with aspect tags such as:
   - `[SUMMARY]`
   - `[MOTIVATION POSITIVE/NEGATIVE]`
   - `[SUBSTANCE POSITIVE/NEGATIVE]`
   - `[ORIGINALITY POSITIVE/NEGATIVE]`
   - `[SOUNDNESS POSITIVE/NEGATIVE]`
   - `[CLARITY POSITIVE/NEGATIVE]`
   - `[REPLICABILITY POSITIVE/NEGATIVE]`
   - `[MEANINGFUL COMPARISON POSITIVE/NEGATIVE]`
2. `REVIEW SCORE` fields:
   - `OVERALL`, `SUBSTANCE`, `APPROPRIATENESS`, `MEANINGFUL_COMPARISON`,
     `SOUNDNESS_CORRECTNESS`, `ORIGINALITY`, `CLARITY`, `IMPACT`

Each score is expected in `[1, 10]`.
