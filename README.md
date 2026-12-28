# TransformerLM

TransformerLM implements GPT-style decoder-only Transformers in PyTorch and evaluates them on WikiText-2. The project compares a deep, narrow model with a shallower, wider model and records a cosine learning-rate continuation of the wider model. Each row below describes one archived run. The architecture comparison changes several settings together, and the cosine phase adds training updates.

[Technical report](report/transformerlm_report.pdf) · [Research notebook](transformer_research.ipynb) · [Results and training traces](report/experimental_results.csv) · [Figures](report/figures)

## Archived test checkpoints

| Experiment | Blocks | Width | Context | Batch | Trainable parameters | Best val. loss | Best val. PPL | Test loss | Test PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT v1 | 24 | 128 | 128 | 48 | 11,195,776 | 4.9692 | 143.91 | 5.0320 | 153.24 |
| GPT v2, constant LR | 12 | 256 | 256 | 16 | 22,396,672 | 5.0247 | 152.13 | 5.1054 | 164.90 |
| GPT v2, cosine continuation | 12 | 256 | 256 | 16 | 22,396,672 | 4.9564 | 142.09 | 5.0471 | 155.57 |

Each model has four attention heads, a tied token embedding and vocabulary projection, dropout of 0.1, and its own context length. The test scorer sums token-level cross-entropy over non-overlapping input windows, including the final partial window, and scores the same 284,613 shifted targets for each model. The context resets at different positions for v1 and v2. The validation metrics were sampled during training and selected the best checkpoints. The report documents the numerical and protocol limitations.

## GPT v1 historical evidence

Historical runs A and B (batch 48), the recovered cosine console excerpt, and the original notebook continuation each use source-specific step labels. The link between their checkpoints is unknown. At its step 3,000, run B reported training loss **3.9793** and validation loss **5.0288**. The notebook continuation reported training loss **3.8166** and validation loss **5.0008** at its own label 3,000.

Run B reported validation loss **4.9738** and perplexity **144.58** at step 9,300. The test-scored v1 checkpoint retains **4.9692** and **143.91** from the original notebook and checkpoint metadata at notebook label 7,300. The full historical minimum is unknown. One cosine observation carries console label 2,000 and researcher-reported global label 27,000. The CSV preserves both source reports and the other global labels are unverified against the console. See the [change log](report/CHANGELOG.md) for coverage and provenance.

## Environment and data

The reference verification environment used Python 3.14.10, PyTorch 2.14.1, Hugging Face Datasets 5.2.0, and tiktoken 0.14.0. Install a PyTorch build suitable for your platform and CUDA driver if you intend to train. A CUDA GPU with BF16 support is required by the notebook's training code. The original project used an RTX 4060 Laptop GPU with 8 GB of VRAM. Runs can take several hours depending on hardware, batch size, and evaluation cadence. Exact training times and peak VRAM were not systematically measured.

From the project directory, create and activate a Python environment, then launch the notebook.

```bash
python -m pip install "torch==2.14.1" "datasets==5.2.0" "tiktoken==0.14.0" \
  "ipykernel==7.4.0" jupyterlab
python -m jupyterlab
```

The notebook downloads `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`, pinned to revision `b08601e04326c79dfdd32d625aee71d232d685c3`. It joins rows within each split with newlines and tokenizes using tiktoken's GPT-2 BPE vocabulary of 50,257 tokens. The expected train, validation, and test lengths are 2,403,644, 248,461, and 284,614.

## Train and evaluate with local checkpoints

Model checkpoints are excluded from the public repository. On a fresh checkout, set `RUN_EVALUATION = False` in the settings cell before using **Run All**. For reading the notebook and inspecting the archived results, leave `TRAIN_EXPERIMENT = None`.

### GPT v2 from random initialization

1. Set `TRAIN_EXPERIMENT = "v2_constant"` and run the notebook. The reconstructed run uses 25,001 AdamW updates at `1e-4`. Its per-run folder under `reruns/` contains `gpt2_best.pt`, `gpt2_latest.pt`, and the new log.
2. Set `TRAIN_EXPERIMENT = "v2_cosine"`. In the experiment configuration cell, set `V2_COSINE_START_CHECKPOINT` to the `gpt2_latest.pt` produced in step 1. Run the notebook again. This continues the restored model and optimizer for **5,000** updates, decaying the learning rate from `1e-4` to `1e-5`.
3. Evaluate the generated **best** checkpoint from each run using the example below. The constant-LR **latest** checkpoint is the continuation input. The winner by sampled validation loss is the **best** checkpoint used for scoring.

The historical seed and original constant-LR training loop are unavailable. A fresh run follows the documented reconstruction and yields its own results.

### GPT v1 from random initialization

The archived GPT v1 run can only be evaluated from its original weights. Its earlier training schedule and the two inputs to its documented continuation are unavailable. The recipe below starts a new v1 run with the recorded architecture, batch size, optimizer, and cosine schedule shape. Its 5,000-update budget describes this new run and does not reconstruct the earlier v1 phases. Run the notebook with both training and evaluation disabled, confirm that `DEVICE` is a supported CUDA device, then run this in a new cell.

```python
seed_everything(SEED)
streams = tokenize_splits(["train", "validation"])
model = GPT(GPT_V1).to(DEVICE)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=0.1, betas=(0.9, 0.95)
)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_lr_multiplier)
batch_size = EXPERIMENTS["v1_continuation"].batch_size

RERUN_ROOT.mkdir(parents=True, exist_ok=True)
run_dir = Path(mkdtemp(prefix="v1-fresh-", dir=RERUN_ROOT))
best_val_loss = math.inf
for update in range(1, COSINE_STEPS + 1):
    batch = sample_batch(streams["train"], batch_size, GPT_V1.context_length, DEVICE)
    train_step(model, batch, optimizer)
    scheduler.step()
    if update % VALIDATION_INTERVAL == 0:
        estimates = estimate_losses(model, streams, batch_size, DEVICE)
        val_loss = estimates["validation"]
        print(update, estimates)
        checkpoint = {
            "step": update,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_loss": val_loss,
        }
        save_checkpoint(checkpoint, run_dir / "gpt_latest.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(checkpoint, run_dir / "gpt_best.pt")
print(run_dir)
```

### Score a newly trained checkpoint

After running the notebook's definitions, set the path and configuration for each checkpoint you want to score. Scoring can run on CPU. Keep the notebook's archived-evaluation flag disabled when using this cell.

```python
config = GPT_V2  # Use GPT_V1 for a v1 checkpoint.
path = Path("reruns/YOUR_RUN_DIRECTORY/gpt2_best.pt")
state = read_checkpoint(path)
model = GPT(config)
model.load_state_dict(state["model_state_dict"], strict=True)
model.to(DEVICE).eval()
test_tokens = tokenize_splits(["test"])["test"]
loss, perplexity, targets = evaluate_test(model, test_tokens)
print(f"Loss {loss:.4f}, perplexity {perplexity:.2f}, targets {targets:,}")
```

## Source materials and rebuilding the report

- [Research notebook](transformer_research.ipynb) contains the implementation and guarded rerun paths.
- [Original notebook](transformer.ipynb) preserves the v1 continuation output and original test metrics. Use its saved outputs when regenerating figures. Its original training cells can overwrite local artifacts.
- [Fixed-rate log](checkpoints_v2/training_log.txt) and [cosine log](checkpoints_v2_cosine/training_log.txt) record the available v2 measurements.
- [Consolidated CSV](report/experimental_results.csv) contains three `archived_best_summary` rows, 353 `training_log` rows, and 54 `recovered_observation` rows. The [recovered source CSV](report/recovered_gpt_v1.csv) retains the source digits and provenance. The log rows preserve rounded source values and repeated step labels. Empty fields denote values absent from the source or inapplicable to the row.
- [LaTeX source](report/transformerlm_report.tex), [BibTeX references](report/references.bib), and eight vector [figures](report/figures) comprise the editable report.

Regenerate the figures and the CSV from the original notebook's saved output and the two text logs, plus the recovered v1 CSV. Checkpoint binaries are unnecessary for this step.

```bash
python -m pip install matplotlib numpy
python report/build_figures.py
```

To typeset the editable source with a local LaTeX distribution, enter the report directory and run

```bash
latexmk -pdf transformerlm_report.tex
```

The delivered PDF was rendered from the same source content in an offline environment. LaTeX can produce different pagination.
