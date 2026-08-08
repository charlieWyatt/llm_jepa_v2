# Run this one with - `accelerate launch --num_processes=4 your_script.py`
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.dataloaders.dolma_sample_dataloader import DolmaSampleDataloader
from datasets import IterableDataset
from transformers import (
    AutoTokenizer,
    LongformerConfig,
    LongformerForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# Configuration
# Off-Gadi revival (repro/jepa-mlm-probe): resolve the model source from the HF
# Hub (env-overridable via LONGFORMER_MODEL_ID) instead of the Gadi snapshot
# path. Random init is preserved below (LongformerForMaskedLM(config)) — the Hub
# id supplies only the config/vocab, never pretrained weights.
MODEL_OR_PATH = os.environ.get("LONGFORMER_MODEL_ID", "allenai/longformer-base-4096")
# Off-Gadi revival (repro/jepa-mlm-probe): checkpoint/output dirs are now
# env-overridable expanduser defaults (~/checkpoints/<name>) matching the gcp/
# convention, replacing the hardcoded /g/data/oy87/... Gadi paths.
OUTPUT_DIR = os.environ.get(
    "LONGFORMER_MLM_OUTPUT_DIR",
    os.path.expanduser("~/checkpoints/longformer_mlm_ckpts"),
)
FINAL_MODEL_DIR = os.environ.get(
    "LONGFORMER_MLM_FINAL_DIR",
    os.path.expanduser("~/checkpoints/longformer_mlm_final"),
)
CHECKPOINT_DIR = os.environ.get(
    "LONGFORMER_MLM_CHECKPOINT_DIR",
    os.path.expanduser("~/checkpoints/longformer"),
)
# Off-Gadi revival (repro/jepa-mlm-probe): run to PARITY with the JEPA run's 390k
# steps (was an effectively-unbounded sentinel); override with LONGFORMER_MLM_MAX_STEPS.
MAX_STEPS = int(os.environ.get("LONGFORMER_MLM_MAX_STEPS", 390000))
NUM_EPOCHS = 1
BLOCK_SIZE = 4096

# Off-Gadi revival (repro/jepa-mlm-probe): only force offline loading when the
# resolved source is an on-disk snapshot; a Hub id resolves online.
_LOCAL_ONLY = Path(MODEL_OR_PATH).exists()

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_OR_PATH, use_fast=True, local_files_only=_LOCAL_ONLY)

# Load config but initialize model with RANDOM weights
config = LongformerConfig.from_pretrained(MODEL_OR_PATH, local_files_only=_LOCAL_ONLY)
model = LongformerForMaskedLM(config)  # Random initialization!

print(f"✓ Model initialized with RANDOM weights: {model.num_parameters():,} parameters")

# Data pipeline
def data_generator():
    class IdentityPatcher:
        def create_patches(self, text):
            return text
    
    dataloader = DolmaSampleDataloader(
        patcher=IdentityPatcher(),
        batch_size=1000,
        streaming=True
    )
    
    for batch in dataloader:
        for text in batch:
            yield {"text": text}

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=BLOCK_SIZE,
        padding="max_length",
    )

raw_dataset = IterableDataset.from_generator(data_generator)
tokenized_dataset = raw_dataset.map(tokenize_function, batched=True, remove_columns=["text"])

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)

# Training arguments for 4 GPUs
args = TrainingArguments(
    output_dir=CHECKPOINT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    # Off-Gadi revival (repro/jepa-mlm-probe): kept as-built at 5e-5 per the reconstruction; differs from JEPA's 5e-4.
    learning_rate=5e-5,
    warmup_steps=500,
    logging_steps=50,
    save_steps=3000,
    save_total_limit=1,
    max_steps=MAX_STEPS,
    num_train_epochs=NUM_EPOCHS,
    bf16=True,
    dataloader_num_workers=4,
    ddp_find_unused_parameters=True,
    remove_unused_columns=False,
    # Off-Gadi revival (repro/jepa-mlm-probe): was "tensorboard" (not installed
    # on the VM image); switched to wandb for dashboard parity with the JEPA
    # run. Logging backend only - training/results unaffected.
    report_to="wandb"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

trainer.train()
trainer.save_model(FINAL_MODEL_DIR)