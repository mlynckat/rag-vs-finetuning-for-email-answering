"""Configuration settings for different models, datasets, and training configurations."""

MODEL_CONFIGS = {
    "flan-ul2": {
        "name": "flan-ul2",
        "model_id": "google/flan-ul2",
        "type": "seq2seq",
    },
    "igel": {
        "name": "instruct-igel-001",
        "model_id": "philschmid/instruct-igel-001",
        "type": "causal",
    },
}

DATASET_CONFIGS = {
    "faq": {
        "path": "../data/faq-data-v4/faq-data-v4.csv",
        "benchmark_path": "../outputs/benchmark_openai_instructHF_faq.json",
    },
    "dolly": {
        "path": "../data/translated/databricks-dolly-15k/nllb-200-distilled-1.3B/databricks-dolly-15k.jsonl",
        "max_seq_length": 256,
    },
    "all_data": {
        "path": "../data/out.json.k3.nofaqs.2023-06-08",
        "context_length": 512,
    },
}

TRAINING_CONFIGS = {
    "flan-ul2_faq": {
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "learning_rate": 3e-4,
        "weight_decay": 0.0,
        "lr_scheduler_type": "linear",
        "gradient_checkpointing": True,
        "fp16": False,
        "bf16": True,
        "logging_steps": 1,
        "save_total_limit": 4,
    },
    "flan-ul2_dolly": {
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "learning_rate": 3e-4,
        "weight_decay": 0.0,
        "lr_scheduler_type": "linear",
        "gradient_checkpointing": True,
        "fp16": False,
        "bf16": True,
        "logging_steps": 1,
        "save_total_limit": 4,
    },
    "igel_faq": {
        "per_device_train_batch_size": 2,
        "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-5,
        "weight_decay": 0.1,
        "lr_scheduler_type": "cosine",
        "gradient_checkpointing": True,
        "fp16": False,
        "bf16": False,
        "logging_steps": 1,
        "save_total_limit": 7,
    },
    "igel_all_data": {
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "learning_rate": 5e-5,
        "weight_decay": 0.1,
        "lr_scheduler_type": "cosine",
        "gradient_checkpointing": True,
        "fp16": False,
        "bf16": False,
        "logging_steps": 1,
        "save_total_limit": 5,
    },
}

DEEPSPEED_CONFIGS = {
    ("flan-ul2", "faq"): "deepspeed_config.json",
    ("flan-ul2", "dolly"): "deepspeed_config.json",
    ("igel", "faq"): "deepspeed_config_stage2.json",
    ("igel", "all_data"): "deepspeed_config_igel.json",
}


def get_deepspeed_config_path(model: str, dataset: str) -> str:
    """Get the DeepSpeed config path for a model-dataset combination."""
    return DEEPSPEED_CONFIGS.get((model, dataset))
