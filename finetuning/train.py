import json
import os
from pathlib import Path
from typing import Optional

import click
import datasets
import pandas as pd
import torch
from torch.utils.data import random_split
from datasets import load_from_disk, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

from configs import (
    MODEL_CONFIGS,
    DATASET_CONFIGS,
    TRAINING_CONFIGS,
    get_deepspeed_config_path,
)


@click.group()
def cli():
    """Training script for all models and datasets."""
    pass


def prepare_faq_for_flan(
    model_id: str,
    dataset_path: str,
    output_path: str,
    benchmark_path: Optional[str] = None,
):
    """Prepare FAQ data for FLAN models."""
    prompt_template = """You are an AI assistant for answering bank-related questions from the bank's customers.
You are given the context and a question from the customer. Answer the question using the information found in the context.
If you don't know the answer, just say "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden" Don't try to make up an answer. The answer has to be in German. 
Question: {question}
=========
Context: {context}
=========
Answer: """

    df = pd.read_csv(dataset_path, encoding="utf-8", delimiter=";")
    df_test = pd.read_csv("../data/test_questions.csv", encoding="utf-8", delimiter=";")

    if benchmark_path and os.path.exists(benchmark_path):
        with open(benchmark_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        for query in data["queries"]:
            context = "\n ".join(df["Answer"][df["Question"].isin(query["source_questions"])].tolist())
            df.loc[df["Question"] == query["query_text"], "context"] = context
            if not query["found_answer"]:
                df.loc[df["Question"] == query["query_text"], "Answer"] = "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden"

    df = df[["Question", "Answer", "context"]]
    df_train = df[df["Question"].isin(df_test["Question"]) == False]
    df_eval = df[df["Question"].isin(df_test["Question"]) == True]
    train = datasets.Dataset.from_pandas(df_train, preserve_index=False)
    eval_ds = datasets.Dataset.from_pandas(df_eval, preserve_index=False)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    def preprocess_function(sample):
        inputs = prompt_template.format(context=sample["context"], question=sample["Question"])
        model_inputs = tokenizer(inputs, max_length=2048, truncation=True, padding="max_length")
        labels = tokenizer(text_target=sample["Answer"], max_length=2048, truncation=True, padding="max_length")
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train.map(preprocess_function, remove_columns=list(train.features))
    tokenized_eval = eval_ds.map(preprocess_function, remove_columns=list(eval_ds.features))

    tokenized_train.save_to_disk(os.path.join(output_path, "train"))
    tokenized_eval.save_to_disk(os.path.join(output_path, "eval"))


def prepare_faq_for_igel(
    model_id: str,
    dataset_path: str,
    output_path: str,
    benchmark_path: Optional[str] = None,
):
    """Prepare FAQ data for IGEL models."""
    prompt_template = """Unten finden Sie eine Frage von einem Kunden, die der Bank gestellt wurde, gepaart mit dem Kontext, wo man die Antwort auf die Frage findet. Schreiben Sie eine Antwort, die die Frage auf der Grundlage des Kontexts angemessen beantwortet.
            ### Frage:
            {question}

            ### Kontext:
            {context}

            ### Antwort: 
            """

    df = pd.read_csv(dataset_path, encoding="utf-8", delimiter=";")
    df_test = pd.read_csv("../data/test_questions.csv", encoding="utf-8", delimiter=";")

    if benchmark_path and os.path.exists(benchmark_path):
        with open(benchmark_path, "r", encoding="utf-8") as file:
            data = json.load(file)
        for query in data["queries"]:
            context = "\n ".join(df["Answer"][df["Question"].isin(query["source_questions"])].tolist())
            df.loc[df["Question"] == query["query_text"], "context"] = context

    df = df[["Question", "Answer", "context"]]
    df_train = df[df["Question"].isin(df_test["Question"]) == False]
    df_eval = df[df["Question"].isin(df_test["Question"]) == True]
    train = datasets.Dataset.from_pandas(df_train, preserve_index=False)
    eval_ds = datasets.Dataset.from_pandas(df_eval, preserve_index=False)

    tokenizer = AutoTokenizer.from_pretrained(model_id, model_max_length=2048)
    train = train.filter(
        lambda example: len(tokenizer(example["context"] + example["Answer"], max_length=2048, truncation=True,
        return_overflowing_tokens=True, return_length=True)["length"]) == 1
    )
    eval_ds = eval_ds.filter(
        lambda example: len(tokenizer(example["context"] + example["Answer"], max_length=2048, truncation=True,
        return_overflowing_tokens=True, return_length=True)["length"]) == 1
    )

    def preprocess_function(sample):
        inputs = prompt_template.format(context=sample["context"], question=sample["Question"])
        len_inputs = len(tokenizer(inputs, max_length=tokenizer.model_max_length, truncation=True)["input_ids"])
        inputs_and_response = inputs + sample["Answer"]
        model_inputs = tokenizer(inputs, max_length=tokenizer.model_max_length, truncation=True, padding="max_length")
        model_inputs_full = tokenizer(inputs_and_response, max_length=tokenizer.model_max_length, truncation=True, padding="max_length")

        labels = model_inputs_full["input_ids"].copy()
        labels = [x if i >= len_inputs else -1 for i, x in enumerate(labels)]
        model_inputs_full["labels"] = labels
        return {"input_ids": model_inputs_full["input_ids"], "labels": model_inputs_full["labels"]}

    tokenizer.pad_token = tokenizer.eos_token
    tokenized_train = train.map(preprocess_function, remove_columns=list(train.features))
    tokenized_eval = eval_ds.map(preprocess_function, remove_columns=list(eval_ds.features))

    tokenized_train.save_to_disk(os.path.join(output_path, "train"))
    tokenized_eval.save_to_disk(os.path.join(output_path, "eval"))


def prepare_dolly_for_flan(model_id: str, dataset_path: str, output_path: str, max_seq_length: int = 256):
    """Prepare Dolly dataset for FLAN models."""


    with open(dataset_path, "r", encoding="utf-8") as file:
        data = file.readlines()
        data = [json.loads(line) for line in data]
    df = pd.DataFrame(data)[["instruction", "context", "response", "category"]]
    df = df[df["category"].isin(['closed_qa', 'information_extraction', 'summarization'])]
    df = df.drop(columns=["category"])
    df = df.rename(columns={"context": "input", "response": "output"})

    dataset = Dataset.from_pandas(df)
    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(
        dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42)
    )

    def generate_prompt(example):
        if example["input"]:
            return (
                "Below is an instruction that describes a task, paired with an input that provides further context. "
                "Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:"
            )
        return (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{example['instruction']}\n\n### Response:"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    IGNORE_INDEX = -1

    def prepare_sample(example):
        full_prompt = generate_prompt(example)
        full_prompt_and_response = full_prompt + example["output"]
        encoded_full_prompt = tokenizer(full_prompt, max_length=max_seq_length)
        encoded_full_prompt_and_response = tokenizer(full_prompt_and_response, max_length=max_seq_length)
        labels = encoded_full_prompt_and_response['input_ids'].copy()
        labels[: len(encoded_full_prompt)] = IGNORE_INDEX
        return {
            **example,
            "input_ids": encoded_full_prompt_and_response,
            "input_ids_no_response": encoded_full_prompt,
            "labels": labels,
        }

    train_dataset = [prepare_sample(sample) for sample in train_dataset]
    test_dataset = [prepare_sample(sample) for sample in test_dataset]

    train_ds = Dataset.from_list(train_dataset)
    test_ds = Dataset.from_list(test_dataset)

    train_ds.save_to_disk(os.path.join(output_path, "train"))
    test_ds.save_to_disk(os.path.join(output_path, "eval"))


def prepare_all_data_for_igel(model_id: str, dataset_path: str, output_path: str, context_length: int = 512):
    """Prepare all web data for IGEL models."""

    dict_data = {"content": [], "title": []}
    with open(dataset_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    for page in data:
        try:
            if page["content"] and page["dc:title"]:
                dict_data["content"].append(page["content"])
                dict_data["title"].append(page["dc:title"])
        except KeyError:
            continue

    df = pd.DataFrame(dict_data)
    data = datasets.Dataset.from_pandas(df, preserve_index=False)
    data = data.train_test_split(test_size=0.1, seed=42)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    def tokenize(element):
        outputs = tokenizer(
            element["content"],
            truncation=True,
            max_length=context_length,
            return_overflowing_tokens=True,
            return_length=True,
        )
        input_batch = []
        for length, input_ids in zip(outputs["length"], outputs["input_ids"]):
            if length > 100:
                input_batch.append(input_ids)
        return {"input_ids": input_batch}

    tokenized_datasets = data.map(tokenize, batched=True, remove_columns=data["train"].column_names)
    tokenizer.pad_token = tokenizer.eos_token

    tokenized_datasets["train"].save_to_disk(os.path.join(output_path, "train"))
    tokenized_datasets["test"].save_to_disk(os.path.join(output_path, "eval"))


@cli.command()
@click.option("--model", type=click.Choice(list(MODEL_CONFIGS.keys())), required=True)
@click.option("--dataset", type=click.Choice(list(DATASET_CONFIGS.keys())), required=True)
def prepare(model: str, dataset: str):
    """Prepare dataset for training."""
    model_config = MODEL_CONFIGS[model]
    dataset_config = DATASET_CONFIGS[dataset]
    
    output_path = Path("../data/prepared", dataset, model_config["name"])
    output_path.mkdir(parents=True, exist_ok=True)

    click.echo(f"Preparing {dataset} for {model}...")

    if dataset == "faq" and model in ["flan-ul2"]:
        prepare_faq_for_flan(
            model_config["model_id"],
            dataset_config["path"],
            str(output_path),
            dataset_config.get("benchmark_path"),
        )
    elif dataset == "faq" and model in ["igel"]:
        prepare_faq_for_igel(
            model_config["model_id"],
            dataset_config["path"],
            str(output_path),
            dataset_config.get("benchmark_path"),
        )
    elif dataset == "dolly" and model in ["flan-ul2"]:
        prepare_dolly_for_flan(
            model_config["model_id"],
            dataset_config["path"],
            str(output_path),
            dataset_config.get("max_seq_length", 256),
        )
    elif dataset == "all_data" and model in ["igel"]:
        prepare_all_data_for_igel(
            model_config["model_id"],
            dataset_config["path"],
            str(output_path),
            dataset_config.get("context_length", 512),
        )
    else:
        raise ValueError(f"Combination {model} + {dataset} not supported")

    click.echo(f"Dataset prepared at {output_path}")


@cli.command()
@click.option("--model", type=click.Choice(list(MODEL_CONFIGS.keys())), required=True)
@click.option("--dataset", type=click.Choice(list(DATASET_CONFIGS.keys())), required=True)
@click.option("--epochs", type=int, default=2)
@click.option("--batch-size", type=int, default=None)
@click.option("--output-dir", type=str, default=None)
@click.option("--run-name", type=str, default="latest_training")
@click.option("--resume-from", type=str, default=None)
@click.option("--use-lora", is_flag=True, default=False, help="Use LoRA for parameter-efficient fine-tuning (only for FLAN-UL2)")
@click.option("--lora-r", type=int, default=4, help="LoRA rank parameter")
@click.option("--lora-alpha", type=int, default=16, help="LoRA alpha parameter")
@click.option("--lora-dropout", type=float, default=0.05, help="LoRA dropout parameter")
def train(model: str, dataset: str, epochs: int, batch_size: Optional[int], output_dir: Optional[str], run_name: str, resume_from: Optional[str], use_lora: bool, lora_r: int, lora_alpha: int, lora_dropout: float):
    """Train a model on a dataset."""
    model_config = MODEL_CONFIGS[model]
    dataset_config = DATASET_CONFIGS[dataset]
    training_config = TRAINING_CONFIGS[f"{model}_{dataset}"]

    dataset_path = Path("../data/prepared", dataset, model_config["name"])
    if not os.path.exists(os.path.join(dataset_path, "train")):
        raise ValueError(f"Dataset not prepared at {dataset_path}. Run 'prepare' command first.")

    train_dataset = load_from_disk(os.path.join(dataset_path, "train"))
    eval_dataset = load_from_disk(os.path.join(dataset_path, "eval"))
    
    tokenizer = AutoTokenizer.from_pretrained(model_config["model_id"])

    # Load model
    model_path = resume_from if resume_from else model_config["model_id"]
    
    if model in ["flan-ul2"]:
        # LoRA setup for FLAN-UL2
        if use_lora:
            
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_path,
                load_in_8bit=True,
                device_map={"": 0},
                use_cache=False,
            )
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["q", "v"],
                lora_dropout=lora_dropout,
                bias="none",
            )
            model = get_peft_model(model, lora_config)
            tokenizer.pad_token_id = 0  # unk token for LoRA
            click.echo(f"Using LoRA with r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_path,
                use_cache=False if training_config.get("gradient_checkpointing", True) else True,
            )
        data_collator = DataCollatorForSeq2Seq(tokenizer)
    elif model in ["igel"]:

        model = AutoModelForCausalLM.from_pretrained(model_path, use_cache=False)
        tokenizer.pad_token = tokenizer.eos_token
        data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    # Setup output directory
    if not output_dir:
        output_dir = f"/workspace/{model_config['name']}/{run_name}"
    
    # Training arguments
    training_args_dict = {
        "output_dir": output_dir,
        "per_device_train_batch_size": batch_size or training_config["per_device_train_batch_size"],
        "per_device_eval_batch_size": batch_size or training_config["per_device_eval_batch_size"],
        "num_train_epochs": epochs,
        "logging_dir": f"{output_dir}/logs",
        "logging_strategy": "steps",
        "logging_steps": training_config.get("logging_steps", 1),
        "save_strategy": "epoch",
        "evaluation_strategy": "epoch",
        "save_total_limit": training_config.get("save_total_limit", 7),
        "load_best_model_at_end": True,
        "deepspeed": get_deepspeed_config_path(model, dataset),
        "gradient_checkpointing": training_config.get("gradient_checkpointing", True),
        "gradient_accumulation_steps": training_config.get("gradient_accumulation_steps", 2),
        "learning_rate": training_config.get("learning_rate", 5e-5),
        "weight_decay": training_config.get("weight_decay", 0.1),
        "lr_scheduler_type": training_config.get("lr_scheduler_type", "cosine"),
        "fp16": training_config.get("fp16", False),
        "bf16": training_config.get("bf16", False),
    }

    if model in ["flan-ul2"]:
        training_args_dict.update({
            "predict_with_generate": True,
            "generation_max_length": 250,
            "generation_num_beams": 4,
        })
        
        # Adjust for LoRA training
        if use_lora:
            training_args_dict.update({
                "fp16": True,
                "optim": "adamw_bnb_8bit",
                "remove_unused_columns": False,
            })
        
        training_args = Seq2SeqTrainingArguments(**training_args_dict)
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
        )
    else:
        training_args = TrainingArguments(**training_args_dict)
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
        )

    click.echo(f"Training {model} on {dataset}...")
    trainer.train(resume_from_checkpoint=resume_from)
    
    # Save final model
    trainer.save_model()
    
    click.echo(f"Training complete. Model saved to {output_dir}")


if __name__ == "__main__":
    cli()
