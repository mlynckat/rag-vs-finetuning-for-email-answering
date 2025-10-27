# Email Answering Agent

A comprehensive system for fine-tuning and evaluating language models for email-based customer service in banking contexts. This project includes data preparation, model fine tuning, evaluation, and email generation capabilities.

## 📚 Project Overview

This project systematically evaluates different sources of errors in LLM-based email answering systems through comprehensive evaluation strategies. It compares fine-tuning approaches with RAG (Retrieval-Augmented Generation) approaches across multiple open-source models and OpenAI GPT models.


## 📊 Data Formats

**Note**: All actual data files have been removed from this public repository for privacy reasons. Below are the documented data formats that were used in this project:

### Evaluation Emails (`eval_emails.json`)
JSON array containing evaluation email data with the following structure:
```json
[
  {
    "id": 0,
    "block_id": 0,
    "query_email_subject": "Email subject line",
    "query_email_body": "Full email body text",
    "query_email_type": "simple|complex",
    "context_type": "correct_and_complete|incorrect|incomplete",
    "context": [
      {
        "question": "Related FAQ question"
      }
    ]
  }
]
```
Evaluation emails were created manually to do deeper evaluation of the generated answers.

### Test Emails (`test_emails.jsonl`)
JSONL format (one JSON object per line) containing generated test email pairs:
```json
{
  "subject": "Email subject",
  "query_email_body": "Customer inquiry email body",
  "answer_email": "Generated response email body"
}
```
Test emails can be created automatically. The schema above describes email generated with openai's model.

### FAQ Data (`faq-data-v4.csv`)
CSV format containing FAQ data with columns:
- `web-scraper-order`: Scraping order identifier
- `web-scraper-start-url`: Source URL
- `Question`: FAQ question text
- `Answer`: FAQ answer text
- `AnswerHTML`: HTML formatted answer
- `Page`: Source page identifier
- `Block`: Content block identifier
- `Category`: FAQ category classification
- `Type`: Content type classification

FAQ data was web scraped from a website of a bank but can also be created manually and can have less columns. The only columns that are used in the code are Answer and Question columns.

## 🔍 Error Investigation Framework

This project systematically addresses different sources of errors in LLM-based email answering systems through comprehensive evaluation strategies:

| **Source of Errors** | **LLM's Abilities** | **Missing Context** | **Query Complexity** |
|---------------------|-------------------|-------------------|-------------------|
| **Description** | Model's inherent limitations or reasoning errors | Context retrieval failures and hallucinations | Variation in difficulty/structure of queries |
| **Experiments** | **Simple QA**<br/>• 1 question<br/>• Only relevant information as context | **Langchain Retrieval Errors**<br/>• QA over FAQ<br/>• QA over all web data<br/><br/>**Truly Missing Context**<br/>• Model uncertainty/overconfidence measurement | No specific experiment |
| **Addressed in Test Data** | `context_type`: 'correct_and_complete'<br/>`query_email_type`: 'simple' | `context_type`: ['correct_and_complete', 'correct_but_incomplete', 'wrong']<br/><br/>*Note: Langchain performance simulated via context_type* | `query_email_type`: ['simple', 'simple_with_personal_details', 'multiple'] |

### Error Categories Explained:

1. **LLM's Abilities**: Tests the model's fundamental reasoning capabilities with perfect context
2. **Missing Context**: 
   - **Langchain Retrieval Errors**: Tests retrieval system performance
   - **Truly Missing Context**: Tests model behavior when context is incomplete or wrong (hallucination detection)
3. **Query Complexity**: Tests model performance across different query types and complexities

### Model-Dataset Compatibility:

- **FLAN-UL2**: Fine-tuned on translated & filtered Dolly dataset (bf16 precision)
- **IGEL**: Fine-tuned on all web crawled data, then on FAQ data
- **Falcon-40B**: Compatible with FAQ dataset
- **OpenAI GPT**: Used for baseline comparisons and email generation

## 📁 File Descriptions

### Data Preparation Scripts

#### `create_test_emails.py` 
**Purpose**: Script for generating test emails using different models and configurations  
**Input**: FAQ data (`data/faq-data-v4/faq-data-v4.csv`)  
**Output**: `data/test_emails/test_emails_{model_name}_{config}.jsonl`  
**Function**: Generates customer inquiry emails and corresponding bank response emails using configurable templates

**Usage Examples**:
```bash
# OpenAI model with English prompts
python create_test_emails.py --model_name=openai --use_german_prompt=False --generate_answers=True

# HuggingFace model with German prompts and few-shot
python create_test_emails.py --model_name=igel --use_german_prompt=True --fewshot=True --max_samples=5

# Falcon model with custom parameters
python create_test_emails.py --model_name=falcon --max_length=1024 --temperature=0.5 --max_samples=10

# Flan-UL2 with German prompts
python create_test_emails.py --model_name=flan-ul2 --use_german_prompt=True --generate_answers=False
```

**Available Models**: `openai`, `igel`, `falcon`, `flan-ul2`  
**Configuration Options**:
- `--fewshot`: Enable/disable few-shot prompting
- `--use_german_prompt`: True for using prompts in German, otherwise - English prompts  
- `--generate_answers`: Generate answer emails as well
- `--max_samples`: Limit number of samples
- `--max_length`: Maximum text length
- `--temperature`: Generation temperature

#### `templates.py` 
**Purpose**: Comprehensive template system for all email generation combinations  
**Function**: Provides templates for all combinations of:
- `use_german_prompt` (True/False)
- `use_fewshot` (True/False)  
- `model_name` (openai/opensource)


### Fine-tuning Scripts (`finetuning/`)

#### `train.py`
**Purpose**: Training script for all model-dataset combinations  
**Usage**: `python train.py [prepare|train] --model MODEL --dataset DATASET [options]`  
**Function**: Single CLI tool for preparing and training on any supported combination  
**Features**:
- Handles data preparation for FLAN-UL2 and IGEL models
- Supports FAQ, Dolly, and all_data datasets
- Configured training parameters via `configs.py`
- DeepSpeed integration for efficient training
- **LoRA support** for parameter-efficient fine-tuning (FLAN-UL2 only)

**Example Commands**:
```bash
# Prepare FAQ data for FLAN-UL2
python train.py prepare --model flan-ul2 --dataset faq

# Train FLAN-UL2 on FAQ data (full fine-tuning)
python train.py train --model flan-ul2 --dataset faq --epochs 2

# Train FLAN-UL2 with LoRA (parameter-efficient fine-tuning)
python train.py train --model flan-ul2 --dataset dolly --use-lora --epochs 2

# Prepare and train IGEL on all data
python train.py prepare --model igel --dataset all_data
python train.py train --model igel --dataset all_data --epochs 2 --batch-size 8
```

#### `configs.py`
**Purpose**: Centralized configuration for models, datasets, and training parameters  
**Contents**:
- `MODEL_CONFIGS`: Model-specific settings (FLAN-UL2, IGEL)
- `DATASET_CONFIGS`: Dataset paths and parameters
- `TRAINING_CONFIGS`: Training hyperparameters per model-dataset combination
- `DEEPSPEED_CONFIGS`: DeepSpeed config file mapping

### Evaluation Scripts

#### `information_retrieval_openai.py`
**Purpose**: Evaluates OpenAI GPT-3.5-turbo with RAG over FAQ data  
**Input**: FAQ CSV, test questions  
**Output**: `data/outputs/benchmark_openai_instructHF_all_docs.json`  
**Function**: Tests retrieval accuracy and answer quality with OpenAI embeddings

#### `information_retrieval_opensource.py`
**Purpose**: Evaluates open-source models (FLAN, IGEL, Falcon) with RAG over FAQ  
**Input**: FAQ CSV, test questions, model IDs  
**Output**: `outputs/benchmark_{model_name}_instructHF_faq.json`  
**Function**: Tests retrieval and generation with HuggingFace embeddings and models

#### `benchmark_openai_all_files.py`
**Purpose**: Evaluates OpenAI with RAG over all web-scraped documents (not just FAQ)  
**Input**: All web documents, test questions  
**Output**: `data/outputs/benchmark_openai_HF_all.json`  
**Function**: Tests retrieval from complete web corpus

#### `benchmark_opensource_all_files.py`
**Purpose**: Evaluates open-source models with RAG over all web documents  
**Input**: All web documents, test questions, model IDs  
**Output**: `outputs/benchmark_{model_name}_instructHF_all_data.json`  
**Function**: Tests models with complete document corpus

#### `gen_emails_with_given_context_opensource.py`
**Purpose**: Generates response emails using open-source models with pre-determined context  
**Input**: Evaluation emails JSON, FAQ data, model IDs  
**Output**: `outputs/gen_emails_with_given_context_{model_name}.json`  
**Function**: Tests email generation quality with controlled context (simulating different context types)

#### `gen_emails_with_given_context_wo_langchain.py`
**Purpose**: Generates emails with Falcon-40B using DeepSpeed, without Langchain  
**Input**: Evaluation emails, FAQ data  
**Output**: `outputs/gen_emails_with_given_context_falcon40b.json`  
**Function**: Optimized inference for large models

#### `explore_models_certainty.py`
**Purpose**: Analyzes model confidence and hallucination detection  
**Input**: Model prediction outputs  
**Output**: Confusion matrices showing certainty vs. correctness  
**Function**: Evaluates model's ability to detect when it doesn't know the answer

#### `predict_wo_context.py`
**Purpose**: Tests model performance without any context (in-context learning only)  
**Input**: Test questions  
**Output**: Predictions without RAG  
**Function**: Tests baseline model capabilities

### Utility Scripts

#### `handle_different_models.py`
**Purpose**: Model configuration and prompt template management  
**Function**: Provides unified interface for loading tokenizers, models, pipelines, and prompts for different architectures

#### `langchain_tests.py`
**Purpose**: Initial exploratory script for Langchain QA chain testing  
**Function**: Tests basic retrieval and generation pipeline

## 🚀 Complete Workflow

### Prerequisites

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare Environment**
   - Set up `.env` file with OpenAI API key (if using OpenAI models)
   - Ensure GPU access for open-source models
   - Download required data files (FAQ, evaluation emails, etc.)

3. **Data Requirements**
   - `data/faq-data-v4/faq-data-v4.csv` - FAQ dataset
   - `data/eval_emails/eval_emails.json` - Evaluation email pairs with context annotations
   - `data/out.json.k3.nofaqs.2023-06-08` - All web-scraped documents
   - Fine-tuned model checkpoints (if using fine-tuned models)

### Phase 1: Data Preparation (Optional - if starting from scratch)

```bash
# Generate test emails 

# 1. OpenAI baseline with English prompts
python create_test_emails.py --model_name=openai --use_german_prompt=False --generate_answers=True

# 2. HuggingFace models with different configurations
python create_test_emails.py --model_name=igel --use_german_prompt=False --generate_answers=True --max_samples=5
python create_test_emails.py --model_name=igel --use_german_prompt=True --fewshot=True --max_samples=5
python create_test_emails.py --model_name=falcon --use_german_prompt=False --generate_answers=True --max_samples=5
python create_test_emails.py --model_name=flan-ul2 --use_german_prompt=True --generate_answers=True --max_samples=5

# 3. Custom configurations
python create_test_emails.py --model_name=igel --max_length=1024 --temperature=0.5 --output_filename=custom_test.jsonl
```

### Phase 2: Fine-tuning Models (Optional)

**Unified Approach (Recommended):**
```bash
cd finetuning

# FLAN-UL2 on Dolly dataset (full fine-tuning)
python train.py prepare --model flan-ul2 --dataset dolly
python train.py train --model flan-ul2 --dataset dolly --epochs 2

# Or with LoRA (parameter-efficient, requires less memory)
python train.py train --model flan-ul2 --dataset dolly --use-lora --epochs 2

# FLAN-UL2 on FAQ dataset
python train.py prepare --model flan-ul2 --dataset faq
python train.py train --model flan-ul2 --dataset faq --epochs 2

# IGEL on FAQ dataset
python train.py prepare --model igel --dataset faq
python train.py train --model igel --dataset faq --epochs 2

# IGEL on all web data
python train.py prepare --model igel --dataset all_data
python train.py train --model igel --dataset all_data --epochs 2 --batch-size 8
```

**Custom Training Parameters:**
```bash
# Full fine-tuning with custom parameters
python train.py train \
    --model flan-ul2 \
    --dataset dolly \
    --epochs 3 \
    --batch-size 4 \
    --run-name my_custom_run \
    --resume-from /path/to/checkpoint  # To resume training

# LoRA with custom parameters
python train.py train \
    --model flan-ul2 \
    --dataset dolly \
    --use-lora \
    --lora-r 8 \
    --lora-alpha 32 \
    --lora-dropout 0.1 \
    --epochs 3 \
    --run-name my_lora_run
```

### Phase 3: Evaluating Error Categories

#### A. LLM's Abilities (Simple QA with Perfect Context)

This tests model reasoning capabilities when context is correct and complete.

**With OpenAI:**
```bash
python information_retrieval_openai.py
```

**With Open-source Models:**
```bash
python information_retrieval_opensource.py \
    --hf_model_ids google/flan-ul2 philschmid/instruct-igel-001 tiiuae/falcon-40b-instruct \
    --dataset_path data/faq-data-v4/faq-data-v4.csv \
    --output_dir outputs
```

**Without Context (Baseline):**
```bash
python predict_wo_context.py
```

#### B. Missing Context - Langchain Retrieval Errors

These experiments test retrieval system performance across different document corpora.

**B1. QA over FAQ (Limited Knowledge Base):**
```bash
python information_retrieval_opensource.py \
    --dataset_path data/faq-data-v4/faq-data-v4.csv \
    --output_dir outputs
```

**B2. QA over All Web Data (Complete Knowledge Base):**
```bash
python benchmark_opensource_all_files.py \
    --faq_dataset_path data/test_questions.csv \
    --all_dataset_path data/out.json.k3.nofaqs.2023-06-08 \
    --output_dir outputs
```

#### C. Truly Missing Context & Query Complexity

This tests model behavior with controlled context types (correct, incomplete, wrong) and query complexities.

**Generate Emails with Controlled Context:**
```bash
python gen_emails_with_given_context_opensource.py \
    --hf_model_ids google/flan-ul2 philschmid/instruct-igel-001 tiiuae/falcon-40b-instruct \
    --dataset_path data/faq-data-v4/faq-data-v4.csv \
    --emails_path data/eval_emails/eval_emails.json \
    --output_dir outputs
```

**Analyze Model Certainty:**
```bash
python explore_models_certainty.py
```

This generates confusion matrices showing how well models detect when they don't know answers.

### Phase 4: Analysis

The evaluation covers all three error categories:

1. **LLM's Abilities**: Tested via `information_retrieval_*.py` scripts with FAQ retrieval
2. **Missing Context**: 
   - Langchain errors tested via FAQ vs. all-data comparisons
   - Truly missing context tested via `gen_emails_with_given_context_*.py` with `eval_emails.json` containing different `context_type` annotations
3. **Query Complexity**: Tested via `eval_emails.json` with different `query_email_type` values

### Expected Output Files

- `outputs/benchmark_{model}_instructHF_faq.json` - FAQ-only evaluations
- `outputs/benchmark_{model}_instructHF_all_data.json` - All-data evaluations  
- `outputs/gen_emails_with_given_context_{model}.json` - Context-controlled evaluations
- `outputs/certainty_{model}.png` - Model confidence analysis
- `outputs/predictions_wo_context_trained_igel.json` - Baseline without context

### Running All Experiments

For a complete evaluation run covering all error categories:

```bash
# 1. Test LLM abilities with RAG
python information_retrieval_opensource.py --hf_model_ids google/flan-ul2 philschmid/instruct-igel-001

# 2. Test with complete knowledge base
python benchmark_opensource_all_files.py --faq_dataset_path data/test_questions.csv

# 3. Test with controlled context types and query complexities
python gen_emails_with_given_context_opensource.py \
    --dataset_path data/faq-data-v4/faq-data-v4.csv \
    --emails_path data/eval_emails/eval_emails.json

# 4. Analyze model certainty
python explore_models_certainty.py

# 5. Baseline without context
python predict_wo_context.py
```

*Note*: this project was finished in June 2023 but made publicly available in October 2025.

