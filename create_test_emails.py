#!/usr/bin/env python3
"""
Unified script for creating test emails using different models and configurations.
Combines functionality from create_test_data_openai.py, create_test_data_hugging_hub.py, 
create_test_data_hugging_hub_fewshot.py, and create_test_csv.py.
"""

import argparse
import json
import os
import random
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from jsonlines import jsonlines
from langchain.chains import LLMChain
from langchain.chat_models import ChatOpenAI
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, AutoModelForSeq2SeqLM

from templates import get_prompt_templates


def load_faq_data():
    """Load FAQ data from CSV file."""
    return pd.read_csv('data/faq-data-v4/faq-data-v4.csv', delimiter=';', encoding='utf-8')


def load_predictions_data():
    """Load predictions data from JSON file."""
    with open("finetuning/flan-ul2/faq_training/predictions.json", "r", encoding="utf-8") as f:
        predictions = json.load(f)
    return predictions["epoch_1"]


def get_customer_names():
    """Get list of German customer names."""
    return ['Simone Müller', 'Hans Meier', 'Klaus Schmidt', 'Peter Müller', 'Karin Meier', 'Klaus Müller',
            'Peter Meier', 'Karin Schmidt', 'Simone Meier', 'Hans Schmidt', 'Simone Schmidt', 'Hans Müller',
            'Klaus Meier', 'Peter Schmidt', 'Karin Müller']


def get_email_lengths():
    """Get email length options."""
    return ['short', 'long']


def setup_openai_model(api_key=None):
    """Setup OpenAI model."""
    load_dotenv()
    return ChatOpenAI(
        model_name="gpt-3.5-turbo",
        openai_api_key=api_key or os.getenv('OPENAI_API_KEY', ''),
        temperature=0.8
    )


def setup_huggingface_model(model_id, max_length=512, temperature=0.7):
    """Setup HuggingFace model."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    if model_id in ['philschmid/instruct-igel-001', 'tiiuae/falcon-40b-instruct']:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, 
            device_map='auto', 
            trust_remote_code=True
        )
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            do_sample=True,
            temperature=temperature,
            top_k=10,
            num_return_sequences=1,
            eos_token_id=tokenizer.eos_token_id
        )
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, 
            device_map='auto'
        )
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            temperature=temperature
        )
    
    return HuggingFacePipeline(pipeline=pipe)


def generate_emails(llm, model_type, faq_data, output_path, fewshot=False, use_german_prompt=False, 
                               generate_answers=True, max_samples=None):
    """Generate emails using HuggingFace model."""

    query_prompt, answer_prompt = get_prompt_templates(use_german_prompt=use_german_prompt, use_fewshot=fewshot, model_type=model_type)
    
        
    chain = LLMChain(llm=llm, prompt=query_prompt)
    if answer_prompt:
        chain_answer = LLMChain(llm=llm, prompt=answer_prompt)

    
    customer_names = get_customer_names()
    lengths = get_email_lengths()
    
    with jsonlines.open(output_path, mode='w') as writer:
        for ind, row in faq_data.iterrows():
            if max_samples and ind >= max_samples:
                break
                
            entry = {}
            query_email = chain.run(
                question=row["Question"], 
                customer_name=random.choice(customer_names), 
                length=random.choice(lengths), 
                raw_response=True
            )

            if model_type == "openai":
                # Extract subject and body
                subject = query_email.split("\n")[0]
                query_email_body = query_email.replace(subject + "\n", "")
                
                entry["subject"] = subject.split("Subject: ", 1)[1]
                entry["query_email_body"] = query_email_body
            else:
                entry["query_email"] = query_email
            
            entry["faq_question"] = row["Question"]
            if generate_answers and answer_prompt:
                answer_email = chain_answer.run(answer=row["Answer"], email=query_email_body, raw_response=True)
                entry["answer_email"] = answer_email
            
            writer.write(entry)



def main():
    parser = argparse.ArgumentParser(description="Generate test emails using different models and configurations")
    
    # Model selection
    parser.add_argument("--model_name", type=str, required=True,
                       choices=["openai", "igel", "falcon", "flan-ul2"],
                       help="Model to use for email generation")
    
    # Configuration options
    parser.add_argument("--fewshot", type=bool, default=False,
                       help="Use few-shot prompting (only for HuggingFace models)")
    parser.add_argument("--use_german_prompt", type=bool, default=False,
                       help="Use German prompts instead of English")
    parser.add_argument("--generate_answers", type=bool, default=True,
                       help="Generate answer emails in addition to query emails")
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to process")
    
    # Model parameters
    parser.add_argument("--max_length", type=int, default=512,
                       help="Maximum length for generated text")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Temperature for text generation")
    
    # Data source
    parser.add_argument("--data_source", type=str, default="faq",
                       choices=["faq", "predictions"],
                       help="Data source: 'faq' for direct FAQ data, 'predictions' for processed predictions")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="data/test_emails",
                       help="Output directory for generated files")
    parser.add_argument("--output_filename", type=str, default=None,
                       help="Custom output filename (default: auto-generated)")

    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup model
    if args.model_name == "openai":
        llm = setup_openai_model()
        model_id = "openai"
    else:
        model_mapping = {
            "igel": "philschmid/instruct-igel-001",
            "falcon": "tiiuae/falcon-40b-instruct",
            "flan-ul2": "google/flan-ul2"
        }
        model_id = model_mapping[args.model_name]
        llm = setup_huggingface_model(
            model_id, 
            args.max_length, 
            args.temperature
        )
    
    # Generate output filename
    if args.output_filename:
        output_filename = args.output_filename
    else:
        suffix = "_fewshot" if args.fewshot else ""
        suffix += "_german" if args.use_german_prompt else ""
        suffix += "_no_answers" if not args.generate_answers else ""
        output_filename = f"test_emails_{model_id.split('/')[-1]}{suffix}.jsonl"
    
    output_path = output_dir / output_filename
    
    # Load data
    faq_data = load_faq_data()
    
    # Generate emails
    generate_emails(
        llm, args.model_type, faq_data, output_path, 
        args.fewshot, args.use_german_prompt, 
        args.generate_answers, args.max_samples
        )
    
    print(f"Generated emails saved to: {output_path}")


if __name__ == "__main__":
    main()
