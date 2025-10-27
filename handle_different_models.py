import sys
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM


def get_tokenizer_id(model_id):
    if "flan" in model_id:
        return "google/flan-ul2"
    elif "igel" in model_id:
        return "philschmid/instruct-igel-001"
    elif "falcon-40b-instruct" in model_id:
        return "tiiuae/falcon-40b-instruct"
    elif "falcon-40b-sft-mix-1226" in model_id:
        return "OpenAssistant/falcon-40b-sft-mix-1226"
    else:
        sys.exit("Model ID not recognized. Only flan, igel and falcon models recognized")

def get_model(model_id):
    if "igel" in model_id:
        return AutoModelForCausalLM.from_pretrained(model_id) #, device_map='auto')
    elif "falcon" in model_id:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    elif "flan" in model_id:
        return AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=torch.bfloat16) #, device_map='auto')
    else:
        sys.exit("Model ID not recognized. Only flan, igel and falcon models recognized")

def get_prompt_template(model_id):
    if "igel" in model_id:
        return igel_prompt_template
    elif "flan" in model_id:
        return flan_prompt_template
    else:
        return template

def get_prompt_template_email(model_id):
    if "openai" in model_id or "falcon" in model_id:
        return template_emails
    elif "flan" in model_id:
        return template_emails_flan
    elif "igel" in model_id:
        return template_emails_igel
    else:
        sys.exit("Model ID not recognized. Only openai, flan, igel and falcon models recognized")

def get_pipeline(model_id):
    if "flan" in model_id:
        params = {
            "task": "text2text-generation",
            "_from_model_config": True,
            "decoder_start_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 0,
            "transformers_version": "4.26.0",
            "use_cache": False,
            "max_length": 2048}
            #"do_sample": True,
            #"top_k": 10,
            #"min_length": 10,
            #"temperature": 0.5}
            #"max_length": 1800}
            #"repetition_penalty": 1.15,
            #"temperature": 0}
    elif any(["igel" in model_id, "falcon" in model_id]):
        params = {
            "task": "text-generation",
            "do_sample": True,
            "top_k": 10,
            "max_new_tokens": 512,
            "num_return_sequences": 1}
            #"num_return_sequences": 1,
            #"repetition_penalty": 1.15

    else:
        sys.exit("Model ID not recognized. Only flan, igel and falcon models recognized")
    return params



igel_prompt_template = """### Anweisung:
Unten finden Sie eine Frage von einem Kunden, die der Bank gestellt wurde, gepaart mit dem Kontext, wo man die Antwort auf die Frage findet. Schreiben Sie eine Antwort, die die Frage auf der Grundlage des Kontexts angemessen beantwortet.
            ### Frage:
            {question}

            ### Kontext:
            {context}

            ### Antwort:"""

flan_prompt_template = """You are an AI assistant for answering bank-related questions from the bank's customers.
You are given the context and a question from the customer. Answer the question using the information found in the context.
If you don't know the answer, just say "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden" Don't try to make up an answer. The answer has to be in German. 
Question: {question}
=========
{context}
=========
Answer:"""

template = """You are an AI assistant for answering bank-related questions from the bank's customers.
You are given the following answers from the FAQ section and a question from the customer. Answer the question using the information found in the context.
If you don't know the answer, just say "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden" Don't try to make up an answer. The answer has to be in German. 
Question: {question}
=========
{context}
=========
Answer in German:"""


template_emails = """You are an employee of a bank.
Answer the following email using following context information.
Finish your email with 'Freundliche Grüße,  \n [employee_name]'
If you don't know the answer, just say "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden" Don't try to make up an answer. The answer has to be in German. 
Email with the question: 
Subject: {subject}
{email}
=========
{context}
=========
Answer in German:"""

template_emails_flan = """You are an employee of a bank.
You are given the context and a question in form of email from the customer. Answer the question using the information found in the context.
Finish your email with 'Freundliche Grüße,  \n [employee_name]'.
If you don't know the answer, just say "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden" Don't try to make up an answer. The answer has to be in German. 
Email with the question: 
Subject: {subject}
{email}
=========
{context}
=========
Answer:"""

template_emails_igel = """Sie sind ein Mitarbeiter einer Bank.
Sie erhalten den Kontext und eine Frage in Form einer E-Mail von einem Kunden. Beantworten Sie die Frage anhand der Informationen aus dem Kontext.
Beenden Sie Ihre E-Mail mit "Freundliche Grüße, \n [Angestellter_name]".
Wenn Sie die Antwort nicht wissen, sagen Sie einfach: "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden" Versuchen Sie nicht, sich eine Antwort auszudenken. Die Antwort muss auf Deutsch sein. 
E-Mail mit der Frage:
Betreff: {subject}
{email}
=========
{context}
=========
Antwort:"""