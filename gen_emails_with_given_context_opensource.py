import argparse
import json
import math
import os
from collections import Counter

import pandas as pd
import tqdm
from dotenv import load_dotenv
from langchain import PromptTemplate, HuggingFacePipeline, LLMChain
from langchain.chat_models import ChatOpenAI
from transformers import AutoTokenizer, pipeline

from handle_different_models import (
    get_tokenizer_id, 
    get_model, 
    get_pipeline
)

load_dotenv()


def counter_cosine_similarity(c1, c2):
    c1 = Counter(c1)
    c2 = Counter(c2)
    terms = set(c1).union(c2)
    dotprod = sum(c1.get(k, 0) * c2.get(k, 0) for k in terms)
    magA = math.sqrt(sum(c1.get(k, 0)**2 for k in terms))
    magB = math.sqrt(sum(c2.get(k, 0)**2 for k in terms))
    return dotprod / (magA * magB)


def parse_arge():
    """Parse the arguments."""
    parser = argparse.ArgumentParser()
    # add model id and dataset path argument
    parser = argparse.ArgumentParser()
    # add model id and dataset path argument
    parser.add_argument("--hf_model_ids", nargs='+', type=list, default=None,
                        help="Model ids to load from Hugging Face and use for inference.")
    parser.add_argument("--local_model_ids", nargs='+', type=list,
                        default=['/workspace/instruct-igel-001/latest_training/checkpoint-80'],
                        help="Finetuned model ids to load from local drive and use for inference.")
    parser.add_argument("--dataset_path", type=str, default="data/faq-data-v4/faq-data-v4.csv",
                        help="Path to the FAQ .csv file.")
    parser.add_argument("--emails_path", type=str, default="data/eval_emails/eval_emails.json",
                        help="Path to evaluation emails .json file.")
    parser.add_argument("--output_dir", type=str, default="/workspace/email-answering-agent/outputs",
                        help="Main directory where to save the results.")
    parser.add_argument("--test_run", type=bool, default=False, help="If set to True, run with OpenAI")
    args = parser.parse_known_args()
    return args

def evaluate(args):
    faq_df = pd.read_csv(args.dataset_path, encoding="utf-8", delimiter=';')


    # combine models
    if args.hf_model_ids and args.local_model_ids:
        models = args.hf_model_ids + args.local_model_ids
    elif args.hf_model_ids:
        models = args.hf_model_ids
    elif args.local_model_ids:
        models = args.local_model_ids
    else:
        if args.test_run:
            models = ["/openai"]
        else:
            sys.exit("No models were specified. Please specify at least one model id in --hf_model_ids or --local_model_ids.")

    for model_id in models:
        results = {"emails": [], "errors": 0}

        if not args.test_run:
            tokenizer = AutoTokenizer.from_pretrained(get_tokenizer_id(model_id))
            model = get_model(model_id)
            pipe = pipeline(
                model=model,
                tokenizer=tokenizer,
                device_map='auto',
                **get_pipeline(model_id)
            )
            current_llm = HuggingFacePipeline(pipeline=pipe)
        else:
            current_llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            openai_api_key='',
            temperature=0.8
        )

        template=get_prompt_template_email(model_id)
        print(f"For {model_id} using template: {template}")

        QA_PROMPT = PromptTemplate(template=template, input_variables=["subject", "email", "context"])

        chain = LLMChain(llm=current_llm, prompt=QA_PROMPT)

        # we load the emails for every model, because we modify the loaded objects for convenience
        with open(args.emails_path, encoding="utf-8") as emails_file:
            eval_emails = json.load(emails_file)
        print(f"Successfully loaded {len(eval_emails)} emails")

        for eval_email in tqdm.tqdm(eval_emails):
            try:
                # Structure of the incoming email objects:
                # {
                #     "id": 0,                          --> unique identifier
                #     "block_id": 0,                    --> in which of our four categories does this belong
                #     "query_email_subject": "...",     --> email subject
                #     "query_email_body": "...", --> email content
                #     "query_email_type": "...", --> what type of email do we have
                #     "context_type": "...", --> what type of context do we have
                #     "context": [
                # {
                # "question": "..." --> one or more questions whose answers will be used as context
                # }
                #     ]
                # }

                query_email_subject = eval_email['query_email_subject']
                query_email_body = eval_email['query_email_body']
                response_email_context = ''
                for context_question in eval_email['context']:
                    question = context_question['question']
                    print("Starting similarities")
                    # sometimes some questions might have some small differences, so we need to find the most similar one
                    similarities = faq_df["Question"].apply(counter_cosine_similarity, args=(question,))
                    print("Finished similarities")
                    question_faq = faq_df.loc[similarities.idxmax(), "Question"]
                    answer = faq_df.loc[faq_df['Question'] == question_faq]['Answer'].values[0]
                    response_email_context += answer + ' '

                answer_email = chain.run(subject=query_email_subject, email=query_email_body, context=response_email_context, raw_response=True)
                print("Starting parsing the results")
                # response_email_title = 'test title'
                response_email_content = answer_email

                eval_email['model'] = model_id
                eval_email['response_email_context'] = response_email_context
                # eval_email['response_email_title'] = response_email_title
                eval_email['response_email_content'] = response_email_content

                results["emails"].append(eval_email)

            except Exception as e:
                print("An error occured: ", e)
                eval_email["error"] = str(e)
                results["emails"].append(eval_email)
                results["errors"] += 1

            # save results in .json file
        if not os.path.exists(args.output_dir):
            # If it doesn't exist, create it
            os.makedirs(args.output_dir)

        output_file_path = f"{args.output_dir}/gen_emails_with_given_context_{model_id.split('/')[-1]}.json"
        with open(output_file_path, "w") as f:
            json.dump(results, f)
            print(f"Saved results for model {model_id} in {output_file_path}")

    def main():
        args, _ = parse_arge()
        evaluate(args)

