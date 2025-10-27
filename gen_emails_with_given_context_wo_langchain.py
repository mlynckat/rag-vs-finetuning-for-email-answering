import json
import math
from collections import Counter
import os
import deepspeed
import torch
from transformers import pipeline

import pandas as pd
import torch
import tqdm
from transformers import AutoTokenizer, pipeline, AutoModelForCausalLM

local_rank = int(os.getenv('LOCAL_RANK', '0'))
world_size = int(os.getenv('WORLD_SIZE', '1'))


def counter_cosine_similarity(c1, c2):
    c1 = Counter(c1)
    c2 = Counter(c2)
    terms = set(c1).union(c2)
    dotprod = sum(c1.get(k, 0) * c2.get(k, 0) for k in terms)
    magA = math.sqrt(sum(c1.get(k, 0)**2 for k in terms))
    magB = math.sqrt(sum(c2.get(k, 0)**2 for k in terms))
    return dotprod / (magA * magB)

def evaluate():
    faq_df = pd.read_csv("data/faq-data-v4/faq-data-v4.csv", encoding="utf-8", delimiter=';')
    output_dir = "/workspace/email-answering-agent/outputs"
    results = {"emails": [], "errors": 0}

    tokenizer = AutoTokenizer.from_pretrained("tiiuae/falcon-40b-instruct")
    generator = pipeline('text-generation',
                         model='tiiuae/falcon-40b-instruct',
                         device=local_rank,
                         torch_dtype=torch.bfloat16,
                         trust_remote_code=True,
                         do_sample=True,
                         top_k=10,
                         max_new_tokens=512,
                         tokenizer=tokenizer,
                         num_return_sequences=1,
                         eos_token_id=tokenizer.eos_token_id,
                         )
    #model = AutoModelForCausalLM.from_pretrained("tiiuae/falcon-40b-instruct", torch_dtype=torch.bfloat16, device_map='auto')
    #pipe = pipeline(
    #    "text-generation",
    #    do_sample=True,
    #    top_k=10,
    #    max_new_tokens=512,
    #    model=model,
    #    tokenizer=tokenizer,
    #    num_return_sequences=1,
    #    eos_token_id=tokenizer.eos_token_id,
    #)
    generator.model = deepspeed.init_inference(generator.model,
                                               mp_size=world_size,
                                               dtype=torch.bfloat16,
                                               replace_with_kernel_inject=True)



    def get_template(subject, context, email):
        return f"""You are an employee of a bank.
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


    # we load the emails for every model, because we modify the loaded objects for convenience
    with open("data/eval_emails/eval_emails.json", encoding="utf-8") as emails_file:
        eval_emails = json.load(emails_file)
    print(f"Successfully loaded {len(eval_emails)} emails")

    for eval_email in tqdm.tqdm(eval_emails):
        try:
            # Structure of the incoming email objects:
            # {
            #     "id": 0,                          --> unique identifier
            #     "block_id": 0,                    --> in which of our four categories does this belong
            #     "query_email_subject": "...",     --> email subject
            #     "query_email_body": "...",        --> email content
            #     "query_email_type": "...",        --> what type of email do we have
            #     "context_type": "...",            --> what type of context do we have
            #     "context": [
            #         {
            #             "question": "..."         --> one or more questions whose answers will be used as context
            #         }
            #     ]
            # }

            query_email_subject = eval_email['query_email_subject']
            query_email_body = eval_email['query_email_body']
            response_email_context = ''
            for context_question in eval_email['context']:
                question = context_question['question']

                # sometimes some questions might have some small differences, so we need to find the most similar one
                similarities = faq_df["Question"].apply(counter_cosine_similarity, args=(question,))

                question_faq = faq_df.loc[similarities.idxmax(), "Question"]
                answer = faq_df.loc[faq_df['Question'] == question_faq]['Answer'].values[0]
                response_email_context += answer + ' '


            email_query = get_template(subject=query_email_subject,
                                       context=response_email_context,
                                       email=query_email_body)

            #answer_email = pipe(email_query)[0]['generated_text']
            answer_email = generator("DeepSpeed is", do_sample=True, min_length=50)
            #if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            #    print(answer_email)

            #response_email_title = 'test title'
            response_email_content = answer_email

            eval_email['model'] = 'falcon-40b-instruct'
            eval_email['response_email_context'] = response_email_context
            #eval_email['response_email_title'] = response_email_title
            eval_email['response_email_content'] = response_email_content

            results["emails"].append(eval_email)
            print(results["emails"][-1])
        except Exception as e:
            print("An error occured: ", e)
            eval_email["error"] = str(e)
            results["emails"].append(eval_email)
            results["errors"] += 1


    output_file_path = f"{output_dir}/gen_emails_with_given_context_falcon40b.json"
    with open(output_file_path, "w") as f:
        json.dump(results, f)
        print(f"Saved results for model falcon_40b in {output_file_path}")


if __name__ == "__main__":
    evaluate()
