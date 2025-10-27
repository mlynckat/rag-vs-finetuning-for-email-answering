import argparse
import json
import os
import sys
import pandas as pd
import tqdm
from dotenv import load_dotenv
from langchain import PromptTemplate, HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.document_loaders import DataFrameLoader
from langchain.embeddings import HuggingFaceInstructEmbeddings, OpenAIEmbeddings, HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from transformers import AutoTokenizer, pipeline

from handle_different_models import (
    get_tokenizer_id, 
    get_model, 
    get_prompt_template, 
    get_pipeline
)

load_dotenv()

def parse_arge():
    """Parse the arguments."""
    parser = argparse.ArgumentParser()
    # add model id and dataset path argument
    parser.add_argument("--hf_model_ids", nargs='+', type=list, default=None, help="Model ids to load from Hugging Face and use for inference.")
    parser.add_argument("--local_model_ids", nargs='+', type=list, default=['/workspace/instruct-igel-001/continue_on_faq_stage2/checkpoint-36', '/workspace/instruct-igel-001/continue_on_faq_stage2/checkpoint-18'], help="Finetuned model ids to load from local drive and use for inference.")
    parser.add_argument("--embeddings", type=str, default="hkunlp/instructor-xl", help="Embeddings HF ID or 'openai'")
    parser.add_argument("--dataset_path", type=str, default="data/faq-data-v4/faq-data-v4.csv", help="Path to the FAQ .csv file.")
    parser.add_argument(
        "--output_dir", type=str, default="/workspace/email-answering-agent/outputs", help="Main directory where to save the results."
    )

    args = parser.parse_known_args()
    return args
def evaluate(args):
    faq_df = pd.read_csv(args.dataset_path, encoding="utf-8", delimiter=';')
    data = DataFrameLoader(faq_df, page_content_column="Answer").load()

    if args.embeddings == "openai":
        embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
    elif "instructor" in args.embeddings:
        embeddings = HuggingFaceInstructEmbeddings(model_name=args.embeddings,
                                                   model_kwargs={"device": "cuda"})
    else:
        embeddings = HuggingFaceEmbeddings(model_name=args.embeddings)

    docsearch = Chroma.from_documents(data, embeddings)
    # combine models
    if args.hf_model_ids and args.local_model_ids:
        models = args.hf_model_ids + args.local_model_ids
    elif args.hf_model_ids:
        models = args.hf_model_ids
    elif args.local_model_ids:
        models = args.local_model_ids
    else:
        sys.exit("No models were specified. Please specify at least one model id in --hf_model_ids or --local_model_ids.")

    for model_id in models:
        results = {"queries": [],
                   "errors": 0}

        tokenizer = AutoTokenizer.from_pretrained(get_tokenizer_id(model_id))
        model = get_model(model_id)
        pipe = pipeline(
            model=model,
            tokenizer=tokenizer,
            **get_pipeline(model_id)
        )
        local_llm = HuggingFacePipeline(pipeline=pipe)

        template=get_prompt_template(model_id)
        print(template)
        QA_PROMPT = PromptTemplate(template=template, input_variables=["question", "context"])
        chain_type_kwargs = {"prompt": QA_PROMPT}
        qa = RetrievalQA.from_chain_type(llm=local_llm, chain_type="stuff",
                                         retriever=docsearch.as_retriever(search_kwargs={"k": 3}), verbose=True,
                                         return_source_documents=True, chain_type_kwargs=chain_type_kwargs)

        questions_df = pd.read_csv("data/test_questions.csv", encoding="utf-8", delimiter=';')
        for query in tqdm.tqdm(questions_df["Question"].values):
            try:
                result = qa(query)
                print(query)
                print(result["result"])
                for doc in result["source_documents"]:
                    print(doc.metadata["Question"])
                print("-" * 20)

                source_questions = list(set([doc.metadata["Question"] for doc in result["source_documents"]]))
                source_urls = list(
                    set([doc.metadata["web-scraper-start-url"] for doc in result["source_documents"]]))

                results["queries"].append({
                    "query_text": query,
                    "answer": result["result"],
                    "source_questions": source_questions,
                    "source_urls": source_urls,
                })

            except Exception as e:
                print("An error occured")
                results["queries"].append({
                    "query_text": query,
                    "answer": "",
                    "source_questions": "",
                    "source_urls": "",
                    "error": str(e)
                })
                results["errors"] += 1

        # print(results)

        # save results in .json file
        if not os.path.exists(args.output_dir):
            # If it doesn't exist, create it
            os.makedirs(args.output_dir)

        with open(f"{args.output_dir}/benchmark_{model_id.split('/')[-1]}_instructHF_faq.json", "w") as f:
            json.dump(results, f)

def main():
    args, _ = parse_arge()
    evaluate(args)


if __name__ == "__main__":
    main()
