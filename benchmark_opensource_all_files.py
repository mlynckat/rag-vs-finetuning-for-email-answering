import argparse
import json
import os

import pandas as pd
import tqdm
from dotenv import load_dotenv
from langchain import PromptTemplate, HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.document_loaders import JSONLoader
from langchain.embeddings import HuggingFaceInstructEmbeddings, OpenAIEmbeddings, HuggingFaceEmbeddings
from langchain.text_splitter import TokenTextSplitter
from langchain.vectorstores import Chroma
from transformers import AutoTokenizer, pipeline

from handle_different_models import (
    get_tokenizer_id, 
    get_model, 
    get_prompt_template, 
    get_pipeline
)

#load .env for openai key
load_dotenv()


def parse_arge():
    """Parse the arguments."""
    parser = argparse.ArgumentParser()
    # add model id and dataset path argument
    parser.add_argument("--hf_model_ids", nargs='+', type=list, default=["google/flan-ul2", 'philschmid/instruct-igel-001', 'tiiuae/falcon-40b-instruct', 'OpenAssistant/falcon-40b-sft-mix-1226'], help="Model ids to load from Hugging Face and use for inference.")
    parser.add_argument("--local_model_ids", nargs='+', type=list, default=None, help="Finetuned model ids to load from local drive and use for inference.")
    parser.add_argument("--embeddings", type=str, default="hkunlp/instructor-xl", help="Embeddings HF ID or 'openai'")
    parser.add_argument("--faq_dataset_path", type=str, default="data/test_questions.csv", help="Path to the FAQ .csv file.")
    parser.add_argument("--all_dataset_path", type=str, default="data/out.json.k3.nofaqs.2023-06-08", help="Path to the out.json file.")
    parser.add_argument(
        "--output_dir", type=str, default="/workspace/email-answering-agent/outputs", help="Main directory where to save the results."
    )

    args = parser.parse_known_args()
    return args

def evaluate(args):
    faq_df = pd.read_csv(args.faq_dataset_path, encoding="utf-8", delimiter=';')

    def metadata_func(record: dict, metadata: dict) -> dict:

        metadata["og:url"] = record.get("og:url")
        metadata["og:title"] = record.get("og:title")
        metadata["dc:title"] = record.get("dc:title")

        return metadata

    loader = JSONLoader(
        file_path=args.all_dataset_path,
        jq_schema='.[]',
        content_key="content",
        metadata_func=metadata_func)

    data = loader.load()
    print(data[0])

    text_splitter = TokenTextSplitter(
        chunk_size=400,
        chunk_overlap=20
    )
    data = text_splitter.split_documents(data[:50])
    print(data[0:5])
    print(len(data))

    for doc in data:
        doc.page_content = doc.page_content
        if doc.metadata is None:
            print("Metadata is None for: ", doc.page_content)
            doc.metadata = {"og:url": "", "og:title": "", "dc:title": "", "source": ""}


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

        for query in tqdm.tqdm(faq_df["Question"].values):
            try:
                result = qa(query)
                print(query)
                print(result["result"])
                for doc in result["source_documents"]:
                    print(doc.metadata["Question"])
                print("-" * 20)

                titles = list(set([doc.metadata["dc:title"] for doc in result["source_documents"]]))
                source_urls = list(
                    set([doc.metadata["og:url"] for doc in result["source_documents"]]))

                results["queries"].append({
                    "query_text": query,
                    "answer": result["result"],
                    "page_title": titles,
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

        #print(results)

        # save results in .json file
        if not os.path.exists(args.output_dir):
            # If it doesn't exist, create it
            os.makedirs(args.output_dir)

        with open(f"{args.output_dir}/benchmark_{model_id.split('/')[-1]}_instructHF_all_data.json", "w") as f:
            json.dump(results, f)

def main():
    args, _ = parse_arge()
    evaluate(args)


if __name__ == "__main__":
    main()