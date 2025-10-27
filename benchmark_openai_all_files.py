import json
import nltk
import openai
import pandas as pd
import tqdm
from dotenv import load_dotenv
from langchain import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from langchain.document_loaders import JSONLoader
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.text_splitter import NLTKTextSplitter, TokenTextSplitter
from langchain.vectorstores import Chroma
from pathlib import Path
from pprint import pprint

#load .env for openai key
load_dotenv()

# load csv for questions
df = pd.read_csv("data/test_questions.csv", encoding="utf-8", delimiter=';')
df = df.loc[:10]
file_path='./data/out.json.k3.nofaqs.2023-06-08'

def metadata_func(record: dict, metadata: dict) -> dict:

    metadata["og:url"] = record.get("og:url")
    metadata["og:title"] = record.get("og:title")
    metadata["dc:title"] = record.get("dc:title")

    return metadata

loader = JSONLoader(
    file_path=file_path,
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

results = {"queries": [],
           "errors": 0}

embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl")  #, model_kwargs={"device": "cuda"}

docsearch = Chroma.from_documents(data, embeddings)

template = """You are an AI assistant for answering bank-related questions from the bank's customers.
You are given the following information on the bank and a question from the customer. Answer the question using the information found in the context.
If you don't know the answer, just say "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden" Don't try to make up an answer. The answer has to be in the same language as the question. 
Question: {question}
=========
{context}
=========
Answer:"""


QA_PROMPT = PromptTemplate(template=template, input_variables=["question", "context"])

chain_type_kwargs = {"prompt": QA_PROMPT}
qa = RetrievalQA.from_chain_type(llm=ChatOpenAI(temperature=0.2, model_name='gpt-3.5-turbo'), chain_type="stuff", retriever=docsearch.as_retriever(search_kwargs={"k": 3}), chain_type_kwargs=chain_type_kwargs, verbose=True, return_source_documents=True)

errors = 0

for query in tqdm.tqdm(df["Question"].values):

    try:
        result = qa(query)
        print(query)
        print(result["result"])
        for doc in result["source_documents"]:
            print(doc.metadata["og:url"])
            print(doc.metadata["og:title"])
            print(doc.metadata["dc:title"])
        print("-"*20)

        titles = list(set([doc.metadata["dc:title"] for doc in result["source_documents"]]))
        source_urls = list(
            set([doc.metadata["og:url"] for doc in result["source_documents"]]))


        results["queries"].append({
                "query_text": query,
                "answer": result["result"],
                "source_urls": source_urls,
                "source_titles": titles,
            })
    except openai.error.InvalidRequestError as e:
        print("OpenAI API limit reached")
        results["queries"].append({
            "query_text": query,
            "answer": "",
            "source_urls": "",
            "source_titles": "",
            "error": str(e)
        })
        results["errors"] += 1


# save results in .json file
with open("data/outputs/benchmark_openai_HF_all.json", "w") as f:
    json.dump(results, f)
