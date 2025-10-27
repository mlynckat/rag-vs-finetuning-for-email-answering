import json

import openai
import pandas as pd
from dotenv import load_dotenv
from langchain import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from langchain.document_loaders import DataFrameLoader
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.vectorstores import Chroma

load_dotenv()
### TODO: load json with all files except .csv with FAQ and do the chunking. Example:
df = pd.read_csv("data/faq-data-v4/faq-data-v4.csv", encoding="utf-8", delimiter=';')
data = DataFrameLoader(df, page_content_column="Answer").load()

print(data)

results = {"queries": [],
           "errors": 0}


# Choose one the embeddings below
#---------------------------------
#---------------------------------
#embeddings = OpenAIEmbeddings(model="text-embedding-ada-002")
#---------------------------------
embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-xl",  model_kwargs={"device": "cuda"}) #
#---------------------------------
#model_name = "sentence-transformers/all-mpnet-base-v2"
#model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
#embeddings = HuggingFaceEmbeddings(model_name=model_name)
#---------------------------------

docsearch = Chroma.from_documents(data, embeddings)


template = """You are an AI assistant for answering bank-related questions from the bank's customers.
You are given the following answers from the FAQ section and a question from the customer. Answer the question using the information found in the context.
If you don't know the answer, just say "Diese Frage kann mit den vorliegenden Informationen nicht beantwortet werden" Don't try to make up an answer. The answer has to be in the same language as the question.
Question: {question}
=========
{context}
=========
Answer:"""

QA_PROMPT = PromptTemplate(template=template, input_variables=["question", "context"])

chain_type_kwargs = {"prompt": QA_PROMPT}
qa = RetrievalQA.from_chain_type(llm=ChatOpenAI(temperature=0.2, model_name='gpt-3.5-turbo'), chain_type="stuff", retriever=docsearch.as_retriever(search_kwargs={"k": 3}), chain_type_kwargs=chain_type_kwargs, verbose=True, return_source_documents=True)

correct = 0
errors = 0

for query in df["Question"].values:

    try:
        result = qa(query)
        print(query)
        print(result["result"])
        for doc in result["source_documents"]:
            print(doc.metadata["Question"])
        print("-"*20)

        source_questions = list(set([doc.metadata["Question"] for doc in result["source_documents"]]))
        source_urls = list(set([doc.metadata["web-scraper-start-url"] for doc in result["source_documents"]]))

        if query in source_questions:
            correct += 1

        results["queries"].append({
                "query_text": query,
                "answer": result["result"],
                "source_questions": source_questions,
                "source_urls": source_urls,
                "found_answer": True if query in source_questions else False
            })
    except openai.error.InvalidRequestError as e:
        print("OpenAI API limit reached")
        results["queries"].append({
            "query_text": query,
            "answer": "",
            "source_questions": "",
            "source_urls": "",
            "found_answer": False,
            "error": str(e)
        })
        results["errors"] += 1

results["accuracy"] = correct / len(df["Question"].values)
print(results)

# save results in .json file
with open("data/outputs/benchmark_openai_instructHF_all_docs.json", "w") as f:
    json.dump(results, f)
