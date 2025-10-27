import os

from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import CharacterTextSplitter
from langchain.llms import OpenAI, OpenAIChat
from langchain.chains import RetrievalQA
from langchain.document_loaders.csv_loader import CSVLoader
from langchain.document_loaders import TextLoader



'''loader = pd.read_csv('data/faq-data-v4/faq-data-v4.csv', delimiter= ';', encoding='utf-8')

with open('data/faq_raw_text.txt', 'w', encoding='utf-8') as txt_file:
    for ind, row in loader.iterrows():
        txt_file.write(row['Answer'] + '\n')'''


loader = TextLoader('data/faq_raw_text.txt')
documents = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
texts = text_splitter.split_documents(documents)

embeddings = OpenAIEmbeddings()
docsearch = Chroma.from_documents(texts, embeddings)
qa = RetrievalQA.from_llm(llm=OpenAI(), retriever=docsearch.as_retriever())



examples = [
    {
        "query": "What did the president say about Ketanji Brown Jackson",
        "answer": "He praised her legal ability and said he nominated her for the supreme court."
    },
    {
        "query": "What did the president say about Michael Jackson",
        "answer": "Nothing"
    }
]

from langchain.evaluation.qa import QAGenerateChain
example_gen_chain = QAGenerateChain.from_llm(OpenAIChat(model_name="gpt-3.5-turbo"))

new_examples = example_gen_chain.apply_and_parse([{"doc": t} for t in texts[:5]])

print(new_examples)