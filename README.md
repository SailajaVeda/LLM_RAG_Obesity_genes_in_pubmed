# LLM_RAG_Obesity_genes_in_pubmed
RAG pipeline -  example project 
Obesity Gene Extractor (RAG Pipeline)

A simple Retrieval-Augmented Generation (RAG) project in Python. 
Code includes only  first 100  abstracts
Search in NCBI PubMed for obesity and BMI gene-association studies, indexes abstract into a local ChromaDB vector store, and uses an LLM to extract candidate gene symbols grounded in the retrieved papers.
Example output for the first 100 abstracts PMID, titles, gene names can be  found in  the data folder.
This repo is an example pipeline that extracts genes associated with Obesity/BMI published in PubMed abstracts, embedding them locally into ChromaDB, extracting gene symbols with switchable HuggingFace/OpenAI LLMs, and exporting a structured CSV table that has PMID, title, sentences with gene names and list of genes per PMID.

A Retrieval-Augmented Generation (RAG) system built with LangChain, ChromaDB, and OpenAI to extract gene-disease associations from PubMed literature.

## Features
- Fetches real-time biomedical literature via NCBI Entrez API
- Embeds abstracts into ChromaDB vector database
- Extracts structured gene target lists using LLMs

## Setup & Run
1. Clone the repository
2. Install requirements: `pip install -r requirements.txt`
3. Set environment variable: `export OPENAI_API_KEY="your-key"`
4. Run `python src/vector_store.py` to build the index
5. Run `python src/rag_chain.py` to extract genes

## Why RAG for This Task?

LLMs trained on general text can hallucinate gene symbols, miss nuances in biomedical abstracts, or lack up-to-date literature coverage. Retrieval-Augmented Generation (RAG) grounds the model by:
1. **Retrieving** relevant PubMed abstracts for `("obesity" OR "BMI" OR "body mass index") AND gene association`.
2. **Indexing** those abstracts as vector embeddings in ChromaDB so semantic queries find the most relevant passages.
3. **Generating** structured gene extractions strictly from the retrieved abstracts and their PMIDs.

Before you  start

The code in embeddings.py allows you to choose between using the OPENAI credits or the free embeddings with huggingface

1.You can use the credits of theOPENAI
Get or verify your key from platform.openai.com/account/api-keys 
bash
EMBEDDING_PROVIDER=openai OPENAI_API_KEY="sk-your-key" 
python -m src.vector_store
Export your real API key in the same terminal session before running your script:
export OPENAI_API_KEY="your-actual-key-here"


For MAC users:
local HuggingFace embeddings on Intel Macs (x86_64) are capped at torch==2.2.2 with numpy<2, whereas EMBEDDING_PROVIDER=openai avoids local PyTorch altogether once OPENAI_API_KEY and billing credits are configured.This  helps 

pip install "numpy<2" "torch==2.2.2" "transformers<4.48" "sentence-transformers<3.4" "langchain-huggingface"

2. You can use the free local HuggingFace embeddings
while testing locally—can choose between "huggingface" (free, runs locally on your machine with zero API credits)

 pip install "langchain-huggingface[full]"
  [Note For MAC users: Local HuggingFace embeddings on Intel Macs (x86_64) are capped at torch==2.2.2 with numpy<2, whereas EMBEDDING_PROVIDER=openai avoids local PyTorch altogether once OPENAI_API_KEY and billing credits are configured.
pip install "numpy<2" "torch==2.2.2" "transformers<4.48" "sentence-transformers<3.4" "langchain-huggingface"
]

3. In the rag_chain.py we are using hand-picked cue words and regex to filter sentences before an LLM is a work-around for a small local model and a narrow corpus, not a sound way to find all genes ever associated with a disease.


How to Use

Create and activate a virtual environment
 (Python 3.10+):?Bash??python3.10 -m venv venv
source venv/bin/activate
Install dependencies:?Bash??pip install -r requirements.txt??
Set your OpenAI API key and update Entrez.email in src/fetch_pubmed.py

export OPENAI_API_KEY="your-openai-api-key"??

Build the vector store (also writes PMIDs to data/pmids.txt

python  src/fetch_pubmed.py  
python  src/vector_store.py

Run the RAG query to extract genes
python src/rag_chain.py > testGenes_console.txt
