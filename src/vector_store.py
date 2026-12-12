from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from embeddings import get_embeddings
from fetch_pubmed import fetch_obesity_abstracts

def build_vector_store(
    max_results=100,
    persist_directory="./vector_db",
    provider: str | None = None,
):
    """Fetch PubMed abstracts, embed them (local HF or OpenAI), and persist in ChromaDB."""
    raw_docs = fetch_obesity_abstracts(max_results=max_results)

    # Wrap each abstract in a LangChain Document and attach its PMID as metadata
    documents = [
        Document(page_content=item["text"], metadata={"pmid": item["pmid"]})
        for item in raw_docs
    ]
    
    # Compute embeddings and save the local vector index to disk
    embeddings = get_embeddings(provider=provider)
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    print(f"Vector database built with {len(documents)} documents at {persist_directory}")
    return vectorstore


if __name__ == "__main__":
    build_vector_store()
