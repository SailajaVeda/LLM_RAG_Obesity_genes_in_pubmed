import csv
import os
import re
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from embeddings import get_embeddings

load_dotenv()

""" Few words to look for in abstract  to  get relevant sentences,loading all  abstracts with HF is limited"""
GENE_CUE_WORDS = (
    "gene", "genes", "locus", "loci", "variant", "variants",
    "snp", "snps", "allele", "alleles", "mutation", "mutations",
    "expression", "polygenic", "pleiotropy", "candidate",
    "protein", "pathway", "pathways", "near to the gene","associated","association", "evidence",
    "nearest gene", "pqtl", "eqtl",
)

"""Exclude common non-gene uppercase abbreviations/terms"""
GENE_SYMBOL_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}\b")
NON_GENE_UPPER = {
    "BMI", "GWAS", "WGS", "SNP", "SNPS", "DNA", "RNA",
    "NIH", "USA", "UK", "WHO", "T2D", "CI", "OR", "HR",
    "FDA", "MR", "ATP", "III", "HDL", "LDL", "LIH", "LIR",
    "GRS", "NCEP", "TITLE", "ABSTRACT",
}


def extract_title_and_body(text: str, metadata: dict) -> tuple[str, str]:
    """Extract article title and remaining abstract text from a stored document."""
    title = (metadata.get("title") or "").strip()
    body = text.strip()

    match = re.search(r"Title:\s*(.+?)(?:\nAbstract:|\n|$)", text, flags=re.IGNORECASE)
    if match:
        if not title:
            title = match.group(1).strip()
        body = text[match.end():].strip()

    return (title or "Unknown Title"), body


def pick_gene_sentences(text: str, max_chars: int = 500) -> list[str]:
    """Return sentences likely to mention genes, variants, or loci, ranked by relevance."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    scored = []

    for sent in sentences:
        # Strip trailing 'Title: ...' if appended at the end of a chunk
        clean_sent = re.split(r"\bTitle:\s*", sent)[0].strip()
        if not clean_sent:
            continue

        """Scores sentence for how many non-blocked uppercase tokens it has plus whether it contains a gene cue words"""
        lower = clean_sent.lower()
        has_cue = any(word in lower for word in GENE_CUE_WORDS)
        symbols = [
            tok for tok in GENE_SYMBOL_RE.findall(clean_sent)
            if tok not in NON_GENE_UPPER
        ]
        """Sorts highest-scoring sentences first and collects them up to max_chars so the prompt stays compact"""
        if has_cue or symbols:
            scored.append((len(symbols) * 2 + int(has_cue), clean_sent))

    chosen = [
        sent for _, sent in sorted(scored, key=lambda x: x[0], reverse=True)
    ] or sentences[:2]

    selected = []
    total = 0
    for sent in chosen:
        if total + len(sent) + 1 > max_chars:
            break
        selected.append(sent)
        total += len(sent) + 1

    return selected if selected else [text[:max_chars]]

"""defaulting to "huggingface"""
def _get_llm(provider: str | None = None):
    selected = (provider or os.getenv("LLM_PROVIDER", "huggingface")).strip().lower()

    if selected == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o", temperature=0)

    if selected in ("huggingface", "hf", "local"):
        from langchain_community.llms import HuggingFacePipeline
        from transformers import pipeline

        """keep local generation bounded and reduce repetition loops"""
        model_id = os.getenv("HF_LLM_MODEL", "google/flan-t5-base")
        pipe = pipeline(
            "text2text-generation",
            model=model_id,
            device="cpu",
            do_sample=False,
            repetition_penalty=1.2,
            max_new_tokens=64,
            truncation=True,
        )
        return HuggingFacePipeline(pipeline=pipe)

    raise ValueError(f"Unsupported LLM_PROVIDER '{selected}'. Use 'huggingface' or 'openai'.")


def extract_genes_from_sentence(llm, title: str, sentence: str) -> str:
    """Use the LLM (with regex fallback) to extract gene symbols from a single sentence."""
    prompt = ChatPromptTemplate.from_template(
        """Extract only the human gene symbols (e.g., FTO, MC4R, GLP1R) mentioned in the text below. If none, reply None.

Title: {title}
Sentence: {sentence}

Gene symbols:"""
    )
    chain = prompt | llm
    result = chain.invoke({"title": title, "sentence": sentence})
    raw = (result.content if hasattr(result, "content") else str(result)).strip()

    # Keep clean gene-like tokens from LLM output
    llm_genes = [
        tok for tok in GENE_SYMBOL_RE.findall(raw)
        if tok not in NON_GENE_UPPER and tok != "NONE"
    ]
    if llm_genes:
        return ", ".join(dict.fromkeys(llm_genes))

    # Fallback: check title + sentence for uppercase gene symbols if small local LLM missed them
    regex_genes = [
        tok for tok in GENE_SYMBOL_RE.findall(f"{title} {sentence}")
        if tok not in NON_GENE_UPPER
    ]
    return ", ".join(dict.fromkeys(regex_genes)) if regex_genes else "None identified"


def query_obesity_genes(
    query=(
        "gene symbol locus variant SNP association FTO MC4R LEP "
        "obesity BMI body mass index"
    ),
    persist_directory="./vector_db",
    top_k=100,
    output_csv="data/obesity_genes_table.csv",
    embedding_provider: str | None = None,
    llm_provider: str | None = None,
):
    """Retrieve relevant PubMed abstracts, extract genes, and save a CSV table."""
    print("1. Loading embeddings...")
    embeddings = get_embeddings(provider=embedding_provider)

    print("2. Opening Chroma vector store...")
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    print("   Stored docs count:", vectorstore._collection.count())

    print("3. Retrieving relevant abstracts...")
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    relevant_docs = retriever.invoke(query)
    print("   Retrieved docs count:", len(relevant_docs))

    if not relevant_docs:
        print("No documents retrieved.")
        return

    seen_pmids = set()
    unique_docs = []
    for doc in relevant_docs:
        pmid = str(doc.metadata.get("pmid", "unknown"))
        if pmid not in seen_pmids:
            seen_pmids.add(pmid)
            unique_docs.append(doc)

    print("4. Loading LLM and extracting genes per paper...")
    llm = _get_llm(provider=llm_provider)

    rows = []
    for doc in unique_docs:
        pmid = str(doc.metadata.get("pmid", "unknown"))
        title, body = extract_title_and_body(doc.page_content, doc.metadata)
        candidate_sentences = pick_gene_sentences(body or doc.page_content, max_chars=500)

        for sentence in candidate_sentences:
            genes = extract_genes_from_sentence(llm, title, sentence)
            if genes == "None identified":
                continue
            rows.append({
                "Title": title,
                "PMID": pmid,
                "Sentence": sentence,
                "Gene_Name": genes,
            })

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Title", "PMID", "Sentence", "Gene_Name"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n--- SAVED {len(rows)} ROWS TO {output_csv} ---")
    for row in rows:
        print(f"PMID {row['PMID']} | Genes: {row['Gene_Name']} | Title: {row['Title'][:60]}...")


if __name__ == "__main__":
    query_obesity_genes()