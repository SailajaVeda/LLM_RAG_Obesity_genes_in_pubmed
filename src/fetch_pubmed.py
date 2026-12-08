import os
from Bio import Entrez

# NCBI Entrez requires an email address so they can contact you if you exceed rate limits
Entrez.email = "name@myemail.org"

def fetch_obesity_abstracts(
    term='("obesity" OR "BMI" OR "body mass index") AND gene association',
    max_results=100,
    pmid_output_path="data/pmids.txt",
):
    """Search PubMed for obesity/BMI gene-association studies, fetch abstracts, and save PMIDs."""
    # Step 1: Search PubMed for matching article IDs (PMIDs)
    search_handle = Entrez.esearch(db="pubmed", term=term, retmax=max_results)
    search_record = Entrez.read(search_handle)
    search_handle.close()

    id_list = search_record["IdList"]
    if not id_list:
        return []

    # Step 2: Fetch full XML metadata for the retrieved PMIDs
    fetch_handle = Entrez.efetch(db="pubmed", id=",".join(id_list), retmode="xml")
    papers = Entrez.read(fetch_handle)
    fetch_handle.close()

    docs = []
    saved_pmids = set()
    
    # Step 3: Loop through each returned article and extract title, abstract, and PMID
    for article in papers.get("PubmedArticle", []):
        try:
            title = article["MedlineCitation"]["Article"]["ArticleTitle"]
            abstract_text = article["MedlineCitation"]["Article"]["Abstract"][
                "AbstractText"
            ]

            # Structured abstracts come back as a list of sections; join them into one string
            if isinstance(abstract_text, list):
                abstract = " ".join(str(part) for part in abstract_text)
            else:
                abstract = str(abstract_text)

            pmid = str(article["MedlineCitation"]["PMID"])
            if pmid not in saved_pmids:
                docs.append(
                    {
                        "pmid": pmid,
                        "text": f"Title: {title}\nAbstract: {abstract}",
                    }
                )
            saved_pmids.add(pmid)
        except KeyError:
            # Skip records missing a title, abstract, or PMID instead of crashing
            continue

    # Step 4: Ensure the output folder exists and write fetched PMIDs one per line
    output_dir = os.path.dirname(pmid_output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(pmid_output_path, "w", encoding="utf-8") as f:
        for pmid in saved_pmids:
            f.write(f"{pmid}\n")

    print(f"Saved {len(saved_pmids)} PMIDs to {pmid_output_path}")
    return docs


if __name__ == "__main__":
    fetched_docs = fetch_obesity_abstracts(max_results=100)
    print(f"Fetched {len(fetched_docs)} PubMed articles.")