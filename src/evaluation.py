
from src.retriever import retrieve_documents


def evaluate_retrieval():

    query = "What is supervised learning?"

    # Retrieve top 3 documents
    results = retrieve_documents(query)

    # Expected relevant document keywords
    relevant_keywords = [
        "Supervised learning",
        "labelled examples"
    ]

    # Check relevance of retrieved chunks
    relevance = []

    for doc in results:

        text = doc.page_content.lower()

        is_relevant = all(
            keyword.lower() in text
            for keyword in relevant_keywords
        )

        relevance.append(1 if is_relevant else 0)

    k = len(results)

    # Precision@K
    precision = sum(relevance) / k if k else 0

    # Recall@K (using this test's known relevant result)
    total_relevant = 1
    recall = min(sum(relevance), total_relevant) / total_relevant

    # Hit Rate
    hit_rate = 1 if sum(relevance) > 0 else 0

    # Mean Reciprocal Rank
    reciprocal_rank = 0

    for rank, rel in enumerate(relevance, start=1):
        if rel == 1:
            reciprocal_rank = 1 / rank
            break

    print("\nRetrieval Evaluation Results")
    print("---------------------------")
    print("Precision@K:", precision)
    print("Recall@K:", recall)
    print("Hit Rate:", hit_rate)
    print("MRR:", reciprocal_rank)


if __name__ == "__main__":
    evaluate_retrieval()
