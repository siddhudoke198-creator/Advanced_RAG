
from sentence_transformers import CrossEncoder
from src.retriever import retrieve_documents


# Load re-ranking model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_documents(query):

    # Retrieve initial documents
    documents = retrieve_documents(query)

    # Create question-document pairs
    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Sort documents by score
    ranked_results = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    print("\nRe-ranked Documents:")

    for i, (doc, score) in enumerate(ranked_results):
        print(f"\nRank {i + 1} | Score: {score:.4f}")
        print(doc.page_content)

    return ranked_results


if __name__ == "__main__":

    question = "What is supervised learning?"

    rerank_documents(question)
