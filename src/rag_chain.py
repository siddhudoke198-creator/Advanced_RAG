from src.reranker import rerank_documents
from src.llm import llm


def rag_chain(question):

    # Step 1: Retrieve and rerank documents
    ranked_results = rerank_documents(question)

    # Step 2: Select top 3 documents
    top_documents = ranked_results[:3]

    # Step 3: Create context
    context = "\n\n".join(
        doc.page_content
        for doc, score in top_documents
    )

    # Step 4: Create prompt
    prompt = f"""
You are a helpful AI assistant.

Answer the question using only the
provided context.

If the answer is not available in
the context, say:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

    # Step 5: Generate answer
    response = llm.invoke(prompt)

    return response


if __name__ == "__main__":

    question = "What is supervised learning?"

    answer = rag_chain(question)

    print("\nFinal RAG Answer:")
    print(answer)
