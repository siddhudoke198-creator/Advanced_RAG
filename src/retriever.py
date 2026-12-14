
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing FAISS database
vector_store = FAISS.load_local(
    "vectorstore/faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)


def retrieve_documents(query):

    # Search relevant documents
    results = vector_store.similarity_search(
        query,
        k=3
    )

    print("\nRetrieved Documents:")

    for i, doc in enumerate(results):
        print(f"\nResult {i + 1}:")
        print(doc.page_content)

    return results


# Test retriever
if __name__ == "__main__":

    question = "What is machine learning?"

    retrieve_documents(question)
