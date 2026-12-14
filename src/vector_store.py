
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from src.text_splitter import split_documents


# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def create_vector_store():

    # Get document chunks
    chunks = split_documents()

    # Create FAISS vector database
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    # Save vector database locally
    vector_store.save_local("vectorstore/faiss_index")

    print("FAISS vector database created successfully!")

    return vector_store


if __name__ == "__main__":
    create_vector_store()
