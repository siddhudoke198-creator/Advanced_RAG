
from sentence_transformers import SentenceTransformer
from src.text_splitter import split_documents


# Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def create_embeddings():

    # Get document chunks
    chunks = split_documents()

    # Extract text from chunks
    texts = [chunk.page_content for chunk in chunks]

    # Convert text into embeddings
    embeddings = model.encode(texts)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    return embeddings, chunks


if __name__ == "__main__":
    create_embeddings()
