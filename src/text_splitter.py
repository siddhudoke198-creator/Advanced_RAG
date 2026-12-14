
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.loader import load_pdf


def split_documents():

    # Load PDF documents
    documents = load_pdf()

    # Create text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    # Split documents into chunks
    chunks = text_splitter.split_documents(documents)

    print("\nTotal chunks:", len(chunks))

    # Display first 5 chunks
    for i, chunk in enumerate(chunks[:5]):
        print(f"\nChunk {i + 1}")
        print(chunk.page_content)

    return chunks


if __name__ == "__main__":
    split_documents()
