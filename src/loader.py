
from langchain_community.document_loaders import PyPDFLoader

# PDF file path
PDF_PATH = "document/machine_learning_quick_guide.pdf"


def load_pdf():

    # Create PDF loader
    loader = PyPDFLoader(PDF_PATH)

    # Load PDF documents
    documents = loader.load()

    print("Total pages:", len(documents))

    return documents


# Test loader
if __name__ == "__main__":

    documents = load_pdf()

    for i, doc in enumerate(documents[:5]):
        print(f"\nPage {i + 1}")
        print(doc.page_content[:500])
