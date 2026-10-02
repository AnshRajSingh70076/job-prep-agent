from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def ingest_resume(user_id: int, pdf_path: str):

    loader = PyMuPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    local_path = f"vectorstore/resume_{user_id}"
    vector_store.save_local(local_path)

    print(f"Saved resume vector store for user {user_id} to {local_path}")


if __name__ == "__main__":
    input_user_id = int(input("Enter user ID: "))
    input_pdf_path = input("Enter path to resume PDF: ")

    ingest_resume(input_user_id, input_pdf_path)
