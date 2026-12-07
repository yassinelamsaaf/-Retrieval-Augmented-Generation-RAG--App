
from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


# Ollama configuration
OLLAMA_URL = "http://localhost:11434"

# Embedding model
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

# Persistent Chroma directory
CHROMA_DIR = Path("chroma")


def get_embeddings():

    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL
    )


def create_vectorstore(rows, collection_name):

    documents = []

    for passage_id, row in enumerate(rows):

        documents.append(
            Document(
                page_content=row["text"],
                metadata={
                    "filename": row["filename"],
                    "page": row["page"],
                    "passage_id": passage_id
                }
            )
        )

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=get_embeddings(),
        collection_name=collection_name,
        persist_directory=str(CHROMA_DIR)
    )

    return vectorstore


def get_vectorstore(collection_name):

    return Chroma(
        collection_name=collection_name,
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embeddings()
    )
