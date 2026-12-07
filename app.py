
import re
import shutil
import sqlite3

from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from langchain_ollama import ChatOllama

from ingest import ingest_pdf
from embeddings import create_vectorstore, get_vectorstore


app = FastAPI(title="RAG Lab API")

OLLAMA_URL = "http://localhost:11434"

# Chat model installed in Ollama
CHAT_MODEL = "gemma4:e2b"

# Active collection
active_collection = None
active_filename = None

# Local database
DB_PATH = Path("index.db")


def init_db():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS active_index (
                filename TEXT,
                collection_name TEXT
            )
        """)


init_db()


class QuestionRequest(BaseModel):

    question: str
    mode: str = "dense"
    k: int = 4


def get_collection_name(filename):

    name = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)

    return ("rag_" + name.lower())[:60]


@app.get("/")
def home():

    return {"message": "RAG Lab API is running"}


@app.post("/index")
async def index_pdf(file: UploadFile = File(...)):

    global active_collection, active_filename

    original_filename = Path(file.filename or "uploaded.pdf").name

    if not original_filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file")

    if file.size is not None and file.size > 25 * 1024 * 1024:
        raise HTTPException(400, "PDF exceeds 25 MiB")

    temp_path = None

    try:

        # Save the uploaded PDF temporarily
        with NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp:

            shutil.copyfileobj(file.file, temp)
            temp_path = temp.name

        # Extract and split PDF text
        rows = ingest_pdf(temp_path)

        if not rows:
            raise HTTPException(
                400,
                "No extractable PDF text was found"
            )

        # IMPORTANT:
        # Replace temporary filenames with the original filename
        for row in rows:
            row["filename"] = original_filename

        # Generate collection name
        collection_name = get_collection_name(original_filename)

        # IMPORTANT:
        # Delete the previous collection before indexing again
        old_vectorstore = get_vectorstore(collection_name)
        old_vectorstore.delete_collection()

        # Create a fresh vector database collection
        create_vectorstore(rows, collection_name)

        # Update active collection
        active_collection = collection_name
        active_filename = original_filename

        # Save active index information
        with sqlite3.connect(DB_PATH) as conn:

            conn.execute("DELETE FROM active_index")

            conn.execute(
                "INSERT INTO active_index VALUES (?, ?)",
                (original_filename, collection_name)
            )

        return {
            "status": "success",
            "filename": original_filename,
            "passages": len(rows),
            "collection": collection_name
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(500, str(e))

    finally:

        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()


def retrieve_passages(question, k=4):

    global active_collection

    if not active_collection:
        raise HTTPException(409, "No PDF has been indexed")

    vectorstore = get_vectorstore(active_collection)

    results = vectorstore.similarity_search_with_score(
        question,
        k=k
    )

    passages = []

    for rank, (doc, score) in enumerate(results, 1):

        passages.append({
            "source_id": f"S{rank}",
            "filename": doc.metadata["filename"],
            "page": doc.metadata["page"],
            "passage_id": doc.metadata["passage_id"],
            "excerpt": doc.page_content,
            "score": float(score)
        })

    return passages


@app.post("/retrieve")
def retrieve(request: QuestionRequest):

    if request.mode not in ("dense", "hybrid"):
        raise HTTPException(400, "Unsupported retrieval mode")

    passages = retrieve_passages(
        request.question,
        request.k
    )

    return {
        "question": request.question,
        "passages": passages
    }


@app.post("/ask")
def ask(request: QuestionRequest):

    passages = retrieve_passages(
        request.question,
        request.k
    )

    if not passages:
        raise HTTPException(404, "No passages retrieved")

    context = ""

    for passage in passages:

        context += (
            f"\n[{passage['source_id']}]\n"
            f"Filename: {passage['filename']}\n"
            f"Physical PDF page: {passage['page']}\n"
            f"Text: {passage['excerpt']}\n"
        )

    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_URL,
        temperature=0
    )

    prompt = f"""
You are a document question-answering assistant.

Answer the question using ONLY the provided passages.

Rules:
1. Do not invent facts.
2. If the evidence is insufficient, explicitly say that
   the document does not provide the answer.
3. Cite every factual claim using the source ID,
   for example [S1].
4. Do not invent PDF page numbers.
5. Distinguish what the document states from
   information it does not establish.

PASSAGES:
{context}

QUESTION:
{request.question}

ANSWER:
"""

    response = llm.invoke(prompt)

    return {
        "question": request.question,
        "answer": response.content,
        "sources": passages
    }
