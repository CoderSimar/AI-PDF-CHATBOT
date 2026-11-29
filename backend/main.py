
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from uuid import uuid4
from pypdf import PdfReader
from io import BytesIO

# Create the FastAPI application.
app = FastAPI(title="AI PDF Chatbot API")

# Allow our React frontend to communicate with FastAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Define the folder where uploaded PDFs will be saved.
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"

# Create the folder if it does not exist.
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Maximum allowed PDF size: 10 MB.
MAX_FILE_SIZE = 10 * 1024 * 1024


# Split text into overlapping chunks.
def split_text_into_chunks(text, chunk_size=1000, overlap=200):
    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# Define the structure of incoming chat messages.
class ChatRequest(BaseModel):
    message: str


# Existing chat endpoint.
@app.post("/api/chat")
def chat(request: ChatRequest):
    user_message = request.message

    # Temporary response until we add actual AI.
    reply = f"You said: {user_message}"

    return {"reply": reply}


# Endpoint to upload a PDF.
@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):

    # Get original filename.
    original_name = file.filename or ""

    # Accept PDF files only.
    if not original_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Read PDF bytes with a size limit.
    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF must be 10 MB or smaller."
        )

    # Check PDF signature.
    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    # Read PDF pages and extract text.
    try:
        pdf_reader = PdfReader(BytesIO(content))
        extracted_text = ""

        for page in pdf_reader.pages:
            page_text = page.extract_text() or ""
            extracted_text += page_text + "\n"

        page_count = len(pdf_reader.pages)

    except Exception as error:
        print("PDF reading error:", repr(error), flush=True)

        raise HTTPException(
            status_code=400,
            detail="Could not read PDF."
        )

    # Generate a unique filename.
    stored_name = f"{uuid4().hex}.pdf"

    # Save original PDF.
    file_path = UPLOAD_DIR / stored_name
    file_path.write_bytes(content)

    # Save extracted text.
    text_path = UPLOAD_DIR / f"{file_path.stem}.txt"
    text_path.write_text(extracted_text, encoding="utf-8")

    # Split extracted text into chunks.
    chunks = split_text_into_chunks(extracted_text)

    # Print total number of chunks.
    print("Total chunks:", len(chunks), flush=True)

    # Return upload result.
    return {
        "message": "PDF uploaded successfully",
        "filename": original_name,
        "file_id": stored_name,
        "size_bytes": len(content),
        "page_count": page_count,
        "extracted_characters": len(extracted_text),
        "chunk_count": len(chunks)
    }


# Existing root endpoint.
@app.get("/")
def read_root():
    return {
        "message": "AI PDF Chatbot Backend is running"
    }
