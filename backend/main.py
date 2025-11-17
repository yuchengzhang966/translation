from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import docx
import pdfplumber
from io import BytesIO
from pydantic import BaseModel
from rag_engine import index_document, chat_about_document
from rag_engine import get_full_document

app = FastAPI()

# Allow React to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DOCUMENTS = {0: "This is a sample document."}
# ==========================================================
# ROOT
# ==========================================================
@app.get("/")
async def root():
    return {"message": "Welcome to the Document Processing API"}


# ==========================================================
# GET ALL DOCUMENTS
# ==========================================================
@app.get("/getone/{document_id}")
async def get_one(document_id: int):
    text = get_full_document(document_id)
    return {"document": text}





# ==========================================================
# UPLOAD
# ==========================================================
@app.post("/upload")
async def upload(
    text: str = Form(None),
    file: UploadFile = File(None)
):
    # text first
    if text:
        doc_id = len(DOCUMENTS) + 1
        DOCUMENTS[doc_id] = text
        # index into Chroma
        index_document(doc_id, text)
        return {"document_id": doc_id, "text": text}

    if file:
        doc_id = len(DOCUMENTS) + 1
        contents = await extract_text(file)
        DOCUMENTS[doc_id] = contents
        # index into Chroma
        index_document(doc_id, contents)
        return {"document_id": doc_id, "text": contents}

    return {"error": "Please provide text or file."}


async def extract_text(file: UploadFile):
    name = file.filename.lower()

    # --- txt / md ---
    if name.endswith(".txt") or name.endswith(".md"):
        return (await file.read()).decode("utf-8", errors="ignore")

    # --- docx ---
    if name.endswith(".docx"):
        content = await file.read()
        try:
            file_bytes = BytesIO(content)
            doc = docx.Document(file_bytes)
            return "\n".join([p.text for p in doc.paragraphs])
        except Exception as e:
            return f"Error reading docx: {str(e)}"

    # --- pdf ---
    if name.endswith(".pdf"):
        try:
            file.file.seek(0)
            with pdfplumber.open(file.file) as pdf:
                return "\n".join([(page.extract_text() or "") for page in pdf.pages])
        except Exception as e:
            return f"Error reading pdf: {str(e)}"

    # --- unsupported ---
    return None

# ==========================================================
# SUMMARIZE
# ==========================================================

from summarizer import summarize_document

class SummarizeRequest(BaseModel):
    document_id: int
    target_language: str = "Chinese"

@app.post("/summarize")
async def summarize(req: SummarizeRequest):
    doc_id = req.document_id
    if doc_id not in DOCUMENTS:
        return {"error": "Document not found"}

    text = DOCUMENTS[doc_id]
    summary = summarize_document(
        text=text,
        target_language=req.target_language,
        model="deepseek-chat",
        max_chars=4000
    )
    return {"summary": summary}


# ==========================================================
# TRANSLATE
# ==========================================================
""" def translate_document(
    lang: str,
    text: str,
    max_chars: int = 3000,
    overlap_chars: int = 300,
    glossary: Dict[str, str] = None,
) -> str: """

from translator import translate_document, GLOSSARY

class TranslateRequest(BaseModel):
    document_id: int
    target_language: str = "Chinese"

@app.post("/translate")
async def translate(req: TranslateRequest):
    doc_id = req.document_id
    lang=req.target_language
    if doc_id not in DOCUMENTS:
        return {"error": "Document not found"}

    text = DOCUMENTS[doc_id]

    translated_text = translate_document(
        lang =lang,
        text=text,
        model="deepseek-chat",
        max_chars=3000,
        overlap_chars=300,
        glossary=GLOSSARY
    )

    return {
        "translation": translated_text[0:200]
    }


from pydantic import BaseModel
from rag_engine import chat_about_document

class ChatRequest(BaseModel):
    document_id: int
    query: str

@app.post("/chat")
async def chat(req: ChatRequest):
    answer = chat_about_document(req.query, req.document_id)
    return {"answer": answer}
