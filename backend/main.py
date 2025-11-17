from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import docx
import pdfplumber
from io import BytesIO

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

@app.post("/")
async def root():
    return {"message": "Welcome to the Document Processing API"}

@app.get("/getall")
async def getall():
    return {"documents": DOCUMENTS}


@app.post("/upload")
async def upload(
    text: str = Form(None),               # optional text field
    file: UploadFile = File(None)         # optional file upload
):
    # case 1 — file provided
    if text:
        id = str(len(DOCUMENTS) + 1)
        DOCUMENTS[id] = text
        return {"document_id": id, "text": text}
    if file:
        id = str(len(DOCUMENTS) + 1)
        contents = await extract_text(file)
        DOCUMENTS[id] = contents
        return {"document_id": id, "text": contents}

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

#----------------------summarize--------------------------
from summarizer import summarize_document
from pydantic import BaseModel

class SummarizeRequest(BaseModel):
    document_id: int
    target_language: str = "Chinese"  # default, can be "English" etc.


@app.post("/summarize")
async def summarize(req: SummarizeRequest):
    doc_id = req.document_id
    target_language = req.target_language

    if doc_id not in DOCUMENTS:
        return {"error": f"document_id {doc_id} not found"}

    text = DOCUMENTS[doc_id]

    summary = summarize_document(
        text=text,
        target_language=target_language,
        model="deepseek-chat",
        max_chars=4000,
    )

    return {"summary": summary}


#----------------------translate--------------------------
from translator import translate_document, GLOSSARY

""" def translate_document(
    text: str,
    max_chars: int = 3000,
    overlap_chars: int = 300,
    glossary: Dict[str, str] = None,
) -> str: """

@app.post("/translate")
async def translate(payload: dict):
    print(DOCUMENTS)
    text = DOCUMENTS[payload["document_id"]]
    lang = payload["lang"]

    model = "deepseek-chat"   # or your chosen model
    translated = translate_document(
        lang=lang,
        text=text,
        max_chars=3000,
        overlap_chars=300,
        glossary=GLOSSARY
    )

    return {"translation": f"[Translated to {lang}] {translated[:200]}..."}


#----------------------chat--------------------------
from chat_engine import index_document, chat_about_document

@app.post("/chat")
async def chat(payload: dict):
    doc_id = payload["document_id"]
    query = payload["query"]

    answer = chat_about_document(query, doc_id)
    return {"answer": answer}