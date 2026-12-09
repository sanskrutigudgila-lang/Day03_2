from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import hyde
from .config import ROOT
from .store import store

app = FastAPI(title="Healthcare HyDE RAG")


class Query(BaseModel):
    question: str


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    added, errors = [], []
    for f in files:
        try:
            added.append(store.add(f.filename or "upload", await f.read()))
        except Exception as e:
            errors.append({"file": f.filename, "error": str(e)})
    if errors and not added:
        raise HTTPException(400, errors)
    return {"added": added, "errors": errors, "total_chunks": len(store.chunks)}


@app.get("/api/docs")
def docs():
    return {"docs": list(store.docs.values()), "embedder": store.embedder.model_name}


@app.delete("/api/docs/{doc_id}")
def delete_doc(doc_id: str):
    if not store.delete(doc_id):
        raise HTTPException(404, "unknown doc_id")
    return {"deleted": doc_id}


@app.post("/api/query")
def query(q: Query):
    if not q.question.strip():
        raise HTTPException(400, "empty question")
    return hyde.run(q.question.strip())


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(Path(ROOT / "static" / "index.html"))
