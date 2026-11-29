"""
Vercel Serverless Function & FastAPI Entrypoint.
Provides RESTful endpoints and interactive Web UI for CampusPe Candidate-Job Suitability Engine.
"""

import os
import sys
import io
from pathlib import Path
from typing import Optional, Dict, Any

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Serverless cache redirection to writable /tmp
os.environ.setdefault("HF_HOME", "/tmp/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp/transformers")
os.environ.setdefault("TORCH_HOME", "/tmp/torch")

from fastapi import FastAPI, APIRouter, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from src.predictor import CandidateSuitabilityPredictor
from src.preprocessor import extract_text_from_pdf

app = FastAPI(
    title="CampusPe AI/ML Candidate-Job Suitability API",
    description="Intelligent candidate-job matching engine with ML ensemble, calibrated probabilities, and human expert evaluation.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Enable CORS for browser frontends and external callers
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    import traceback
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal Error: {str(exc)}", "trace": traceback.format_exc()}
    )

# Global lazy model singleton
_predictor: Optional[CandidateSuitabilityPredictor] = None

def get_predictor() -> CandidateSuitabilityPredictor:
    global _predictor
    if _predictor is None:
        _predictor = CandidateSuitabilityPredictor()
    return _predictor


class PredictRequest(BaseModel):
    resume: str = Field(..., description="Resume plain text")
    job_description: str = Field(..., description="Job description plain text")
    include_expert_evaluation: bool = Field(True, description="Whether to include Human-in-the-Loop recruiter evaluation")


# Define API endpoints on a reusable router
router = APIRouter()

@router.get("/health")
def health_check(request: Request = None):
    """Health check endpoint for Vercel deployment verification."""
    headers_dict = dict(request.headers) if request else {}
    return {
        "status": "healthy",
        "service": "CampusPe Candidate-Job Suitability Engine",
        "version": "1.0.0",
        "environment": "serverless" if os.environ.get("VERCEL") else "local",
        "headers": {k: v for k, v in headers_dict.items() if "auth" not in k.lower() and "cookie" not in k.lower()}
    }


@router.post("/predict")
def predict_suitability(payload: PredictRequest):
    """
    Evaluate candidate suitability from JSON text payload.
    Returns:
        Structured evaluation report including matching score, suitability, confidence,
        matched skills, missing requirements, and human expert evaluation.
    """
    if not payload.resume.strip() or not payload.job_description.strip():
        raise HTTPException(status_code=400, detail="Both 'resume' and 'job_description' fields must be non-empty.")

    try:
        predictor = get_predictor()
        result = predictor.predict(
            resume=payload.resume,
            job_description=payload.job_description,
            include_expert_evaluation=payload.include_expert_evaluation
        )
        return result
    except Exception as e:
        import traceback
        return JSONResponse(
            status_code=500,
            content={"detail": f"Prediction error: {str(e)}", "trace": traceback.format_exc()}
        )


@router.post("/predict-upload")
async def predict_with_upload(
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
    job_description: str = Form(...)
):
    """
    Evaluate candidate suitability supporting both PDF resume file upload and raw text.
    """
    final_resume = ""
    if file and file.filename.lower().endswith(".pdf"):
        file_bytes = await file.read()
        try:
            final_resume = extract_text_from_pdf(io.BytesIO(file_bytes))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not extract text from uploaded PDF: {str(e)}")
    elif resume_text and resume_text.strip():
        final_resume = resume_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Please upload a PDF resume or provide resume text.")

    if not job_description or not job_description.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")

    try:
        predictor = get_predictor()
        result = predictor.predict(
            resume=final_resume,
            job_description=job_description.strip(),
            include_expert_evaluation=True
        )
        return result
    except Exception as e:
        import traceback
        return JSONResponse(
            status_code=500,
            content={"detail": f"Prediction error: {str(e)}", "trace": traceback.format_exc()}
        )


# Mount routes at both root and /api to support all Vercel rewrite patterns
app.include_router(router)
app.include_router(router, prefix="/api")

@app.middleware("http")
async def vercel_path_rewrite_middleware(request: Request, call_next):
    """
    Recover the original requested path when Vercel CLI 66+ rewrites the destination to /api/index.py.
    """
    if request.url.path in ("/api/index.py", "/api/index"):
        matched = request.headers.get("x-matched-path")
        if matched and matched not in ("/api/index.py", "/api/index"):
            request.scope["path"] = matched
    return await call_next(request)

@app.post("/api/index.py", include_in_schema=False)
async def vercel_entrypoint_dispatch(request: Request):
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        form = await request.form()
        file = form.get("file")
        resume_text = form.get("resume_text")
        job_description = form.get("job_description")
        return await predict_with_upload(file=file, resume_text=resume_text, job_description=job_description)
    else:
        body = await request.json()
        payload = PredictRequest(**body)
        return predict_suitability(payload)

@app.get("/api/index.py", include_in_schema=False)
def vercel_entrypoint_health(request: Request = None):
    return health_check(request)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(content=b"", media_type="image/x-icon", status_code=204)

@app.get("/api/docs", include_in_schema=False)
async def api_docs_redirect():
    return RedirectResponse(url="/docs")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the interactive web frontend at the root path."""
    for html_file in [ROOT_DIR / "public" / "index.html", Path.cwd() / "public" / "index.html", Path("/var/task/public/index.html")]:
        if html_file.exists():
            with open(html_file, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read(), status_code=200)
    return HTMLResponse(
        content="<h1>CampusPe AI/ML API is Running</h1><p>Visit <a href='/docs'>/docs</a> for Swagger documentation.</p>",
        status_code=200
    )
