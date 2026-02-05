from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import json
from fastapi.middleware.cors import CORSMiddleware

from llm import optimize_resume

app = FastAPI(title="AI Job Assistant API", version="0.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # لاحقًا نقفلها على دومين lovable.dev ودومينك
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class OptimizeResumeRequest(BaseModel):
    resume_text: str = Field(..., min_length=50, description="Raw resume text")
    job_title: str = Field(..., min_length=2, description="Target job title")
    language: str = Field(default="ar", description="Output language: ar or en")
    strict_json: bool = True

class OptimizeResumeStructured(BaseModel):
    summary_points: list[str]
    optimized_resume: str
    suggestions: list[str]

class BuildResumeProfile(BaseModel):
    full_name: str
    email: str
    phone: str | None = None
    city: str | None = None
    education: str
    experience: str | None = ""
    skills: str
    certificates: str | None = ""
    projects: str | None = ""

class BuildResumeRequest(BaseModel):
    profile: BuildResumeProfile
    target_job_title: str = Field(..., min_length=2)
    language: str = Field(default="ar", description="Output language: ar or en")

class BuildResumeResponse(BaseModel):
    resume_text: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/optimize-resume", response_model=OptimizeResumeStructured)
def optimize(req: OptimizeResumeRequest):
    try:
        out_text = optimize_resume(req.resume_text, req.job_title, req.language)

        # 1) Parse JSON text -> dict
        try:
            data = json.loads(out_text)
        except json.JSONDecodeError:
            # النموذج أرجع نص غير JSON
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "MODEL_OUTPUT_NOT_JSON",
                    "hint": "The model did not return valid JSON.",
                    "raw_output_preview": out_text[:500]
                }
            )

        # 2) Validate structure (Pydantic)
        try:
            validated = OptimizeResumeStructured(**data)
        except Exception as ve:
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "MODEL_OUTPUT_INVALID_SCHEMA",
                    "hint": "JSON returned but does not match required schema.",
                    "validation_error": str(ve),
                    "raw_data_preview": {k: data.get(k) for k in list(data.keys())[:10]}
                }
            )

        return validated

    except HTTPException:
        raise
    except Exception as e:
        # هذا يمسك 429 وغيرها ويعرضها بشكل واضح
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/build-resume", response_model=BuildResumeResponse)
def build_resume(req: BuildResumeRequest):
    # Mock-first (بدون LLM)
    p = req.profile

    if req.language == "en":
        resume_text = f"""Name: {p.full_name}
Email: {p.email}
Phone: {p.phone or ""}
City: {p.city or ""}

Target Role: {req.target_job_title}

Professional Summary:
Motivated candidate seeking {req.target_job_title}. Skilled in {p.skills}.

Education:
{p.education}

Experience:
{p.experience or "N/A"}

Projects:
{p.projects or "N/A"}

Certificates:
{p.certificates or "N/A"}

Skills:
{p.skills}
"""
    else:
        resume_text = f"""الاسم: {p.full_name}
البريد: {p.email}
الجوال: {p.phone or ""}
المدينة: {p.city or ""}

الوظيفة المستهدفة: {req.target_job_title}

الملخص المهني:
مرشح/ـة يسعى/تسعى إلى وظيفة {req.target_job_title} ويتمتع/تتمتع بمهارات في: {p.skills}.

التعليم:
{p.education}

الخبرات:
{p.experience or "لا يوجد"}

المشاريع:
{p.projects or "لا يوجد"}

الشهادات:
{p.certificates or "لا يوجد"}

المهارات:
{p.skills}
"""

    return {"resume_text": resume_text}
