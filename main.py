import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(title="Student Feedback Sentiment Microservice")

# CORS Configuration (Allowing all for demonstration, restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
HF_API_KEY = os.getenv("HF_API_KEY")
HF_MODEL_URL = "https://api-inference.huggingface.co/models/facebook/bart-large-mnli"
CANDIDATE_LABELS = ["Concerns", "Appreciation", "Suggestions"]

# Data Models
class FeedbackBatch(BaseModel):
    feedback: List[str]

class AnalysisResult(BaseModel):
    original_text: str
    label: str
    score: float

async def query_huggingface(text: str):
    """
    Sends a zero-shot classification request to Hugging Face.
    """
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {
        "inputs": text,
        "parameters": {"candidate_labels": CANDIDATE_LABELS}
    }
    
    async with httpx.AsyncClient() as client:
        response = await client.post(HF_MODEL_URL, headers=headers, json=payload)
        
        if response.status_code != 200:
            # Handle model loading or API errors
            raise HTTPException(status_code=response.status_code, detail="Error communicating with AI Model")
            
        return response.json()

@app.post("/analyze", response_model=List[AnalysisResult])
async def analyze_feedback(batch: FeedbackBatch):
    """
    Analyzes a batch of student feedback and classifies them.
    """
    if not HF_API_KEY:
        raise HTTPException(status_code=500, detail="Hugging Face API Key not configured.")

    results = []
    
    # Note: For free tier, we process sequentially to avoid rate limits.
    # For production/paid tiers, use asyncio.gather for parallelism.
    for text in batch.feedback:
        if not text.strip():
            continue
            
        try:
            api_response = await query_huggingface(text)
            
            # The API returns scores and labels. We take the highest score.
            # Response format: {'sequence': '...', 'labels': ['...'], 'scores': [...]}
            top_label = api_response['labels'][0]
            top_score = api_response['scores'][0]
            
            results.append(AnalysisResult(
                original_text=text,
                label=top_label,
                score=top_score
            ))
        except Exception as e:
            # Fallback for individual errors so the whole batch doesn't fail
            results.append(AnalysisResult(
                original_text=text,
                label="Error",
                score=0.0
            ))

    return results

@app.get("/health")
def health_check():
    return {"status": "active"}
