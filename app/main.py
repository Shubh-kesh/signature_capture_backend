from fastapi import FastAPI
from app.api.routes_signature import router as signature_router
from app.logging_config import get_logger
from fastapi.middleware.cors import CORSMiddleware




logger = get_logger("main")
app = FastAPI(title="Signature Capture Service", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # for localhost testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Starting Signature Capture Service...")
app.include_router(signature_router, prefix="/api/signature", tags=["signature"])

@app.get("/")
def root():
    return {"message": "Signature Capture Backend - Running"}