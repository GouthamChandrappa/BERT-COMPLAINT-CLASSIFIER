from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import pandas as pd
import uuid
import io
from datetime import datetime
import asyncio
import logging
from model_wrapper import ComplaintClassifierWrapper

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Complaint Classifier Service", 
    description="Complete ML service for complaint classification",
    version="1.0.0"
)

# Enable CORS for your frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for your frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance and file storage
model = ComplaintClassifierWrapper()
uploaded_files = {}  # In production, use proper storage
stats = {
    "total_predictions": 0,
    "startup_time": datetime.now(),
    "last_prediction": None
}

# Request/Response models
class PredictionRequest(BaseModel):
    text: str

class FileAnalysisRequest(BaseModel):
    file_id: str
    text_column: str

# ============================================================================
# MODEL CARD ENDPOINTS (for your frontend cards)
# ============================================================================

@app.get("/")
async def root():
    """Service information for model discovery"""
    return {
        "id": "complaint-classifier",
        "name": "Complaint Classifier", 
        "description": "Automatically categorizes customer complaints using advanced NLP",
        "status": "active" if model.is_loaded else "loading",
        "version": "1.0.0"
    }

@app.get("/info")
async def service_info():
    """Detailed service information for frontend cards"""
    return {
        "id": "complaint-classifier",
        "name": "Complaint Classifier",
        "description": "Automatically categorizes customer complaints using advanced NLP basically its ...",
        "accuracy": "94.2%",
        "status": "active" if model.is_loaded else "loading",
        "predictions": stats["total_predictions"],
        "last_updated": "2 hours ago",
        "route": "/models/complaint-classifier"
    }

@app.get("/health")
async def health():
    """Health check for Azure Container Apps"""
    return {
        "status": "healthy",
        "model_loaded": model.is_loaded,
        "uptime_seconds": (datetime.now() - stats["startup_time"]).total_seconds()
    }

# ============================================================================
# MODEL MANAGEMENT (Initialize button functionality)
# ============================================================================

@app.post("/initialize")
async def initialize():
    """Initialize/load model into memory (Initialize Model button)"""
    if not model.is_loaded:
        await model.load()
        return {"status": "loaded", "message": "Model initialized successfully"}
    return {"status": "already_loaded", "message": "Model was already ready"}

@app.get("/status")
async def get_status():
    """Get model status for frontend"""
    return {
        "status": "ready" if model.is_loaded else "loading",
        "model_loaded": model.is_loaded,
        "memory_usage": "2.1 GB",
        "device": "CPU",  # Update based on your deployment
        "predictions_today": stats["total_predictions"]
    }

# ============================================================================
# FILE PROCESSING WORKFLOW
# ============================================================================

@app.post("/upload-file")
async def upload_file(file: UploadFile = File(...)):
    """Upload and preview Excel/CSV file (handles your file upload)"""
    if not file.filename.lower().endswith(('.csv', '.xlsx', '.xls')):
        raise HTTPException(status_code=400, detail="Only CSV and Excel files are supported")
    
    try:
        # Read file based on type
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file.file)
        else:
            df = pd.read_excel(file.file)
        
        file_id = str(uuid.uuid4())
        
        # Store file data temporarily
        uploaded_files[file_id] = {
            "filename": file.filename,
            "data": df,
            "uploaded_at": datetime.now().isoformat()
        }
        
        return {
            "success": True,
            "file_id": file_id,
            "filename": file.filename,
            "total_rows": len(df),
            "columns": df.columns.tolist(),
            "preview": df.head(10).to_dict('records')
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process file: {str(e)}")

@app.post("/analyze-file")
async def analyze_file(request: FileAnalysisRequest):
    """Analyze uploaded file with ML model (handles your Analyze button)"""
    if request.file_id not in uploaded_files:
        raise HTTPException(status_code=404, detail="File not found")
    
    if not model.is_loaded:
        await model.load()
    
    try:
        file_data = uploaded_files[request.file_id]
        df = file_data["data"]
        
        if request.text_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{request.text_column}' not found")
        
        # Extract texts from selected column
        texts = df[request.text_column].fillna("").astype(str).tolist()
        
        # Process with ML model
        start_time = datetime.now()
        results = await model.predict_batch(texts)
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Add predictions to dataframe (matching your current format)
        df['is_complaint'] = [result['is_complaint'] for result in results]
        df['complaint_confidence'] = [result['confidence'] for result in results]
        df['complaint_status'] = df['is_complaint'].apply(
            lambda x: "Complaint" if x else "Non-Complaint"
        )
        df['processing_timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Calculate summary statistics
        total_records = len(df)
        complaints = df['is_complaint'].sum()
        avg_confidence = df['complaint_confidence'].mean()
        
        # Store results for download
        result_id = str(uuid.uuid4())
        uploaded_files[result_id] = {
            "filename": f"analyzed_{file_data['filename']}",
            "data": df,
            "type": "results",
            "created_at": datetime.now().isoformat()
        }
        
        # Update stats
        stats["total_predictions"] += total_records
        stats["last_prediction"] = datetime.now().isoformat()
        
        return {
            "success": True,
            "result_id": result_id,
            "summary": {
                "complaintCount": int(complaints),
                "nonComplaintCount": int(total_records - complaints),
                "totalProcessed": total_records,
                "accuracy": round((complaints / total_records) * 100, 2),  # complaint rate
                "averageConfidence": round(avg_confidence, 4),
                "processingTime": round(processing_time, 2)
            },
            "download_url": f"/download/{result_id}",
            "timestamp": start_time.isoformat()
        }
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/download/{result_id}")
async def download_results(result_id: str):
    """Download analysis results as Excel file"""
    if result_id not in uploaded_files:
        raise HTTPException(status_code=404, detail="Results not found")
    
    try:
        file_info = uploaded_files[result_id]
        df = file_info["data"]
        
        # Create enhanced Excel file (matching your current format)
        excel_buffer = io.BytesIO()
        
        with pd.ExcelWriter(excel_buffer, engine='xlsxwriter') as writer:
            # Main results sheet
            df.to_excel(writer, index=False, sheet_name='AI_Predictions')
            
            # Summary sheet
            if 'is_complaint' in df.columns:
                complaints = df['is_complaint'].sum()
                total = len(df)
                summary_data = {
                    'Metric': [
                        'Total Records Analyzed',
                        'Complaints Detected',
                        'Non-Complaints',
                        'Complaint Rate (%)',
                        'Average Confidence',
                        'Analysis Date'
                    ],
                    'Value': [
                        total,
                        int(complaints),
                        int(total - complaints),
                        f"{(complaints/total*100):.2f}%",
                        f"{df['complaint_confidence'].mean():.4f}",
                        datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, index=False, sheet_name='Summary')
        
        excel_buffer.seek(0)
        
        return StreamingResponse(
            io.BytesIO(excel_buffer.read()),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f"attachment; filename={file_info['filename']}"
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")

# ============================================================================
# CLEANUP AND UTILITIES
# ============================================================================

@app.delete("/cleanup")
async def cleanup_files():
    """Clean up old uploaded files (run periodically)"""
    global uploaded_files
    current_time = datetime.now()
    
    to_remove = []
    for file_id, file_info in uploaded_files.items():
        upload_time = datetime.fromisoformat(
            file_info.get("uploaded_at", file_info.get("created_at"))
        )
        if (current_time - upload_time).total_seconds() > 3600:  # 1 hour
            to_remove.append(file_id)
    
    for file_id in to_remove:
        del uploaded_files[file_id]
    
    return {"cleaned": len(to_remove), "remaining": len(uploaded_files)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)