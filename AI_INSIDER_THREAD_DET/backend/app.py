"""
FastAPI application for Insider Threat Detection.
Provides REST API endpoints for model prediction and health monitoring.
"""

import os
import sys
import pandas as pd
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from datetime import datetime
import logging
from typing import Dict, Any
import traceback

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.predict import InsiderThreatPredictor, predict_from_dataframe
from src.preprocess import preprocess_dataframe

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Insider Threat Detection API",
    description="API for detecting insider threats using LSTM neural networks",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware with comprehensive configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "https://localhost:3000",
        "https://127.0.0.1:3000",
        "https://localhost:3001",
        "https://127.0.0.1:3001",
        # Add your production frontend URLs here
        # "https://your-frontend-domain.com",
        # "https://your-app.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"],
    allow_headers=[
        "Accept",
        "Accept-Language",
        "Content-Language",
        "Content-Type",
        "Authorization",
        "X-Requested-With",
        "Origin",
        "Access-Control-Request-Method",
        "Access-Control-Request-Headers",
    ],
    expose_headers=["*"],
    max_age=3600,  # Cache preflight response for 1 hour
)

# Global predictor instance
predictor = None

@app.on_event("startup")
async def startup_event():
    """Initialize the predictor on startup."""
    global predictor
    try:
        predictor = InsiderThreatPredictor()
        logger.info("Predictor initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize predictor: {e}")
        predictor = None


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        dict: Health status and system information
    """
    try:
        health_info = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "service": "Insider Threat Detection API",
            "version": "1.0.0"
        }
        
        # Check predictor status
        if predictor is not None:
            model_info = predictor.get_model_info()
            health_info["model"] = {
                "loaded": True,
                "model_exists": model_info.get("model_exists", False),
                "model_type": model_info.get("model_type", "Unknown")
            }
        else:
            health_info["model"] = {
                "loaded": False,
                "error": "Predictor not initialized"
            }
        
        # Check system resources
        try:
            import psutil
            health_info["system"] = {
                "cpu_percent": psutil.cpu_percent(),
                "memory_percent": psutil.virtual_memory().percent,
                "disk_percent": psutil.disk_usage('/').percent if os.name != 'nt' else psutil.disk_usage('C:').percent
            }
        except ImportError:
            health_info["system"] = {
                "note": "psutil not available for system monitoring"
            }
        
        return JSONResponse(content=health_info, status_code=status.HTTP_200_OK)
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            content={
                "status": "unhealthy",
                "timestamp": datetime.now().isoformat(),
                "error": str(e)
            },
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@app.post("/predict")
async def predict_insider_threats(file: UploadFile = File(...)):
    """
    Predict insider threats from uploaded CSV file.
    
    Args:
        file (UploadFile): CSV file containing user activity data
        
    Returns:
        dict: Prediction results with risk scores and summary
    """
    global predictor
    
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Predictor not initialized. Please check server logs."
        )
    
    # Validate file type
    if not file.filename.endswith('.csv'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be a CSV file"
        )
    
    try:
        # Read uploaded file
        logger.info(f"Processing uploaded file: {file.filename}")
        contents = await file.read()
        
        # Convert to pandas DataFrame
        import io
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        logger.info(f"Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
        logger.info(f"Columns: {list(df.columns)}")
        
        # Validate required columns
        required_columns = ['date', 'user', 'action_type', 'resource', 'success_flag']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing required columns: {missing_columns}. Required columns are: {required_columns}"
            )
        
        # Make predictions
        logger.info("Starting prediction process...")
        results = predictor.predict_from_df(df)
        
        # Add metadata to results
        results["upload_metadata"] = {
            "filename": file.filename,
            "file_size_bytes": len(contents),
            "rows_processed": len(df),
            "columns_processed": len(df.columns),
            "prediction_timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Prediction completed successfully for {results['global_summary']['total_users_analyzed']} users")
        
        return JSONResponse(content=results, status_code=status.HTTP_200_OK)
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except pd.errors.EmptyDataError:
        logger.error("Uploaded CSV file is empty")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded CSV file is empty"
        )
    except pd.errors.ParserError as e:
        logger.error(f"CSV parsing error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid CSV format: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Return detailed error information
        error_response = {
            "error": "Prediction failed",
            "message": str(e),
            "timestamp": datetime.now().isoformat(),
            "filename": file.filename if file else "unknown"
        }
        
        return JSONResponse(
            content=error_response,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR
        )


@app.post("/predict-dataframe")
async def predict_from_dataframe_endpoint(data: Dict[str, Any]):
    """
    Predict insider threats from JSON data (alternative to file upload).
    
    Args:
        data (dict): JSON data containing user activity records
        
    Returns:
        dict: Prediction results
    """
    global predictor
    
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Predictor not initialized"
        )
    
    try:
        # Convert JSON data to DataFrame
        if "records" not in data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Data must contain 'records' key with list of activity records"
            )
        
        df = pd.DataFrame(data["records"])
        
        logger.info(f"Processing {len(df)} records from JSON data")
        
        # Validate required columns
        required_columns = ['date', 'user', 'action_type', 'resource', 'success_flag']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing required columns: {missing_columns}"
            )
        
        # Make predictions
        results = predictor.predict_from_df(df)
        
        # Add metadata
        results["upload_metadata"] = {
            "source": "json_data",
            "records_processed": len(df),
            "prediction_timestamp": datetime.now().isoformat()
        }
        
        return JSONResponse(content=results, status_code=status.HTTP_200_OK)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"JSON prediction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.get("/model-info")
async def get_model_info():
    """
    Get information about the loaded model.
    
    Returns:
        dict: Model information
    """
    global predictor
    
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Predictor not initialized"
        )
    
    try:
        model_info = predictor.get_model_info()
        return JSONResponse(content=model_info, status_code=status.HTTP_200_OK)
        
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model info: {str(e)}"
        )


@app.get("/")
async def root():
    """
    Root endpoint with API information.
    
    Returns:
        dict: API information
    """
    return {
        "message": "Insider Threat Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "GET /health": "Health check and system status",
            "POST /predict": "Upload CSV file for threat prediction",
            "POST /predict-dataframe": "Send JSON data for threat prediction",
            "GET /model-info": "Get information about the loaded model"
        }
    }


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        content={"error": "Endpoint not found", "detail": str(exc)},
        status_code=404
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Internal server error: {exc}")
    return JSONResponse(
        content={"error": "Internal server error", "detail": "An unexpected error occurred"},
        status_code=500
    )


if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
