from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import logging
from .validator import process_validation
from .schemas import APIResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Garment Validation API",
    description="API for validating garment images using Groq Vision.",
    version="1.0.0"
)

import os
import shutil
from .config import config

@app.post("/validate-image", response_model=APIResponse)
async def validate_image(file: UploadFile = File(...)):
    """
    Endpoint to validate an uploaded garment image.
    
    - **file**: The image file to validate (jpg, jpeg, png). Max size 5MB.
    """
    try:
        logger.info(f"Received validation request for file: {file.filename}")
        result = await process_validation(file)
        
        # Save file if acceptable
        if result.status == "ACCEPTABLE":
            os.makedirs(config.VALID_IMAGES_DIR, exist_ok=True)
            file_path = os.path.join(config.VALID_IMAGES_DIR, file.filename)
            
            # Reset cursor to beginning of file to read again
            file.file.seek(0)
            
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            logger.info(f"Image saved to {file_path}")
            
        return result
    except HTTPException as e:
        logger.warning(f"Validation failed with HTTP error: {e.detail}")
        raise e
    except Exception as e:
        logger.error(f"Unexpected error during validation: {e}")
        return JSONResponse(
            status_code=500,
            content={"status": "ERROR", "score": 0, "reasons": ["Internal server error", str(e)]}
        )

@app.get("/")
async def root():
    return {"message": "Garment Validation API is running. Use POST /validate-image to validate images."}
