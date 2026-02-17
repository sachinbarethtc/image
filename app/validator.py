from fastapi import UploadFile, HTTPException
from PIL import Image
import io
from .config import config
from .groq_client import analyze_image_with_groq
from .schemas import ValidationResult, APIResponse

async def validate_image_file(file: UploadFile) -> list[str]:
    """
    Performs initial local validation on the image file.
    Checks file size, format, and dimensions.
    Returns a list of error reasons. An empty list means valid.
    """
    errors = []
    
    # 1. Check file size
    file_size = 0
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)
    
    if file_size > config.MAX_FILE_SIZE_BYTES:
        errors.append("File too large. Max size is 5MB.")

    # 2. Check file format (extension)
    filename = file.filename
    if not filename:
         errors.append("Filename is missing.")
    else:     
        extension = filename.split(".")[-1].lower()
        if extension not in config.ALLOWED_EXTENSIONS:
            errors.append("Invalid file type. Only jpg, jpeg, png are allowed.")

    # 3. Check image validity and dimensions using Pillow
    # Only proceed if previous checks passed, to avoid crashing PIL on bad files
    if not errors:
        try:
            image = Image.open(file.file)
            image.verify() # Verify it's an image
            
            # Reopen because verify() can close the file pointer or make it unusable
            file.file.seek(0)
            image = Image.open(file.file)
            
            width, height = image.size
            if width < config.MIN_RESOLUTION[0] or height < config.MIN_RESOLUTION[1]:
                 errors.append(f"Image resolution too low. Minimum required is {config.MIN_RESOLUTION[0]}x{config.MIN_RESOLUTION[1]}.")
                 
            # Reset file pointer for Groq upload
            file.file.seek(0)
            
        except Exception:
            errors.append("Invalid image file or currupted data.")
            
    return errors

async def process_validation(file: UploadFile) -> APIResponse:
    """
    Orchestrates the validation process.
    """
    # 1. Local Validation
    local_errors = await validate_image_file(file)
    if local_errors:
        return APIResponse(
            status="NOT ACCEPTABLE",
            score=0,
            reasons=local_errors
        )
    
    # 2. Groq AI Analysis
    groq_result_dict = analyze_image_with_groq(file.file, file.filename)
    
    # Map dictionary to Pydantic model for validation
    try:
        validation_result = ValidationResult(**groq_result_dict)
    except Exception as e:
         # Fallback if Groq returns valid JSON but missing fields
         return APIResponse(
            status="NOT ACCEPTABLE",
            score=0,
            reasons=["Internal validation error: Model response schema mismatch.", str(e)]
        )

    # 3. Determine Status
    # All boolean checks must be True
    # 3. Determine Status
    # All boolean checks must be True
    all_passed = all([
        validation_result.min_resolution,
        validation_result.blur_check,
        validation_result.garment_detected,
        validation_result.framing_correct,
        validation_result.no_garment_issue,
        validation_result.single_garment,
        validation_result.no_human_parts,
        validation_result.full_garment_visible
    ])

    if all_passed:
        return APIResponse(
            status="ACCEPTABLE",
            score=validation_result.confidence_score,
            reasons=[],
            analysis_logs=validation_result.analysis_logs
        )
    else:
        # Collect reasons. We combine model-provided reasons with generated ones to ensure completeness.
        reasons = list(validation_result.failure_reasons)
        
        # Helper to add reason if not already present (simple deduplication)
        def add_reason(msg):
            if msg not in reasons:
                reasons.append(msg)

        if not validation_result.min_resolution: add_reason(f"Resolution below {config.MIN_RESOLUTION[0]}x{config.MIN_RESOLUTION[1]}")
        if not validation_result.blur_check: add_reason("Image is blurry")
        if not validation_result.garment_detected: add_reason("No garment detected")
        if not validation_result.framing_correct: add_reason("Garment not properly framed/centered")
        if not validation_result.no_garment_issue: add_reason("Garment has issues (e.g. damaged, stained, or irregular)")
        if not validation_result.single_garment: add_reason("Multiple garments or no garment visible")
        if not validation_result.no_human_parts: add_reason("Unacceptable human presence (hands holding cloth, etc.). Models wearing the garment are allowed.")
        if not validation_result.full_garment_visible: add_reason("Garment is cropped or incomplete. Full garment must be visible.")
            
        return APIResponse(
            status="NOT ACCEPTABLE",
            score=validation_result.confidence_score,
            reasons=reasons,
            analysis_logs=validation_result.analysis_logs
        )
