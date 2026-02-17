import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    MAX_FILE_SIZE_MB = 5
    MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    MIN_RESOLUTION = (500, 500)
    
    # Model configuration
    GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct" 
    
    # Storage configuration
    VALID_IMAGES_DIR = "valid_images" 

config = Config()
