import base64
import json
import logging
from groq import Groq
from .config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Groq client
client = Groq(api_key=config.GROQ_API_KEY)

def encode_image(image_file):
    """Encodes the image file to base64 string."""
    return base64.b64encode(image_file.read()).decode('utf-8')

def analyze_image_with_groq(image_file, filename: str) -> dict:
    """
    Orchestrates a 2-step validation process:
    1. Initial Analysis: Generates base validation results.
    2. Verification Review: Critiques the initial results to reduce false positives.
    """
    # Helper to clean JSON string using regex for better stability
    import re
    def clean_json(content):
        # Match the first opening brace and the last closing brace
        match = re.search(r'(\{.*\})', content, re.DOTALL)
        if match:
             return match.group(1)
        return content

    try:
        # Reset file pointer and encode once
        image_file.seek(0)
        base64_image = encode_image(image_file)
        
        # --- STEP 1: INITIAL ANALYSIS ---
        prompt_v1 = """You are an AI garment dataset quality validator.

Analyze the uploaded image strictly based on the following checks. 

CRITICAL: You must be extremely strict about HUMAN PRESENCE and FULL VISIBILITY.
1. Verify resolution is at least 500x500.
2. Check if image is sharp and not blurry.
3. Detect if exactly one garment is visible.
4. Verify garment is properly framed and centered.
5. Confirm garment is present.
6. Confirm NO multiple garments are visible.

7. Verify Human Presence Logic:
   - ACCEPTABLE: A person/model WEARING the garment.
   - REJECT: Hands holding the garment (without wearing it), random fingers at the edges, shopkeepers holding it up.
   - REJECT: If the person is only partially visible in a way that looks accidental (e.g. just a leg or arm).
   - "no_human_parts" flag in JSON -> This key MUST remain "no_human_parts". Its MEANING is: "no_unacceptable_human_presence". 
     - Set to TRUE if the image is clean OR has a model wearing it. 
     - Set to FALSE if hands/fingers are holding it.

8. Verify FULL GARMENT VISIBILITY. The entire garment must be visible in the frame. 
   - REJECT if the sleeves are cut off.
   - REJECT if the bottom hem is cut off.
   - REJECT if the neck is cut off.
   - The whole item must be inside the image borders.

Return ONLY valid JSON in this exact format.
IMPORTANT: Ensure "analysis_logs" is a single string with no unescaped double quotes. Use single quotes inside the string if needed.

{
"analysis_logs": "Step-by-step: 1. Resolution... 2. Sharpness... 3. Garment is [flat lay / worn by model]... 4. Human interaction is [wearing / holding]...",
"min_resolution": true/false,
"blur_check": true/false,
"garment_detected": true/false,
"framing_correct": true/false,
"no_garment_issue": true/false,
"single_garment": true/false,
"no_human_parts": true/false,
"full_garment_visible": true/false,
"confidence_score": 0-100,
"failure_reasons": ["reason1", "reason2"]
}

CRITICAL INSTRUCTIONS FOR ACCURACY:
- "full_garment_visible": If ANY part of the cloth touches the edge of the image, mark as FALSE.
- "no_human_parts": 
  - TRUE if: Ghost mannequin, Flat lay, OR Model WEARING the cloth perfectly.
  - FALSE if: Hands holding the cloth, Fingers visible at edges, Random people in background.

SCORING RULES:
- If ALL checks are TRUE -> Score must be 90-100.
- If ANY check is FALSE -> Score must be 0-50.

Be extremely pessimistic about CROPPING and HANDS HOLDING.
Be accepting of MODELS WEARING the cloth.
Do not return anything except JSON."""

        completion_v1 = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_v1},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            model=config.GROQ_MODEL,
            temperature=0,
        )
        result_v1_str = clean_json(completion_v1.choices[0].message.content)
        # Parse checks for Step 2 usage (optional, but good for logging)
        logger.info(f"Initial Analysis: {result_v1_str}")
        
        # --- STEP 2: VERIFICATION (Double Check) ---
        prompt_v2 = f"""You are a Senior Quality Assurance Auditor. 
Your job is to verify the analysis of a junior validator.

Here is the image and the junior validator's analysis:
{result_v1_str}

CRITICALLY REVIEW the image again.
- If the image is GOOD (Clear, single garment, full visibility, OR model wearing it nicely), CONFIRM the analysis.
- If the image is BAD (Blurry, cropped, hands holding the cloth), OVERRULE them.

Be STRICT but FAIR.
1. Skimpy/Cropped garments? REJECT if sleeves/hem/neck are cut off.
2. Human presence? 
   - REJECT if: Hands holding the cloth (not wearing it).
   - ACCEPT if: Model is WEARING the garment.
3. Background clutter?

Return the FINAL VALIDATED JSON in the exact same format.
IMPORTANT: Ensure "analysis_logs" is a single string with no unescaped double quotes.

SCORING RULES:
- If VALIDATION FAILS (any false) -> Score must be < 50.
- If VALIDATION PASSES (all true) -> Score must be > 90.
"""

        completion_v2 = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_v2},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            model=config.GROQ_MODEL,
            temperature=0,
        )
        
        final_result_str = clean_json(completion_v2.choices[0].message.content)
        logger.info(f"Verified Analysis: {final_result_str}")
        
        return json.loads(final_result_str)

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON from Groq response: {e}")
        return {
             "min_resolution": False,
             "blur_check": False,
             "garment_detected": False,
             "framing_correct": False,
             "no_garment_issue": False,
             "single_garment": False,
             "no_human_parts": False,
             "full_garment_visible": False,
             "analysis_logs": "JSON Parsing Failed",
             "confidence_score": 0,
             "failure_reasons": ["Invalid JSON response from model", str(e)]
        }
    except Exception as e:
        logger.error(f"Groq API error: {e}")
        raise e
