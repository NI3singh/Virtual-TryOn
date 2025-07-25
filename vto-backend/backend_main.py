import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
import shutil
import os
import time
import sys
from PIL import Image
import torch
import io

# --- 1. Project Setup: Add CatVTON to Python Path ---
backend_dir = os.path.dirname(os.path.abspath(__file__))
catvton_path = os.path.join(backend_dir, "CatVTON")
if catvton_path not in sys.path:
    sys.path.insert(0, catvton_path)
    print(f"DEBUG: Added '{catvton_path}' to system path.")

# --- 2. Import necessary modules ---
from model.pipeline import CatVTONPipeline
from model.cloth_masker import AutoMasker
from utils import init_weight_dtype, resize_and_crop, resize_and_padding
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import snapshot_download
from rembg import remove 

# --- Application Setup ---
app = FastAPI(
    title="Virtual Try-On Backend",
    description="This API receives images, removes clothing background, and runs the CAT-VTON model.",
    version="0.6.0", # Version bump for final fix
)

# --- Global Variables & Directories ---
UPLOAD_DIR = "temp_uploads"
OUTPUT_DIR = "results"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

vton_pipeline = None
automasker = None

class AppArgs:
    def __init__(self):
        self.base_model_path = "booksforcharlie/stable-diffusion-inpainting"
        self.resume_path = "zhengchong/CatVTON"
        self.width = 768
        self.height = 1024
        self.mixed_precision = "bf16"
        self.allow_tf32 = True

# --- 3. Model Loading (on application startup) ---
@app.on_event("startup")
def load_model():
    global vton_pipeline, automasker
    args = AppArgs()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Server starting up. Using device: {device}")

    try:
        print("Downloading model snapshots from Hugging Face...")
        repo_path = snapshot_download(repo_id=args.resume_path)
        print(f"Snapshots downloaded to: {repo_path}")

        print("Initializing CatVTONPipeline...")
        # --- FIX 4: Correctly initialize the pipeline using its constructor ---
        # The CatVTONPipeline is custom and doesn't use .from_pretrained()
        vton_pipeline = CatVTONPipeline(
            base_ckpt=args.base_model_path,
            attn_ckpt=repo_path,
            attn_ckpt_version="mix",
            weight_dtype=init_weight_dtype(args.mixed_precision),
            use_tf32=args.allow_tf32,
            device=device,
            # The correct way to disable the safety checker for this pipeline
            skip_safety_check=True 
        )
        print("Pipeline initialized.")

        print("Initializing AutoMasker...")
        automasker = AutoMasker(
            densepose_ckpt=os.path.join(repo_path, "DensePose"),
            schp_ckpt=os.path.join(repo_path, "SCHP"),
            device=device, 
        )
        print("AutoMasker initialized.")
        print("--- Models loaded successfully! Server is ready. ---")

    except Exception as e:
        print(f"FATAL: Could not load models. Error: {e}")
        vton_pipeline = None
        automasker = None

# --- API Endpoints ---
@app.get("/")
def read_root():
    return {"message": "Welcome to the VTON Backend! Models are loaded and ready."}

@app.post("/try-on/")
async def perform_try_on(
    person_image: UploadFile = File(...), 
    cloth_image: UploadFile = File(...), 
    category: str = Form(...)
):
    if not vton_pipeline or not automasker:
        raise HTTPException(status_code=503, detail="AI models are not loaded or ready.")

    print(f"Received request for category: {category}")
    args = AppArgs()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    try:
        timestamp = int(time.time())
        
        # --- Save Person Image ---
        person_filename = f"{timestamp}_{person_image.filename}"
        person_image_path = os.path.join(UPLOAD_DIR, person_filename)
        with open(person_image_path, "wb") as buffer:
            shutil.copyfileobj(person_image.file, buffer)

        # --- Process and Save Clothing Image ---
        cloth_filename_orig = f"{timestamp}_orig_{cloth_image.filename}"
        cloth_path_orig = os.path.join(UPLOAD_DIR, cloth_filename_orig)
        with open(cloth_path_orig, "wb") as buffer:
            shutil.copyfileobj(cloth_image.file, buffer)
        
        print(f"Removing background from cloth image: {cloth_path_orig}")
        with open(cloth_path_orig, 'rb') as i:
            input_bytes = i.read()
            output_bytes = remove(input_bytes)
        
        # --- Standardize background to white ---
        foreground_img = Image.open(io.BytesIO(output_bytes)).convert("RGBA")
        background_img = Image.new("RGBA", foreground_img.size, "WHITE")
        background_img.paste(foreground_img, (0, 0), foreground_img)
        
        cloth_filename_clean = f"{timestamp}_clean.png"
        cloth_path_clean = os.path.join(UPLOAD_DIR, cloth_filename_clean)
        background_img.convert("RGB").save(cloth_path_clean)
        print(f"Clean cloth image with white background saved to: {cloth_path_clean}")

        # --- Continue with the VTON process using the CLEANED images ---
        person_pil = Image.open(person_image_path).convert("RGB")
        cloth_pil = Image.open(cloth_path_clean).convert("RGB")

        person_pil = resize_and_crop(person_pil, (args.width, args.height))
        cloth_pil = resize_and_padding(cloth_pil, (args.width, args.height))

        print("Generating mask with AutoMasker...")
        model_category = "overall" if category == "both" else category
        mask_pil = automasker(person_pil, model_category)['mask']
        
        mask_processor = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)
        mask_pil = mask_processor.blur(mask_pil, blur_factor=9)
        print("Mask generated successfully.")

        print("Starting VTON inference with the pipeline...")
        generator = torch.Generator(device=device).manual_seed(42)
        
        result_image = vton_pipeline(
            image=person_pil,
            condition_image=cloth_pil,
            mask=mask_pil,
            num_inference_steps=50,
            guidance_scale=2.5,
            generator=generator
        )[0]
        print("Inference complete.")

        result_filename = f"result_{timestamp}.png"
        result_image_path = os.path.join(OUTPUT_DIR, result_filename)
        result_image.save(result_image_path)
        print(f"Result saved to: {result_image_path}")

        return FileResponse(result_image_path, media_type="image/png")

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("backend_main:app", host="127.0.0.1", port=8000, reload=True)
