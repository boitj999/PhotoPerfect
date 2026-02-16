import io
import torch
import uvicorn
import torchvision.transforms as transforms
from PIL import Image, ImageOps
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

# Import the U-Net blueprint
from model import UNet

app = FastAPI()

# --- CORS Configuration ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Updated Initialization (Optimized for M2) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model = UNet().to(device)

# Load the "Knowledge" from training
try:
    model.load_state_dict(torch.load("photo_perfect_weights.pth", map_location=device))
    model.eval()
    print(f"✅ Success: Model loaded on {device}")
except Exception as e:
    print(f"⚠️ Warning: Could not load weights. Running with random initialization. Error: {e}")

# --- Improved Image Preprocessing ---
# Increased to 512 for better detail while keeping M2 speed snappy
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])

@app.get("/")
def health_check():
    return {"status": "PhotoPerfect Engine Online", "device": str(device)}

@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...)):
    try:
        # 1. Read and Correct Orientation
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image = ImageOps.exif_transpose(image) # Keeps gym selfies upright
        
        # 2. Preprocess
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        # 3. Inference
        with torch.no_grad():
            output = model(input_tensor)
        
        # 4. Post-process
        output_image = output.squeeze(0).cpu().clamp(0, 1)
        output_pil = transforms.ToPILImage()(output_image)
        
        # 5. High-Quality Save
        # quality=95 and subsampling=0 help keep edges sharp
        img_byte_arr = io.BytesIO()
        output_pil.save(img_byte_arr, format='JPEG', quality=95, subsampling=0)
        
        return Response(content=img_byte_arr.getvalue(), media_type="image/jpeg")

    except Exception as e:
        print(f"Error: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)