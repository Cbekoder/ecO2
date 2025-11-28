import torch
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, HTTPException
from io import BytesIO
from PIL import Image

# --- MOCK DEPENDENCIES (Replace with actual implementations from app/model.py and app/utils.py) ---
# NOTE: In a real environment, you would keep your app.model and app.utils files separate.
# These stubs are included here to make the primary script self-contained and runnable for demonstration.

class MockModel(torch.nn.Module):
    """A dummy model class for demonstration."""
    def __init__(self, num_classes):
        super().__init__()
        # Simulates a pre-trained model returning random scores
        self.num_classes = num_classes

    def forward(self, x):
        # Return random logits corresponding to the number of classes
        return torch.randn(x.size(0), self.num_classes)

def load_model(path: str, model_type: str):
    """Mocks the model loading process."""
    print(f"Loading model from: {path} (Type: {model_type})...")
    # In a real app, this is where you would load the state dict and architecture
    if model_type == 'plant_or_not':
        return MockModel(num_classes=2).to(DEVICE)
    elif model_type == 'main':
        return MockModel(num_classes=36).to(DEVICE)
    return None

def transform_image(image_bytes: bytes) -> torch.Tensor:
    """Mocks the image transformation process."""
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        # In a real app, you would apply transforms (Resize, ToTensor, Normalize)
        # Here, we return a mock tensor of a standard size (e.g., 1x3x224x224)
        return torch.randn(1, 3, 224, 224)
    except Exception as e:
        print(f"Image transformation error: {e}")
        raise ValueError("Invalid image file or format.")

# --- CONFIGURATION ---

class Config:
    PLANT_OR_NOT_MODEL_PATH = "plant_or_not_best_model.pth"
    MAIN_MODEL_PATH = "resnet50_best_model.pth"
    # Classes: 0: not_plant, 1: plant
    PLANT_OR_NOT_CLASSES = ["not_plant", "plant"]
    # 36 main classes (e.g., 1 to 36 for different species)
    MAIN_CLASSES = [str(i) for i in range(1, 37)]
    HIGH_CONFIDENCE_THRESHOLD = 98.0 # In percent

# --- INITIALIZATION ---

# Set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load models globally (only once at startup)
try:
    PLANT_OR_NOT_MODEL = load_model(Config.PLANT_OR_NOT_MODEL_PATH, 'plant_or_not')
    MAIN_MODEL = load_model(Config.MAIN_MODEL_PATH, 'main')
    PLANT_OR_NOT_MODEL.eval()
    MAIN_MODEL.eval()
except Exception as e:
    # Exit if models fail to load
    print(f"FATAL: Failed to load models. Error: {e}")
    exit(1)


# FastAPI application instance
app = FastAPI(
    title="Plant Disease Classification API",
    description="A two-stage classification service: first checking if the image is a plant, then classifying the plant type/health status."
)

# --- CORE PREDICTION LOGIC ---

async def run_two_stage_prediction(image_bytes: bytes):
    """Handles the full two-stage prediction process."""
    try:
        # 1. Image Preprocessing
        img_tensor = transform_image(image_bytes).to(DEVICE)

        # 2. Stage 1: Plant or Not
        with torch.no_grad():
            output_not = PLANT_OR_NOT_MODEL(img_tensor)
            probs_not = F.softmax(output_not, dim=1).squeeze().tolist()

        # The 'plant' class is index 1, 'not_plant' is index 0
        plant_prob = probs_not[1]
        not_plant_prob = probs_not[0]

        if plant_prob <= not_plant_prob:
            # If confidence in 'not_plant' is higher or equal
            return {
                "is_plant": False,
                "confidence_plant": round(plant_prob * 100, 2),
                "confidence_not_plant": round(not_plant_prob * 100, 2),
                "classification_result": -1, # Original sentinel value for Not Plant
                "message": "The uploaded image is classified as 'not a plant'."
            }

        # 3. Stage 2: Main Classification
        with torch.no_grad():
            output_main = MAIN_MODEL(img_tensor)
            probs_main = F.softmax(output_main, dim=1).squeeze().tolist()

        # Map results to class names
        results = {
            Config.MAIN_CLASSES[i]: round(probs_main[i] * 100, 2)
            for i in range(len(Config.MAIN_CLASSES))
        }

        # Check for high confidence result
        high_confidence_results = {
            cls_name: prob for cls_name, prob in results.items()
            if prob >= Config.HIGH_CONFIDENCE_THRESHOLD
        }

        if high_confidence_results:
            # Return the highest confidence class among those exceeding the threshold
            best_class = max(high_confidence_results, key=high_confidence_results.get)
            best_prob = high_confidence_results[best_class]
            return {
                "is_plant": True,
                "confidence_plant": round(plant_prob * 100, 2),
                "classification_result": int(best_class), # Convert class name back to int
                "confidence_percentage": best_prob,
                "message": f"High confidence prediction for class {best_class}."
            }
        else:
            # Return 0 if no class meets the high confidence threshold
            # Optionally, return top 3 for debug/low-confidence analysis
            sorted_results = sorted(results.items(), key=lambda item: item[1], reverse=True)
            top_3 = dict(sorted_results[:3])

            return {
                "is_plant": True,
                "confidence_plant": round(plant_prob * 100, 2),
                "classification_result": 0, # Original sentinel value for Low Confidence
                "top_predictions": top_3,
                "message": "Low confidence in specific classification. Check top predictions."
            }

    except ValueError as e:
        # Catch errors from transform_image (invalid file)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Catch unexpected model or processing errors
        print(f"Prediction failed due to internal error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")

# --- API ENDPOINT ---

@app.post("/predict/")
async def predict_endpoint(file: UploadFile = File(..., description="Image file to classify.")):
    """
    Performs a two-stage prediction on the uploaded image.

    Stage 1: Determines if the image contains a plant (returns -1 if not a plant).
    Stage 2: Classifies the plant into one of 36 categories (returns the class ID, or 0 if confidence is too low).
    """
    image_bytes = await file.read()
    return await run_two_stage_prediction(image_bytes)

# --- HEALTH CHECK (Optional but recommended) ---

@app.get("/health/")
def health_check():
    """Check if the API and models are running."""
    return {"status": "ok", "device": str(DEVICE), "models_loaded": True}