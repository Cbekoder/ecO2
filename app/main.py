from fastapi import FastAPI, UploadFile, File
import torch
import torch.nn.functional as F
from app.model import load_model
from app.utils import transform_image

# FastAPI ilovasini yaratish
app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Modellarni yuklash
plant_or_not_model = load_model("plant_or_not_best_model.pth", 'plant_or_not')
main_model = load_model("resnet50_best_model.pth", 'main')

# Sinf nomlari
plant_or_not_classes = ["not_plant", "plant"]
main_classes = list(range(1, 37))

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img_tensor = transform_image(image_bytes).to(device)

    with torch.no_grad():
        output = plant_or_not_model(img_tensor)
        probabilities = F.softmax(output, dim=1).squeeze().tolist()

    if probabilities[1] < probabilities[0]:
        return {"message": -1}

    with torch.no_grad():
        output = main_model(img_tensor)
        probabilities = F.softmax(output, dim=1).squeeze().tolist()

    results = {main_classes[i]: round(probabilities[i] * 100, 2) for i in range(len(main_classes))}
    high_confidence_results = {"message": k for k, v in results.items() if v > 98}

    if high_confidence_results:
        return high_confidence_results
    else:
        return {"message": 0}
