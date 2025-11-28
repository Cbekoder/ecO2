import torch
from torchvision import models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_path, model_type='plant_or_not'):
    if model_type == 'plant_or_not':
        model = models.efficientnet_b5(weights=None)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(num_ftrs, 2)
    else:
        model = models.resnet50(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = torch.nn.Linear(num_ftrs, 36)
    
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
