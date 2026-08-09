import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os

# 6 Damage Categories
CLASS_NAMES = [
    'F_Breakage',
    'F_Crushed',
    'F_Normal',
    'R_Breakage',
    'R_Crushed',
    'R_Normal'
]

CLASS_LABELS_HUMAN = {
    'F_Breakage': 'Front Breakage',
    'F_Crushed': 'Front Crushed',
    'F_Normal': 'Front Normal (No Damage)',
    'R_Breakage': 'Rear Breakage',
    'R_Crushed': 'Rear Crushed',
    'R_Normal': 'Rear Normal (No Damage)'
}


class CarDamageRNb(nn.Module):
    """Finalized CarDamageRNb Model (ResNet-50 with fine-tuned layer4 and customized FC dropout head - 83% Acc)"""
    def __init__(self, num_class=6):
        super().__init__()
        self.model = models.resnet50(weights='DEFAULT')

        for param in self.model.parameters():
            param.requires_grad = False

        for param in self.model.layer4.parameters():
            param.requires_grad = True

        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.model.fc.in_features, num_class)
        )

    def forward(self, x):
        return self.model(x)


def get_transforms():
    """Preprocessing transformations for test/inference images"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])


def load_car_damage_model(weights_path="final_saved_model.pth", num_classes=6, device="cpu"):
    """
    Instantiates the CarDamageRNb model and loads state_dict from final_saved_model.pth.
    """
    model = CarDamageRNb(num_class=num_classes)

    loaded_weights = False
    status_msg = ""

    if weights_path and os.path.exists(weights_path):
        try:
            state_dict = torch.load(weights_path, map_location=device)
            if isinstance(state_dict, nn.Module):
                model = state_dict
            elif isinstance(state_dict, dict):
                if 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                model.load_state_dict(state_dict, strict=False)
            loaded_weights = True
            status_msg = f"Successfully loaded weights from '{weights_path}'"
        except Exception as e:
            status_msg = f"Could not load weights from '{weights_path}': {e}. Using base model."
    else:
        status_msg = f"Weights file '{weights_path}' not found yet. Using base CarDamageRNb model."

    model.to(device)
    model.eval()
    return model, loaded_weights, status_msg


def predict_car_damage(model, image_pil, device="cpu"):
    """
    Runs inference on a PIL Image using CarDamageRNb and returns prediction results.
    """
    transform = get_transforms()
    image_tensor = transform(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1).squeeze(0)

    prob_dict = {CLASS_NAMES[i]: float(probs[i].item()) for i in range(len(CLASS_NAMES))}
    top_idx = torch.argmax(probs).item()
    top_class = CLASS_NAMES[top_idx]
    top_prob = float(probs[top_idx].item())

    is_damaged = "Normal" not in top_class
    severity = "High" if ("Crushed" in top_class or top_prob > 0.8) and is_damaged else ("Medium" if is_damaged else "None")

    return {
        'top_class': top_class,
        'top_label_human': CLASS_LABELS_HUMAN.get(top_class, top_class),
        'confidence': top_prob,
        'confidence_pct': f"{top_prob * 100:.1f}%",
        'all_probabilities': prob_dict,
        'is_damaged': is_damaged,
        'severity': severity
    }
