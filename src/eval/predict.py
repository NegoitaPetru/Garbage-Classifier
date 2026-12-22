import data.preprocessing as pp
import torch
from PIL import Image

def classify(image:Image,model_used,path_to_model):
    image = pp.input_preprocessing(image)

    model_used.load_state_dict(torch.load(path_to_model))
    model_used.eval()

    image = image.unsqueeze(0)

    with torch.inference_mode():
        pred = model_used(image)
    
    pred_class = pred.argmax(dim=1).item()

    probs = torch.softmax(pred, dim=1)
    confidence = probs.max().item()
    class_name = ""
    match pred_class+1:
        case 1:
            class_name = "glass"
        case 2:
            class_name = "paper"
        case 3:
            class_name = "cardboard"
        case 4:
            class_name = "plastic"
        case 5:
            class_name = "metal"
        case 6:
            class_name = "trash"
    return class_name,probs.squeeze(),confidence
