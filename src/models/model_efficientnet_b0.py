import torchvision.models as models
import torch.nn as nn

def load_efficientnetb0_with_features(num_of_classes = 6):

    model_efficientnet = models.efficientnet_b0(models.EfficientNet_B0_Weights.DEFAULT)
    for name,param in model_efficientnet.named_parameters():
        if "features.8" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
        
    num_features = model_efficientnet.classifier[1].in_features
    model_efficientnet.classifier[1] = nn.Linear(in_features=num_features,
                                        out_features=num_of_classes)
    return model_efficientnet