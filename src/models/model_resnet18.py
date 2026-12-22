import torchvision.models as models
import torch.nn as nn


def load_resnet_with_features(num_of_classes = 6):
    model_resnet = models.resnet18(weights='DEFAULT')         
    for param in model_resnet.parameters():
        param.requires_grad = False
        num_features = model_resnet.fc.in_features
        model_resnet.fc = nn.Linear(in_features=num_features,
                                    out_features=num_of_classes)
    
    return model_resnet