import torch
import torch.nn as nn
import torchvision.models as models
import timm

class ChestXRayModel(nn.Module):
    def __init__(self, model_name='resnet50', num_classes=3, pretrained=True):
        super(ChestXRayModel, self).__init__()
        self.model_name = model_name
        
        if model_name == 'resnet50':
            self.model = models.resnet50(pretrained=pretrained)
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Linear(num_ftrs, num_classes)
        elif model_name == 'vit_base_patch16_224':
            self.model = timm.create_model('vit_base_patch16_224', pretrained=pretrained, num_classes=num_classes)
        else:
            raise ValueError(f"Model {model_name} not supported.")

    def forward(self, x):
        return self.model(x)
