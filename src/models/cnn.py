import torch.nn as nn
import matplotlib.pyplot as plt
import torch
HIDDEN_UNITS_1 = 32
HIDDEN_UNITS_2 = 64
HIDDEN_UNITS_3 = 128
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class SimpleCNNGbgModel(nn.Module):
    def __init__(self,input_shape: int, output_shape: int):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape,
                      out_channels=HIDDEN_UNITS_1,
                      kernel_size=3,stride=1,padding=1), 
            nn.BatchNorm2d(num_features=HIDDEN_UNITS_1),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=HIDDEN_UNITS_1,
                out_channels=HIDDEN_UNITS_1,
                kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(num_features=HIDDEN_UNITS_1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2),stride=2)
        )

        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(in_channels=HIDDEN_UNITS_1,
                      out_channels=HIDDEN_UNITS_2,
                      kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(num_features=HIDDEN_UNITS_2),
            nn.ReLU(),
            nn.Conv2d(in_channels=HIDDEN_UNITS_2,
                      out_channels=HIDDEN_UNITS_2,
                      kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(num_features=HIDDEN_UNITS_2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2),stride=2)
        )
        
        self.conv_block_3 = nn.Sequential(
            nn.Conv2d(in_channels=HIDDEN_UNITS_2,
                      out_channels=HIDDEN_UNITS_3,
                      kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(num_features=HIDDEN_UNITS_3),
            nn.ReLU(),
            nn.Conv2d(in_channels=HIDDEN_UNITS_3,
                      out_channels=HIDDEN_UNITS_3,
                      kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(num_features=HIDDEN_UNITS_3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2),stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=HIDDEN_UNITS_3,
                      out_features=output_shape)
        )
    def forward(self,x,display_feature_maps = False):

        x = self.conv_block_1(x)
        if display_feature_maps:
            self.show_feature_maps(x, "Bloc 1")
        x = self.conv_block_2(x)
        if display_feature_maps:
            self.show_feature_maps(x, "Bloc 2")
        x = self.conv_block_3(x)
        if display_feature_maps:
            self.show_feature_maps(x, "Bloc 3")
        x = self.avgpool(x)
        x = self.classifier(x)
        return x

    def show_feature_maps(self,x,title):
        feature_maps = x[0].detach().cpu()
        
        n = len(feature_maps)

        cols = 8
        rows = (n + cols - 1) // cols

        fig = plt.figure(figsize=(cols * 3, rows *3))
        fig.suptitle(title)
        for i in range(len(feature_maps)):
                ax = fig.add_subplot(rows,cols,i+1)
                ax.imshow(feature_maps[i])
                ax.axis("off")
        plt.show()