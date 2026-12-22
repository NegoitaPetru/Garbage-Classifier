import matplotlib.pyplot as plt
import torch
import models.cnn as cnn
import models.model_resnet18 as model_resnet18
import models.model_efficientnet_b0 as model_efficientnet_b0
import torch.nn as nn
import data.dataset as ds
import data.preprocessing as pp
import numpy as np
import os
from torch.utils.data import DataLoader
from sklearn import metrics


BATCH_SIZE = 32
base_test_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),"data","test","one-indexed-files-notrash_test.txt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ["glass","paper","cardboard","plastic","metal","trash"]

def plot_cm(confusion_matrix):
    cm = confusion_matrix.astype(float)
    fig, ax = plt.subplots()
    disp = metrics.ConfusionMatrixDisplay(cm,
                                   display_labels=class_names)
    disp.plot(ax=ax)
    plt.show(block=False)

def plot_f1(f1,pr,rec):
    x = np.arange(6)
    width = 0.2

    fig, ax = plt.subplots()
    ax.bar(x-0.2,f1,width,color='blue')
    ax.bar(x,pr,width,color="green")
    ax.bar(x+0.2,rec,width,color="red")
    ax.set_xticks(x, class_names)
    ax.set_xlabel("Labels")
    ax.set_ylabel("Metrics")
    ax.legend(["F1 score", "Precision", "Recall"])
    plt.show(block=False)

def evaluate(model: nn.Module,
            loss_fn: torch.nn.Module,
            path_to_model,
            device,display_feature_maps = False):

    test_dataset =  ds.CustomDataset(base_test_path,pp.test_preprocessing)
    model.load_state_dict(torch.load(path_to_model,map_location=torch.device(device)))
    model.eval()
    print("EVALUATING...")

    data_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    test_loss, test_acc = 0,0
    y_true = []
    y_pred = []
    first_batch = True
    is_personal_cnn = isinstance(model, cnn.SimpleCNNGbgModel)
    with torch.inference_mode():
        for batch, (X,y) in enumerate(data_loader):
            y = y.to(device)
            X = X.to(device)
            show_now = display_feature_maps and first_batch and is_personal_cnn
            if show_now:
                img = X[0].detach().to('cpu').permute(1,2,0)
                plt.imshow(img)
                plt.show()

            if is_personal_cnn:
                test_pred_logits = model(X,show_now)
            else:
                test_pred_logits = model(X)
            
            first_batch = False

            loss = loss_fn(test_pred_logits,y)
            test_loss += loss.item()

            test_pred_labels = test_pred_logits.argmax(dim=1)
            y_pred.append(test_pred_labels)
            y_true.append(y)
            
            test_acc += ((test_pred_labels==y).sum().item()/len(test_pred_labels))  

    test_loss = test_loss / len(data_loader)
    test_acc = test_acc / len(data_loader)

    y_true = torch.cat(y_true).cpu().numpy()
    y_pred = torch.cat(y_pred).cpu().numpy()

    confusion_matrix = metrics.confusion_matrix(y_true,
                                                y_pred)

    f1_score = metrics.f1_score(y_true,
                       y_pred,
                       average=None)
    
    precision = metrics.precision_score(y_true,
                                        y_pred,
                                        average=None)
    
    recall = metrics.recall_score(y_true,
                                  y_pred,
                                  average=None)

    print("\n------------GLASS------PAPER----CARDBOARD-----PLASTIC-----METAL----TRASH------\n")
    print(f"F1 SCORE: {f1_score}\n")
    print(f"Precision: {precision}\n")
    print(f"Recall: {recall}\n")
    print(f"Accuracy: {test_acc}\n")
    print(confusion_matrix)

    plot_cm(confusion_matrix)
    plot_f1(f1_score,precision,recall)
    plt.show()

    return test_loss, test_acc, y_pred, y_true, f1_score, precision, recall,confusion_matrix
    

def main():
    selector = ""
    selector = input("Choose what to evaluate:\n" \
    "1: SimpleCNNGbgModel (personal CNN)\n" \
    "2: Resnet18\n" \
    "3: EfficientNetB0\n")
    
    match selector:
        case "1":
            selector = input("Do you want to see the feature maps of an image while evaluating? : yes/no\n")
            match selector:
                case "yes":
                    evaluate(model = cnn.SimpleCNNGbgModel(
                            input_shape=3,
                            output_shape=6
                            ).to(device),
                            loss_fn= torch.nn.CrossEntropyLoss().to(device),
                            path_to_model= "../src/models/model_best.pth",
                            device=device,
                            display_feature_maps=True
                            )
                case "no":
                    evaluate(model = cnn.SimpleCNNGbgModel(
                            input_shape=3,
                            output_shape=6
                            ).to(device),
                            loss_fn= torch.nn.CrossEntropyLoss().to(device),
                            path_to_model= "../src/models/model_best.pth",
                            device=device,
                            display_feature_maps=False
                            )
                case _:
                    print("Wrong command! Exiting...")
                    return

        case "2":
            model = model_resnet18.load_resnet_with_features(6).to(device)
            evaluate(model,
                    loss_fn= torch.nn.CrossEntropyLoss().to(device),
                    path_to_model= "../src/models/resnet_best.pth",
                    device=device
                    )
        case "3":
            model = model_efficientnet_b0.load_efficientnetb0_with_features(6).to(device)
            evaluate(model,
                    loss_fn= torch.nn.CrossEntropyLoss().to(device),
                    path_to_model= "../src/models/efficientnetb0_best.pth",
                    device=device
                    )
        case _:
            print("Wrong command! Exiting...")
            return
if __name__ == "__main__":
    main()