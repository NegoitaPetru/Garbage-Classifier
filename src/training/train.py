import matplotlib.pyplot as plt
import torch

from tqdm.auto import tqdm
from src.data import dataset as ds
from src.data import preprocessing as pp
from src.models import model_resnet18
from src.models import model_efficientnet_b0
from src.models import cnn
from torch.utils.data import DataLoader
from timeit import default_timer as timer


BATCH_SIZE = 32
NUM_WORKERS = 4
NUM_OF_CLASSES = 6
NUM_EPOCHS = 35

base_train_path = "data/train/one-indexed-files-notrash_train.txt"
base_test_path = "data/test/one-indexed-files-notrash_test.txt"

def train_step(model: torch.nn.Module,
               dataloader: DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               device = "cuda"):

    model.train()
    train_loss, train_acc = 0, 0

    for batch, (X,y) in enumerate(dataloader):
        y = y.to(device)
        X = X.to(device)
        y_pred = model(X)
        loss = loss_fn(y_pred,y)

        train_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        y_pred_class = torch.argmax(y_pred, dim=1)
        train_acc += (y_pred_class == y).sum().item()/len(y_pred)
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc

def test_step(model: torch.nn.Module,
              dataloader: DataLoader,
              loss_fn: torch.nn.Module,
              device = "cuda"):
    
    model.eval()

    test_loss, test_acc = 0,0

    with torch.inference_mode():
        for batch, (X,y) in enumerate(dataloader):
            y = y.to(device)
            X = X.to(device)
            test_pred_logits = model(X)

            loss = loss_fn(test_pred_logits,y)
            test_loss += loss.item()

            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += ((test_pred_labels==y).sum().item()/len(test_pred_labels))  

    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)
    return test_loss, test_acc

def train(model: torch.nn.Module,
          train_dataloader: torch.utils.data.DataLoader,
          test_dataloader: torch.utils.data.DataLoader,
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module = torch.nn.CrossEntropyLoss(),
          epochs: int = 5,
          model_save_path = "src/models/model_best.pth",
          device = "cuda"):
    
    best_test_acc = 0.0

    results = {"train_loss":[],
               "train_acc":[],
               "test_loss":[],
               "test_acc":[]}
    
    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                           dataloader=train_dataloader,
                                           loss_fn=loss_fn,
                                           optimizer=optimizer,
                                           device = device)

        test_loss, test_acc = test_step(model=model,
                                        dataloader=test_dataloader,
                                        loss_fn=loss_fn,
                                        device = device)
        
        print(f"\nEpoch: {epoch+1} | Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f} | Test loss: {test_loss:.4f} | Test acc: {test_acc:.4f}" )

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), model_save_path)


        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)

    return results

def plot_curves(results: dict[str,list[float]]):
    train_loss = results["train_loss"]
    test_loss = results["test_loss"]

    train_accuracy = results["train_acc"]
    test_accuracy = results["test_acc"]

    epochs = range(len(train_loss))

    plt.figure(figsize=(12,8))

    plt.subplot(1,2,1)
    plt.plot(epochs,train_loss,label="train_loss")
    plt.plot(epochs,test_loss,label="test_loss")
    plt.title("Loss")
    plt.xlabel("Epochs")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracy, label="train_accuracy")
    plt.plot(epochs, test_accuracy, label="test_accuracy")
    plt.title('Accuracy')
    plt.xlabel('Epochs')
    plt.legend()

    plt.tight_layout()
    plt.show()


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_data = ds.CustomDataset(base_train_path,pp.train_preprocessing)
    test_data =  ds.CustomDataset(base_test_path,pp.test_preprocessing)

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )
    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    selector = ""
    selector = input("Choose what to train:\n" \
    "1: SimpleCNNGbgModel (personal CNN)\n" \
    "2: Resnet18\n" \
    "3: EfficientNetB0\n")

    match selector:
        case "1":
            model_0 = cnn.SimpleCNNGbgModel(input_shape=3,
                                            output_shape=NUM_OF_CLASSES).to(device)
                                            
            loss_fn = torch.nn.CrossEntropyLoss().to(device)
            optimizer = torch.optim.Adam(params=model_0.parameters(),
                                        lr=0.0005,
                                        weight_decay=1e-4)
            
            start_time = timer()

            model_0_results = train(model=model_0,
                                        train_dataloader=train_loader,
                                        test_dataloader=test_loader,
                                        optimizer=optimizer,
                                        loss_fn=loss_fn,
                                        epochs=NUM_EPOCHS,
                                        device = device)
            
            end_time = timer()
            print(f"Total training time: {end_time-start_time:.3f} seconds")

            plot_curves(model_0_results)

        case "2":
            print("resnet")
            model_resnet = model_resnet18.load_resnet_with_features().to(device)
            
            loss_fn = torch.nn.CrossEntropyLoss().to(device)
            optimizer = torch.optim.Adam(params=model_resnet.parameters(),
                                        lr=0.0005,
                                        weight_decay=1e-4)
            
            start_time = timer()
            model_resnet_results = train(model=model_resnet,
                                         train_dataloader=train_loader,
                                         test_dataloader=test_loader,
                                         optimizer=optimizer,
                                         epochs=NUM_EPOCHS,
                                         model_save_path="src/models/resnet_best.pth",
                                         device = device)
            end_time = timer()
            print(f"Total training time: {end_time-start_time:.3f} seconds")
            plot_curves(model_resnet_results)

        case "3":
            print("efficientnet")
            model_efficientnet = model_efficientnet_b0.load_efficientnetb0_with_features().to(device)
            
            
            loss_fn = torch.nn.CrossEntropyLoss().to(device)
            optimizer = torch.optim.Adam(params=model_efficientnet.parameters(),
                                        lr=0.0005,
                                        weight_decay=1e-4)
            start_time = timer()
            model_efficientnet_results = train(model=model_efficientnet,
                                               train_dataloader=train_loader,
                                               test_dataloader=test_loader,
                                               optimizer=optimizer,
                                               epochs=NUM_EPOCHS,
                                               model_save_path="src/models/efficientnetb0_best.pth",
                                               device = device)
            end_time = timer()
            print(f"Total training time: {end_time-start_time:.3f} seconds")
            plot_curves(model_efficientnet_results)

        case _:
            print("Wrong command! Exiting...")
            return

if __name__ == "__main__":
    main()