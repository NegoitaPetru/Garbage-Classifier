import os
import torch

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self,txt_file_path,transform = None):
        self.transform = transform
        with open(txt_file_path) as inp:
            train_dataset_img = set(inp.read().split("\n"))
        self.image_data = list()
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        abs_path=""
        for path in train_dataset_img:
            
            image_path,label = path.split()
            match label:
                case "1":
                    abs_path = os.path.join(base_dir,"data","raw","glass/")
                case "2":
                    abs_path = os.path.join(base_dir,"data","raw","paper/")
                case "3":
                    abs_path = os.path.join(base_dir,"data","raw","cardboard/")
                case "4":
                    abs_path = os.path.join(base_dir,"data","raw","plastic/")
                case "5":
                    abs_path = os.path.join(base_dir,"data","raw","metal/")
                case "6":
                    abs_path = os.path.join(base_dir,"data","raw","trash/")
            self.image_data.append((abs_path + image_path, label))
    def __len__(self):
        return len(self.image_data)
    def __getitem__(self, index):
        img_path = self.image_data[index][0]
        label = self.image_data[index][1]
        if self.transform:
            img = self.transform(img_path)
        label = int(label)-1
        label = torch.tensor(label, dtype=torch.long)
        return img,label
