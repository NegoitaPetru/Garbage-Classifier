import cv2
import torchvision.transforms as transforms
import random
import numpy as np

def train_preprocessing(path):

    img = cv2.imread(path)
    img = cv2.resize(img, (224,224))

    if random.random() < 0.5:
        img = cv2.flip(img,1)
    if random.random() < 0.3:
        angle = random.uniform(-15, 15)
        center = (img.shape[1] // 2, img.shape[0] // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, rot_mat, (224, 224))
        
    if random.random() < 0.2:
        k = random.choice([1, 3])
        img = cv2.GaussianBlur(img, (k, k), 0)

    if random.random() < 0.5:
        alpha = random.uniform(0.8, 1.2)
        beta = random.uniform(-20, 20)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    img = img.astype("float32")/255.0

    img = transforms.ToTensor()(img)
    return img
    
def test_preprocessing(path):
    img = cv2.imread(path,-1)
    img = cv2.resize(img, (224,224))

    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    img = img.astype("float32")/255.0

    img = transforms.ToTensor()(img)
    return img

def input_preprocessing(img):
    img = np.array(img)
    img = cv2.resize(img, (224,224))

    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    img = img.astype("float32")/255.0

    img = transforms.ToTensor()(img)

    return img
    