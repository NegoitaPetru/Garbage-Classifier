import streamlit as st
import matplotlib.pyplot as plt
import eval.evaluate as eval
import numpy as np
import torchvision.models as models
import torch
from sklearn import metrics
from models import model_efficientnet_b0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ["glass","paper","cardboard","plastic","metal","trash"]
def plot_cm(confusion_matrix):
    cm = confusion_matrix.astype(float)
    fig, ax = plt.subplots()
    disp = metrics.ConfusionMatrixDisplay(cm,
                                   display_labels=class_names)
    disp.plot(ax=ax)
    st.pyplot(fig,width=500)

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
    st.pyplot(fig,width=500)
    

    

@st.cache_resource(show_spinner=False)
def get_eval_results():
    model_efficientnet = model_efficientnet_b0.load_efficientnetb0_with_features()
    return eval.evaluate(model_efficientnet.to(device),
                         loss_fn = torch.nn.CrossEntropyLoss(),
                         path_to_model="models/efficientnetb0_best.pth",
                         device=device
    )



st.title("♻️ EfficientNet's metrics of evaluation")

with st.spinner("Wait for it...", show_time=True):
    test_loss,test_acc,y_pred,y_true,f1_score,precision,recall,confusion_matrix = get_eval_results()


c1,c2 = st.columns(2)
with c1:
    st.metric(label="Accuracy",value=test_acc,format="%.2f")
    plot_f1(f1_score,precision,recall)
    
with c2:
    st.metric(label="Loss",value=test_loss,format="%.2f")
    plot_cm(confusion_matrix=confusion_matrix)