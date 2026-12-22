import time
import streamlit as st
import eval.predict as predict
from models import cnn,model_efficientnet_b0,model_resnet18
import matplotlib.pyplot as plt
from PIL import Image

class_names = ["glass","paper","cardboard","plastic","metal","trash"]

def plot_probs(probs):
    probs_np = probs.numpy()
    probs_np = probs_np.astype(float)
    fig, ax = plt.subplots()
    ax.bar(class_names, probs_np)
    ax.set_title("Probabilities per class")
    ax.set_ylabel("Probability")

    st.pyplot(fig,None,width=500)

def predict_with_model(model_name,model,path_to_model):
    with st.container(border=True):
        st.subheader(f"Prediction by {model_name}")

        class_name,probs,confidence = predict.classify(image=image,model_used=model,path_to_model=path_to_model)

        with st.spinner("Wait for it...", show_time=True):
            time.sleep(5)
        st.write(
            (f"The image shows : {class_name}\n\nThe model is {confidence*100:.2f}% confident\n")
        )
        plot_probs(probs)


st.set_page_config(
    page_title="Garbage Image Classification",
    page_icon="♻️",
    layout="wide",
)


st.title("♻️ Welcome to the Garbage Image Classification App!")
st.write("The main purpose of the app is to classify garbage from an uploaded photo. " \
         "It will display the performances of different models when classifying the trash to one of the classes.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    c1, c2 = st.columns(2)
    
    with c1:
        with st.container(height=400,border=False):
            image = Image.open(uploaded_file)
            st.image(image,width=500)
    
    with c2:
        with st.container(height=700,border=False):
            tab1, tab2, tab3 = st.tabs(["CNN","EfficientNet","ResNet18"])
            with tab1:
                predict_with_model(model_name="Personal CNN",
                            model=cnn.SimpleCNNGbgModel(input_shape=3,output_shape=6),
                            path_to_model="models/model_best.pth")
            with tab2:
                predict_with_model(model_name="EfficientNet",
                            model=model_efficientnet_b0.load_efficientnetb0_with_features(),
                            path_to_model="models/efficientnetb0_best.pth")
            with tab3:
                predict_with_model(model_name="ResNet",
                            model=model_resnet18.load_resnet_with_features(),
                            path_to_model="models/resnet_best.pth")
