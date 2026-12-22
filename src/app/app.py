import streamlit as st
import matplotlib.pyplot as plt

class_names = ["glass","paper","cardboard","plastic","metal","trash"]
def plot_probs(probs):
    probs_np = probs.numpy()
    probs_np = probs_np.astype(float)
    fig, ax = plt.subplots()
    ax.bar(class_names, probs_np)
    ax.set_title("Probabilities per class")
    ax.set_ylabel("Probability")

    st.pyplot(fig,None,width=500)

st.set_page_config(
    page_title="Garbage Image Classification",
    page_icon="♻️",
    layout="wide",
)
pg = st.navigation(
    [
    
    
        st.Page("upload_page.py", title="Upload an image"),
        st.Page("cnn_page.py", title="CNN metrics"),
        st.Page("efficientnet_page.py", title="EfficientNet metrics"),
        st.Page("resnet_page.py", title="ResNet metrics" )
    
    
    ]
)
pg.run()
with st.sidebar:
    st.caption("Made in :streamlit: by [Negoita Petru](https://github.com/NegoitaPetru)")
