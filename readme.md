## Summary
This project aims to implement a Machine-Learning-based garbage classification system for six categories of trash: paper, cardboard, plastic, metal, glass and unrecyclable trash. It uses three CNN models, two of them being pre-trained (EfficientNetB0 și ResNet18 used with feature extraction) and one personal model (SimpleCNNGbgModel). The system is made of four modules: training, advanced evaluation, classification and the web interface. The purpose of the project is to compare the performance metrics of two pre-trained models to a model built from scratch(with PyTorch). The whole documentation of the project is in romanian.

## Tools
The project is built in Python using multiple libraries such as PyTorch, OpenCV, scikit-learn and Streamlit.

## SimpleCNNGbgModel's architecture

<img width="1440" height="1302" alt="diagramcnn drawio" src="https://github.com/user-attachments/assets/f1e59ee2-0881-41f6-94ae-09305a379c8e" />
