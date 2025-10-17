import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import os
import time
import psutil
import cv2
import matplotlib.pyplot as plt

# Import SNN libraries
import snntorch as snn
from snntorch import surrogate

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# SNN parameters
spike_grad = surrogate.fast_sigmoid(slope=25)
beta = 0.5
num_steps = 50

# SNN Network Definition
class SNNNet(nn.Module):
    def __init__(self):
        super(SNNNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 12, 5)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc1 = nn.Linear(12 * 12 * 12, 10)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        
        cur1 = F.max_pool2d(F.relu(self.conv1(x)), 2)
        spk1, mem1 = self.lif1(cur1, mem1)
        
        batch_size = spk1.size(0)
        cur2 = self.fc1(spk1.view(batch_size, -1))
        spk2, mem2 = self.lif2(cur2, mem2)
        
        return spk2, mem2

# CNN Network Definition
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 3 * 3, 32)
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 64 * 3 * 3)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Model loading functions
@st.cache_resource
def load_snn_model():
    model_path = 'snn_model.pth'
    if not os.path.exists(model_path):
        st.error(f"Model file {model_path} not found!")
        return None
    
    net = SNNNet().to(device)
    try:
        state_dict = torch.load(model_path, map_location=device)
        net.load_state_dict(state_dict)
        net.eval()
        return net
    except Exception as e:
        st.error(f"Error loading SNN model: {str(e)}")
        return None

@st.cache_resource
def load_cnn_model():
    model_path = 'simple_cnn.pth'
    if not os.path.exists(model_path):
        st.error(f"Model file {model_path} not found!")
        return None
    
    model = SimpleCNN().to(device)
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading CNN model: {str(e)}")
        return None

# Image preprocessing
def preprocess_image(image):
    image = image.resize((28, 28)).convert('L')
    image_array = np.array(image) / 255.0
    image_array = image_array.reshape(1, 28, 28)
    return torch.tensor(image_array, dtype=torch.float32).unsqueeze(0).to(device)

# SNN forward pass
def snn_forward_pass(net, data):
    mem_rec = []
    spk_rec = []
    
    for step in range(num_steps):
        spk_out, mem_out = net(data)
        spk_rec.append(spk_out)
        mem_rec.append(mem_out)
    
    return torch.stack(spk_rec), torch.stack(mem_rec)

# Streamlit UI
st.title("SNN vs CNN Image Classification")
st.markdown("Upload an image to classify digits (0-9) using both SNN and CNN models")

# Load models
snn_model = load_snn_model()
cnn_model = load_cnn_model()

if snn_model is None or cnn_model is None:
    st.stop()

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        image = Image.open(uploaded_file).convert('L')
        st.image(image, use_column_width=True)
    
    with col2:
        st.subheader("Preprocessed Image")
        processed_image = preprocess_image(image).squeeze().cpu().numpy()
        st.image(processed_image, use_column_width=True)
    
    # Make predictions
    with st.spinner("Making predictions..."):
        # SNN prediction
        start_time = time.time()
        input_tensor = preprocess_image(image)
        
        with torch.no_grad():
            spk_rec, _ = snn_forward_pass(snn_model, input_tensor)
            _, snn_pred = spk_rec.sum(dim=0).max(1)
        
        snn_time = time.time() - start_time
        
        # CNN prediction
        start_time = time.time()
        with torch.no_grad():
            cnn_output = cnn_model(input_tensor)
            _, cnn_pred = torch.max(cnn_output, 1)
        
        cnn_time = time.time() - start_time
    
    # Display results
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("SNN Results")
        st.write(f"**Prediction:** {snn_pred.item()}")
        st.write(f"**Inference Time:** {snn_time:.4f}s")
    
    with col2:
        st.subheader("CNN Results")
        st.write(f"**Prediction:** {cnn_pred.item()}")
        st.write(f"**Inference Time:** {cnn_time:.4f}s")
    
    # Resource monitoring
    cpu_percent = psutil.cpu_percent()
    memory_percent = psutil.virtual_memory().percent
    
    st.subheader("System Resources")
    st.write(f"**CPU Usage:** {cpu_percent}%")
    st.write(f"**Memory Usage:** {memory_percent}%")
    
    # Display confusion matrix if available
    if os.path.exists("Confusion Matrix.png"):
        st.subheader("Model Performance")
        st.image("Confusion Matrix.png", use_column_width=True)
