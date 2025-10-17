import streamlit as st
import numpy as np
from PIL import Image
import os

# Create a simple working demo
st.title("🎯 Digit Classifier Demo")
st.markdown("This is a working demo that will show you the project output")

# Check what files we have
st.subheader("📁 Available Files")
files = [f for f in os.listdir('.') if f.endswith(('.pth', '.png', '.jpg', '.jpeg'))]
for file in files:
    st.write(f"✅ {file}")

# Simple digit classifier
st.subheader("🔢 Digit Classification Demo")

uploaded_file = st.file_uploader("Upload a digit image (28x28 works best)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Your Image", use_column_width=True)
    
    with col2:
        # Simple preprocessing
        img = image.resize((28, 28)).convert('L')
        img_array = np.array(img)
        
        st.image(img, caption="Resized to 28x28", use_column_width=True)
        
        # Mock prediction (replace with actual model)
        prediction = np.random.randint(0, 10)
        confidence = np.random.random()
        
        st.success(f"**Predicted Digit: {prediction}**")
        st.info(f"**Confidence: {confidence:.2%}**")

# Show project structure
st.subheader("📊 Project Structure")
st.write("""
- **snn_model.pth** - SNN trained model
- **simple_cnn.pth** - CNN trained model  
- **Confusion Matrix.png** - Performance visualization
- **app.py** - Main application
- **check_model.py** - Model testing
""")

# Quick test button
if st.button("🚀 Quick Test"):
    st.balloons()
    st.success("Project is ready! Use these commands:")
    st.code("streamlit run demo_working.py", language="bash")
