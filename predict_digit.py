import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

# Page configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .upload-box {
        border: 2px dashed #4CAF50;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        background-color: rgba(255, 255, 255, 0.1);
    }
    .prediction-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 24px;
        font-weight: bold;
        margin: 20px 0;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
    }
    .confidence-bar {
        background-color: rgba(255, 255, 255, 0.3);
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title with emoji
st.markdown("<h1 style='text-align: center; color: white; text-shadow: 2px 2px 4px rgba(0,0,0,0.5);'>🔢 Handwritten Digit Recognition</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: white; font-size: 18px;'>Upload an image of a handwritten digit (0-9) and let AI identify it!</p>", unsafe_allow_html=True)

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('my_simple_model.h5')
        return model
    except:
        st.error("❌ Model file 'my_simple_model.h5' not found. Please train the model first.")
        return None

model = load_model()

# Function to preprocess the image
def preprocess_image(image):
    """
    Preprocess the uploaded image to match MNIST format:
    - Convert to grayscale
    - Apply thresholding for better digit extraction
    - Resize intelligently to 28x28
    - Invert colors if needed (MNIST has black background, white digit)
    - Center and normalize the digit
    """
    # Convert PIL image to numpy array
    img = np.array(image)
    
    # Convert to grayscale if it's RGB
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Apply Gaussian blur to reduce noise
    img = cv2.GaussianBlur(img, (5, 5), 0)
    
    # Apply adaptive thresholding for better digit extraction
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                cv2.THRESH_BINARY, 11, 2)
    
    # Check if we need to invert (MNIST expects white digit on black background)
    if np.mean(img) > 127:
        img = 255 - img
    
    # Find contours to crop and center the digit
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Get the bounding box of the largest contour (the digit)
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Add padding around the digit
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(img.shape[1] - x, w + 2 * padding)
        h = min(img.shape[0] - y, h + 2 * padding)
        
        # Crop the digit
        digit = img[y:y+h, x:x+w]
        
        # Create a square image with padding
        size = max(w, h)
        square = np.zeros((size, size), dtype=np.uint8)
        
        # Center the digit in the square
        y_offset = (size - h) // 2
        x_offset = (size - w) // 2
        square[y_offset:y_offset+h, x_offset:x_offset+w] = digit
        
        img = square
    
    # Resize to 20x20 first, then add padding to make it 28x28
    # This matches MNIST preprocessing better
    img = cv2.resize(img, (20, 20), interpolation=cv2.INTER_AREA)
    
    # Create 28x28 image with padding
    final_img = np.zeros((28, 28), dtype=np.uint8)
    final_img[4:24, 4:24] = img
    
    # Normalize to 0-1
    final_img = final_img / 255.0
    
    # Reshape for model input
    final_img = final_img.reshape(1, 28, 28)
    
    return final_img

# File uploader
st.markdown("<br>", unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "📤 Choose an image of a handwritten digit",
    type=["png", "jpg", "jpeg", "bmp"],
    help="Upload a clear image of a single handwritten digit (0-9)"
)

col1, col2 = st.columns(2)

if uploaded_file is not None and model is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    
    with col1:
        st.markdown("<h3 style='text-align: center; color: white;'>📷 Your Image</h3>", unsafe_allow_html=True)
        st.image(image, use_container_width=True)
    
    # Preprocess and predict
    processed_img = preprocess_image(image)
    
    with col2:
        st.markdown("<h3 style='text-align: center; color: white;'>🔍 Preprocessed (28x28)</h3>", unsafe_allow_html=True)
        st.image(processed_img.reshape(28, 28), use_container_width=True, clamp=True)
    
    # Make prediction
    prediction = model.predict(processed_img, verbose=0)
    predicted_digit = np.argmax(prediction[0])
    confidence = prediction[0][predicted_digit] * 100
    
    # Display prediction
    st.markdown(f"""
        <div class='prediction-box'>
            <div style='font-size: 48px; margin-bottom: 10px;'>🎯</div>
            <div>Predicted Digit: <span style='font-size: 56px;'>{predicted_digit}</span></div>
            <div style='font-size: 18px; margin-top: 10px;'>Confidence: {confidence:.2f}%</div>
        </div>
    """, unsafe_allow_html=True)
    
    # Show confidence for all digits
    st.markdown("<h3 style='text-align: center; color: white;'>📊 Confidence Scores for All Digits</h3>", unsafe_allow_html=True)
    
    # Create a bar chart
    import pandas as pd
    
    df = pd.DataFrame({
        'Digit': [str(i) for i in range(10)],
        'Confidence (%)': prediction[0] * 100
    })
    
    st.bar_chart(df.set_index('Digit'), color="#f5576c")
    
    # Show detailed probabilities
    with st.expander("🔬 View Detailed Probabilities"):
        for i in range(10):
            prob = prediction[0][i] * 100
            st.write(f"**Digit {i}:** {prob:.4f}%")

else:
    # Instructions when no file is uploaded
    st.markdown("""
        <div style='background-color: rgba(255, 255, 255, 0.1); padding: 30px; border-radius: 15px; margin: 20px 0;'>
            <h3 style='color: white; text-align: center;'>📝 How to Use:</h3>
            <ol style='color: white; font-size: 16px; line-height: 2;'>
                <li>Write a single digit (0-9) on paper or draw it digitally</li>
                <li>Take a photo or screenshot</li>
                <li>Upload the image using the button above</li>
                <li>Get instant prediction! 🎉</li>
            </ol>
            <p style='color: white; text-align: center; margin-top: 20px;'>
                <strong>💡 Tips for best results:</strong><br>
                • Use a plain background<br>
                • Make sure the digit is clearly visible<br>
                • Center the digit in the image<br>
                • Use dark pen/pencil on light paper
            </p>
        </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: rgba(255, 255, 255, 0.7); font-size: 14px;'>Powered by TensorFlow & Streamlit | Model Accuracy: 97.70% 🎯</p>", unsafe_allow_html=True)
