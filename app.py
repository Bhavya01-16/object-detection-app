import cv2
import streamlit as st
import numpy as np

# Set Streamlit page configuration
st.set_page_config(page_title="Object Detection System", layout="wide", page_icon="🔍")

st.title("🔍 Advanced Object Detection Web App")
st.write("Upload an image to detect objects using OpenCV and a pre-trained MobileNet SSD model!")

# Cache the model loading process so it doesn't reload on every UI interaction
@st.cache_resource
def load_model():
    config_file = 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
    frozen_model = 'frozen_inference_graph.pb'
    
    # Load model
    model = cv2.dnn_DetectionModel(frozen_model, config_file)
    
    # Load class labels
    classLabels = []
    file_name = 'labels.txt'
    with open(file_name, 'rt') as fpt:
        classLabels = fpt.read().rstrip('\n').split('\n')
        
    # Set model parameters
    model.setInputSize(320, 320)
    model.setInputScale(1.0/127.5)
    model.setInputMean((127.5, 127.5, 127.5))
    model.setInputSwapRB(True)
    
    return model, classLabels

# Load model and labels
try:
    model, classLabels = load_model()
except Exception as e:
    st.error(f"Error loading model files: {e}. Please ensure 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt', 'frozen_inference_graph.pb', and 'labels.txt' are in the same folder.")
    st.stop()

# Define tabs for different input methods
tab1, tab2 = st.tabs(["🖼️ Upload Image", "📷 Webcam Capture"])

def process_image(image_input):
    if image_input is not None:
        # Convert uploaded file into an OpenCV image
        file_bytes = np.asarray(bytearray(image_input.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, channels="BGR", use_column_width=True)

        with st.spinner("Detecting objects..."):
            # Perform object detection
            ClassIndex, confidece, bbox = model.detect(image, confThreshold=0.55)
            
            font_scale = 2
            font = cv2.FONT_HERSHEY_PLAIN
            
            # Check if anything was detected
            if len(ClassIndex) != 0:
                for ClassInd, conf, boxes in zip(ClassIndex.flatten(), confidece.flatten(), bbox):
                    if ClassInd <= len(classLabels):
                        # Draw rectangle around detected object
                        cv2.rectangle(image, boxes, (255, 0, 0), 2)
                        # Put label text
                        caption = f"{classLabels[ClassInd-1]} ({conf:.2f})"
                        cv2.putText(image, caption, (boxes[0]+10, boxes[1]+40), font, fontScale=font_scale, color=(0, 255, 0), thickness=2)

        with col2:
            st.subheader("Detected Objects")
            st.image(image, channels="BGR", use_column_width=True)
            
        st.success("Object detection completed successfully!")

with tab1:
    st.write("Upload an image file from your computer:")
    uploaded_file = st.file_uploader("Choose an image to run object detection...", type=["jpg", "jpeg", "png"])
    process_image(uploaded_file)

with tab2:
    st.write("Use your webcam to capture an image:")
    # st.camera_input is perfect for cloud deployment
    camera_image = st.camera_input("Take a picture")
    process_image(camera_image)
        
    st.success("Object detection completed successfully!")
