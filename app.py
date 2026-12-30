
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import time
from PIL import Image
import cv2
import matplotlib.pyplot as plt


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

# ---------------------------------
# LOAD TRAINED MODEL
# ---------------------------------

@st.cache_resource
def load_model():
    from tensorflow.keras.applications.resnet50 import preprocess_input

    model = tf.keras.models.load_model(
        "resnet50_plant_disease_finetuned.keras",
        custom_objects={"preprocess_input": preprocess_input},
        compile=False
    )

    return model

model = load_model()

# ---------------------------------
# LOAD CLASS NAMES
# ---------------------------------

with open("class_names.json", "r") as file:
    class_names = json.load(file)

# ---------------------------------
# SIDEBAR: PROJECT NAVIGATION & INFO
# ---------------------------------

with st.sidebar:
    st.title("🌿 Plant Health AI")
    st.caption("Automated Plant Disease Detection")

    st.markdown("---")
    st.subheader("📌 Project Menu")
    st.markdown("- 🏠 Dashboard")
    st.markdown("- 📷 Disease Prediction")
    st.markdown("- 🔥 Grad-CAM Explainability")
    st.markdown("- 🌱 Disease Information")
    st.markdown("- ℹ️ About Project")

    st.markdown("---")
    st.subheader("🤖 Model Information")
    st.write("**Selected model:** ResNet50")
    st.write("**Fine-tuned accuracy:** 94.79%")
    st.write("**Input image size:** 224 × 224")
    st.write(f"**Supported classes:** {len(class_names)}")

    st.markdown("---")
    st.subheader("🌾 Supported Plants")
    st.write("🍅 Tomato")
    st.write("🥔 Potato")
    st.write("🫑 Pepper")

    st.markdown("---")
    st.caption(
        "Note: Predictions are AI-generated estimates. "
        "Confirm suspected diseases with an agricultural expert "
        "before taking treatment decisions."
    )

# ---------------------------------
# DISEASE INFORMATION DATABASE
# ---------------------------------

disease_info = {

    "Tomato_Early_blight": {
        "description": "A fungal disease that commonly affects tomato leaves.",
        "symptoms": "Brown spots, yellowing leaves and concentric rings.",
        "recommendation": "Remove infected leaves, avoid overhead watering, improve air circulation and rotate crops."
    },

    "Tomato_Late_blight": {
        "description": "A serious disease caused by a fungus-like organism.",
        "symptoms": "Dark water-soaked leaf patches and rapid leaf damage.",
        "recommendation": "Remove infected plant material, avoid wet foliage and seek locally approved disease management advice."
    },

    "Tomato_Bacterial_spot": {
        "description": "A bacterial disease affecting tomato leaves and fruits.",
        "symptoms": "Small dark spots, yellow halos and leaf damage.",
        "recommendation": "Remove infected debris, avoid handling wet plants and use clean seeds and tools."
    },

    "Tomato_Leaf_Mold": {
        "description": "A fungal disease commonly associated with humid conditions.",
        "symptoms": "Yellow patches on upper leaf surfaces and mold growth underneath.",
        "recommendation": "Reduce humidity, improve ventilation and avoid overhead irrigation."
    },

    "Tomato_Septoria_leaf_spot": {
        "description": "A fungal disease that causes leaf spotting.",
        "symptoms": "Small circular spots with dark borders and pale centers.",
        "recommendation": "Remove affected leaves, control weeds and avoid splashing water onto foliage."
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "description": "Damage caused by tiny spider mites feeding on leaves.",
        "symptoms": "Tiny pale spots, yellowing and fine webbing.",
        "recommendation": "Inspect leaf undersides, remove heavily affected leaves and conserve beneficial predatory insects."
    },

    "Tomato__Target_Spot": {
        "description": "A fungal disease that affects tomato foliage.",
        "symptoms": "Brown circular lesions with target-like patterns.",
        "recommendation": "Remove infected foliage, improve air circulation and avoid prolonged leaf wetness."
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "description": "A viral disease commonly spread by whiteflies.",
        "symptoms": "Yellowing, upward leaf curling and stunted growth.",
        "recommendation": "Remove infected plants where appropriate, control whiteflies and use resistant varieties."
    },

    "Tomato__Tomato_mosaic_virus": {
        "description": "A viral disease affecting tomato growth and leaves.",
        "symptoms": "Mosaic-like light and dark green patterns and leaf distortion.",
        "recommendation": "Remove infected plants, sanitize tools and use virus-free seeds."
    },

    "Tomato_healthy": {
        "description": "The tomato leaf appears healthy.",
        "symptoms": "Green foliage without obvious disease symptoms.",
        "recommendation": "Continue proper watering, balanced nutrition and regular plant monitoring."
    },

    "Pepper__bell___Bacterial_spot": {
        "description": "A bacterial disease affecting pepper plants.",
        "symptoms": "Dark leaf spots, yellow halos and possible leaf drop.",
        "recommendation": "Remove infected debris, avoid overhead watering and use disease-free seeds."
    },

    "Pepper__bell___healthy": {
        "description": "The pepper leaf appears healthy.",
        "symptoms": "Green foliage without obvious disease symptoms.",
        "recommendation": "Maintain proper irrigation, nutrition and regular monitoring."
    },

    "Potato___Early_blight": {
        "description": "A fungal disease commonly affecting older potato leaves.",
        "symptoms": "Brown spots with concentric rings and surrounding yellow areas.",
        "recommendation": "Remove infected foliage, rotate crops and maintain good plant nutrition."
    },

    "Potato___Late_blight": {
        "description": "A destructive potato disease caused by a fungus-like organism.",
        "symptoms": "Dark leaf lesions, water-soaked patches and rapid decay.",
        "recommendation": "Remove infected material safely, avoid wet foliage and seek local agricultural guidance."
    },

    "Potato___healthy": {
        "description": "The potato leaf appears healthy.",
        "symptoms": "Green foliage without obvious disease symptoms.",
        "recommendation": "Maintain proper watering, soil nutrition and regular crop inspection."
    }
}

# ---------------------------------
# APPLICATION HEADER
# ---------------------------------

st.markdown("""
    <style>
    .main-title {
        font-size: 36px;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
    }
    .sub-title {
        font-size: 18px;
        color: #607D68;
        text-align: center;
        margin-bottom: 25px;
    }
    </style>
    <div class="main-title">🌿 Plant Disease Detection</div>
    <div class="sub-title">
        AI-Powered Plant Disease Classification Using Deep Learning
    </div>
""", unsafe_allow_html=True)

st.write(
    "Upload a plant leaf image to identify its disease "
    "using our fine-tuned ResNet50 deep learning model."
)

st.success("ResNet50 model loaded successfully!")

st.markdown("---")
st.subheader("📊 Project Overview")
st.subheader("🤖 Model Performance Comparison")

model_col1, model_col2, model_col3 = st.columns(3)

with model_col1:
    st.metric("ResNet50", "86.65%")

with model_col2:
    st.metric("EfficientNetB0", "80.81%")

with model_col3:
    st.metric("VGG16", "75.84%")

st.success("Fine-tuned ResNet50 achieved the best accuracy of 94.79%.")
st.markdown("---")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Dataset Images", "20,638")

with col2:
    st.metric("Disease Classes", "15")

with col3:
    st.metric("Best Model Accuracy", "94.79%")

st.markdown("---")
# ---------------------------------
# IMAGE UPLOAD
# ---------------------------------

st.markdown("---")
st.header("📷 Upload Plant Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------
# DISEASE PREDICTION
# ---------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Plant Leaf",
        width=350
    )

    # Resize image
    resized_image = image.resize((224, 224))

    # Convert image to array
    image_array = np.array(resized_image)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Measure model inference time (prediction latency)
    inference_start = time.perf_counter()
    predictions = model.predict(image_array, verbose=0)
    inference_end = time.perf_counter()
    prediction_time = inference_end - inference_start

    predicted_index = np.argmax(predictions[0])

    predicted_disease = class_names[predicted_index]

    confidence = float(predictions[0][predicted_index]) * 100

    # Display results
    st.markdown("---")
    st.header("🔍 Prediction Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Predicted Disease",
            predicted_disease.replace("_", " ")
        )

    with col2:
        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

    with col3:
        st.metric(
            "Prediction Time",
            f"{prediction_time * 1000:.2f} ms"
        )

    st.caption(
        "Prediction time measures model inference for this image; "
        "it excludes image upload and display time."
    )

    # Visual confidence indicator
    st.progress(confidence / 100)

    if confidence >= 90:
        st.success("High model confidence")
    elif confidence >= 70:
        st.warning("Moderate model confidence")
    else:
        st.error("Low model confidence - please verify the result")

# ---------------------------------
# GRAD-CAM EXPLAINABILITY
# ---------------------------------

def generate_gradcam(image_array, class_index):

    # Access ResNet50 base model
    resnet_base = model.get_layer("resnet50")

    # Last convolutional layer
    last_conv_layer = resnet_base.get_layer("conv5_block3_out")

    # Create Grad-CAM model
    grad_model = tf.keras.Model(
        inputs=resnet_base.input,
        outputs=last_conv_layer.output
    )

    # Apply the same preprocessing used during training
    augmented_image = model.layers[1](
        image_array, training=False
    )

    preprocessed_image = model.layers[2](augmented_image)

    # Calculate gradients
    with tf.GradientTape() as tape:

        conv_outputs = grad_model(
            preprocessed_image, training=False
        )

        tape.watch(conv_outputs)

        pooled = model.get_layer(
            "global_average_pooling2d"
        )(conv_outputs)

        dropped = model.get_layer(
            "dropout"
        )(pooled, training=False)

        predictions = model.get_layer("dense")(dropped)

        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)

    # Calculate heatmap
    weights = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights, axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# ---------------------------------
# DISPLAY GRAD-CAM
# ---------------------------------

if uploaded_file is not None:

    st.markdown("---")
    st.header("🔥 Grad-CAM Visualization")

    heatmap = generate_gradcam(
        image_array.astype("float32"),
        predicted_index
    )

    # Resize heatmap
    heatmap = cv2.resize(heatmap, (224, 224))

    # Convert heatmap into color
    heatmap_uint8 = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Original image
    original_image = np.array(resized_image)

    # Overlay heatmap
    overlay = cv2.addWeighted(
        original_image,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            original_image,
            caption="Original Leaf Image",
            use_container_width=True
        )

    with col2:
        st.image(
            overlay,
            caption="Grad-CAM Heatmap",
            use_container_width=True
        )

    st.info(
        "The highlighted regions indicate image areas "
        "that contributed to the model's prediction. "
        "This visualization is an explanation aid, "
        "not proof of disease."
    )

# ---------------------------------
# DISEASE INFORMATION & RECOMMENDATIONS
# ---------------------------------

if uploaded_file is not None:

    st.markdown("---")
    st.header("🌱 Disease Information & Recommendations")

    info = disease_info.get(predicted_disease)

    if info:

        st.subheader(
            predicted_disease.replace("_", " ")
        )

        st.write("### 📖 Description")
        st.write(info["description"])

        st.write("### 🔍 Common Symptoms")
        st.write(info["symptoms"])

        st.write("### 💡 Prevention & Management")
        st.write(info["recommendation"])

        st.info(
            "These recommendations are for educational purposes. "
            "Confirm the disease before applying any treatment."
        )

    else:
        st.warning(
            "Disease information is not currently available."
        )
st.markdown("---")
st.header("ℹ️ About This Project")

st.write("""
This project uses Deep Learning and Transfer Learning to identify
plant leaf diseases from uploaded images.

**Models Used:**
- ResNet50
- EfficientNetB0
- VGG16

**Best Model:** Fine-tuned ResNet50

**Dataset:** PlantVillage (15 classes, 20,638 images)

**Explainability:** Grad-CAM visualization helps identify
image regions that influenced the prediction.
""")


# ---------------------------------
# PROJECT FOOTER
# ---------------------------------

st.markdown("""
    <style>
    .project-footer {
        text-align: center;
        padding: 18px 8px 10px 8px;
        color: #607D68;
        font-size: 14px;
        border-top: 1px solid rgba(128, 128, 128, 0.25);
        margin-top: 30px;
    }
    .project-footer strong {
        color: #2E7D32;
        font-size: 16px;
    }
    </style>

    <div class="project-footer">
        <strong>🌿 Automated Plant Disease Detection</strong><br>
        Deep Learning • Transfer Learning • ResNet50 • Grad-CAM<br>
        PlantVillage Dataset — 15 Classes, 20,638 Images<br>
        <small>For educational purposes only. AI predictions should be
        verified before making plant-health treatment decisions.</small>
    </div>
""", unsafe_allow_html=True)
