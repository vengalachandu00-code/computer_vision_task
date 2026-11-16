
import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO

# ==========================================
# 1. STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Glove Safety Detection",
    page_icon="🧤",
    layout="wide"
)

st.title("🧤 Glove Safety Detection System")
st.write(
    "AI-powered detection of bare hands and "
    "glove-protected hands using YOLO."
)

# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_PATH = "model/best.pt"


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


try:
    model = load_model()
    st.success("YOLO model loaded successfully!")

except Exception as e:
    st.error(f"Unable to load YOLO model: {e}")
    st.stop()


# Get actual class names from trained model
names = model.names

if isinstance(names, list):
    names = dict(enumerate(names))

with st.expander("View Model Information"):
    st.write("Model classes:", names)
    st.write("Number of classes:", len(names))


# ==========================================
# 3. IMAGE UPLOAD
# ==========================================

st.subheader("Upload Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=1.00,
    value=0.25,
    step=0.05
)

# ==========================================
# 4. IMAGE PROCESSING
# ==========================================

if uploaded_file is not None:

    # Read uploaded image using OpenCV
    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    # Decode image into OpenCV format (BGR)
    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Invalid image. Please upload a valid image.")
        st.stop()

    st.subheader("Original Uploaded Image")

    # Convert BGR to RGB for Streamlit display
    original_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        original_rgb,
        caption="Original Image",
        width="stretch"
    )

    # ======================================
    # 5. YOLO DETECTION
    # ======================================

    if st.button(
        "🔍 Detect Gloves",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Analyzing image using YOLO..."):

            try:
                results = model.predict(
                    source=image,
                    conf=confidence,
                    imgsz=640,
                    verbose=False
                )

                result = results[0]

                # Draw bounding boxes
                annotated_image = result.plot()

                # Count detected classes
                class_counts = {
                    int(class_id): 0
                    for class_id in names.keys()
                }

                if (
                    result.boxes is not None
                    and len(result.boxes) > 0
                ):

                    class_ids = (
                        result.boxes.cls
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    for class_id in class_ids:
                        class_counts[class_id] = (
                            class_counts.get(class_id, 0) + 1
                        )

                total_detections = sum(class_counts.values())

                # Convert annotated image BGR to RGB
                annotated_rgb = cv2.cvtColor(
                    annotated_image,
                    cv2.COLOR_BGR2RGB
                )

                # ==================================
                # 6. DISPLAY DETECTION RESULTS
                # ==================================

                st.divider()
                st.subheader("Detection Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        annotated_rgb,
                        caption="YOLO Detection Output",
                        width="stretch"
                    )

                with col2:

                    st.subheader("Detection Summary")

                    st.metric(
                        "Total Detections",
                        total_detections
                    )

                    for class_id, class_name in names.items():

                        count = class_counts.get(
                            int(class_id), 0
                        )

                        st.metric(
                            label=str(class_name),
                            value=count
                        )

                    if total_detections == 0:
                        st.warning(
                            "No objects detected. "
                            "Try another image or reduce "
                            "the confidence threshold."
                        )
                    else:
                        st.success(
                            f"{total_detections} object(s) detected!"
                        )

                # ==================================
                # 7. DOWNLOAD DETECTION IMAGE
                # ==================================

                success, encoded_image = cv2.imencode(
                    ".png",
                    annotated_image
                )

                if success:

                    st.download_button(
                        label="⬇️ Download Detection Image",
                        data=encoded_image.tobytes(),
                        file_name="glove_detection_result.png",
                        mime="image/png",
                        use_container_width=True
                    )

                else:
                    st.error("Unable to encode output image.")

            except Exception as e:
                st.error(f"Detection failed: {e}")

else:
    st.info("Please upload an image to start detection.")


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "Glove Safety Detection "
)
