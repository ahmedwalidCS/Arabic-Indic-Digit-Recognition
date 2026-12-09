import streamlit as st
import cv2
import numpy as np

from PIL import Image, ImageOps

from segmentation.image_processing import segment_image
from inference.predict import predict_digits


# ==================================================
# 1. Page Configuration
# ==================================================

st.set_page_config(
    page_title="Arabic-Indic Digit Recognition",
    page_icon="🔢",
    layout="wide"
)


# ==================================================
# 2. Custom Styling
# ==================================================

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 17px;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    background-color: rgba(100, 150, 100, 0.12);
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. Main Title
# ==================================================

st.markdown(
    '<div class="main-title">'
    'Arabic-Indic Handwritten Digit Recognition'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Handwritten Number Recognition System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 4. Sidebar - Model Settings
# ==================================================

st.sidebar.title("Model Settings")

st.sidebar.write(
    "Choose the AI model you want to use."
)

selected_model = st.sidebar.selectbox(
    "Choose a Model",
    [
        "Custom CNN",
        "MobileNetV2",
        "Compare Both Models"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("About Models")

st.sidebar.write(
    "**Custom CNN**"
)

st.sidebar.caption(
    "A custom Convolutional Neural Network "
    "trained on Arabic handwritten digits."
)

st.sidebar.write(
    "**MobileNetV2**"
)

st.sidebar.caption(
    "A Transfer Learning model based on "
    "pretrained ImageNet weights."
)


# ==================================================
# 5. Image Input Selection
# ==================================================

st.subheader("Input Image")

input_method = st.radio(
    "Choose Image Input Method",
    [
        "Upload Image",
        "Take Photo"
    ],
    horizontal=True
)


# ==================================================
# 6. Upload Image or Camera
# ==================================================

if input_method == "Upload Image":

    image_file = st.file_uploader(
        "Upload an image containing handwritten digits",
        type=["jpg", "jpeg", "png"]
    )

else:

    image_file = st.camera_input(
        "Take a photo of handwritten digits"
    )


# ==================================================
# 7. Process Uploaded Image
# ==================================================

if image_file is not None:

    try:

        # Read Image
        pil_image = Image.open(image_file)

        # Correct Image Orientation
        pil_image = ImageOps.exif_transpose(pil_image)

        # Convert to RGB
        pil_image = pil_image.convert("RGB")

        # Convert PIL Image to NumPy
        image = np.array(pil_image)

        # Convert RGB to BGR for OpenCV
        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )


        # ==================================================
        # 8. Display Original Image
        # ==================================================

        st.subheader("Uploaded Image")

        st.image(
            pil_image,
            caption="Original Image",
            use_container_width=True
        )


        # ==================================================
        # 9. Recognition Button
        # ==================================================

        if st.button(
            "Recognize Number",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "AI Models are processing your image..."
            ):

                # ==================================================
                # 10. Image Segmentation
                # ==================================================

                digit_images, digit_boxes, result_image = (
                    segment_image(image)
                )


                # Check Detected Digits
                if len(digit_images) == 0:

                    st.error(
                        "No digits detected. "
                        "Please upload a clearer image."
                    )

                else:

                    # ==================================================
                    # 11. Model Prediction
                    # ==================================================

                    if selected_model == "Compare Both Models":

                        # Custom CNN Prediction
                        (
                            custom_predictions,
                            custom_confidences,
                            custom_number
                        ) = predict_digits(
                            digit_images,
                            "Custom CNN"
                        )


                        # MobileNetV2 Prediction
                        (
                            mobile_predictions,
                            mobile_confidences,
                            mobile_number
                        ) = predict_digits(
                            digit_images,
                            "MobileNetV2"
                        )

                    else:

                        # Selected Model Prediction
                        (
                            predictions,
                            confidences,
                            final_number
                        ) = predict_digits(
                            digit_images,
                            selected_model
                        )


                    # ==================================================
                    # 12. Recognition Status
                    # ==================================================

                    st.success(
                        "Recognition Completed Successfully!"
                    )


                    # ==================================================
                    # 13. Final Recognition Results
                    # ==================================================

                    st.header("Recognition Results")

                    if selected_model == "Compare Both Models":

                        col1, col2 = st.columns(2)

                        with col1:

                            st.markdown(
                                "### Custom CNN"
                            )

                            st.markdown(
                                f'<div class="result-box">'
                                f'<h1>{custom_number}</h1>'
                                f'</div>',
                                unsafe_allow_html=True
                            )

                        with col2:

                            st.markdown(
                                "### MobileNetV2"
                            )

                            st.markdown(
                                f'<div class="result-box">'
                                f'<h1>{mobile_number}</h1>'
                                f'</div>',
                                unsafe_allow_html=True
                            )


                        # Check Model Agreement
                        st.write("")

                        if custom_number == mobile_number:

                            st.success(
                                "Both models agree on the final number!"
                            )

                        else:

                            st.warning(
                                "The models produced different results."
                            )


                    else:

                        st.markdown(
                            f'<div class="result-box">'
                            f'<h1>{final_number}</h1>'
                            f'</div>',
                            unsafe_allow_html=True
                        )


                    # ==================================================
                    # 14. Detection Statistics
                    # ==================================================

                    st.write("")

                    st.subheader("Detection Statistics")

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Detected Digits",
                            len(digit_boxes)
                        )

                    with col2:

                        st.metric(
                            "Processed Digits",
                            len(digit_images)
                        )

                    with col3:

                        st.metric(
                            "Selected Model",
                            "Both" if selected_model == "Compare Both Models"
                            else selected_model
                        )


                    # ==================================================
                    # 15. Individual Digit Predictions
                    # ==================================================

                    st.divider()

                    st.header(
                        "Individual Digit Predictions"
                    )

                    columns = st.columns(
                        min(len(digit_images), 5)
                    )

                    for i in range(len(digit_images)):

                        with columns[i % len(columns)]:

                            # Display Digit Image
                            st.image(
                                digit_images[i],
                                caption=f"Digit {i + 1}",
                                width=100
                            )


                            if selected_model == "Compare Both Models":

                                # Custom CNN Results
                                st.markdown(
                                    "**Custom CNN**"
                                )

                                st.write(
                                    f"Prediction: "
                                    f"{custom_predictions[i]}"
                                )

                                st.progress(
                                    min(
                                        max(
                                            custom_confidences[i] / 100,
                                            0.0
                                        ),
                                        1.0
                                    )
                                )

                                st.caption(
                                    f"Confidence: "
                                    f"{custom_confidences[i]:.2f}%"
                                )

                                st.divider()


                                # MobileNetV2 Results
                                st.markdown(
                                    "**MobileNetV2**"
                                )

                                st.write(
                                    f"Prediction: "
                                    f"{mobile_predictions[i]}"
                                )

                                st.progress(
                                    min(
                                        max(
                                            mobile_confidences[i] / 100,
                                            0.0
                                        ),
                                        1.0
                                    )
                                )

                                st.caption(
                                    f"Confidence: "
                                    f"{mobile_confidences[i]:.2f}%"
                                )


                            else:

                                # Selected Model Result
                                st.write(
                                    f"Prediction: {predictions[i]}"
                                )

                                st.progress(
                                    min(
                                        max(
                                            confidences[i] / 100,
                                            0.0
                                        ),
                                        1.0
                                    )
                                )

                                st.caption(
                                    f"Confidence: "
                                    f"{confidences[i]:.2f}%"
                                )


                    # ==================================================
                    # 16. Segmentation Visualization
                    # ==================================================

                    st.divider()

                    st.header(
                        "Segmentation Result"
                    )

                    result_rgb = cv2.cvtColor(
                        result_image,
                        cv2.COLOR_BGR2RGB
                    )

                    st.image(
                        result_rgb,
                        caption="Detected Digits and Bounding Boxes",
                        use_container_width=True
                    )


                    # ==================================================
                    # 17. Additional Information
                    # ==================================================

                    with st.expander(
                        "View Bounding Box Coordinates"
                    ):

                        for i, box in enumerate(digit_boxes):

                            st.write(
                                f"Digit {i + 1}: {box}"
                            )


    except Exception as error:

        st.error(
            f"An error occurred: {error}"
        )

        st.info(
            "Please check the image and try again."
        )


# ==================================================
# 18. Footer
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

    Arabic-Indic Handwritten Digit Recognition

    <br>

    Developed using PyTorch, OpenCV and Streamlit

    </div>
    """,
    unsafe_allow_html=True
)