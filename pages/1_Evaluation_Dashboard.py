import streamlit as st
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="Model Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Model Evaluation Dashboard")
st.write("Performance comparison between Custom CNN and MobileNetV2")

# Model Results
results = {
    "Metric": [
        "Test Accuracy (%)",
        "Test Loss",
        "Training Time (seconds)",
        "Inference Time (ms)",
        "Model Size (MB)",
        "Total Parameters"
    ],

    "Custom CNN": [
        98.99,
        0.047,
        213.44,
        0.4759,
        1.61,
        421642
    ],

    "MobileNetV2": [
        98.70,
        0.0449,
        1406.21,
        6.4923,
        8.77,
        2236682
    ]
}

df = pd.DataFrame(results)

# Display Comparison Table
st.subheader("Performance Comparison")
st.dataframe(df, use_container_width=True)

# Accuracy
st.subheader("Test Accuracy")

accuracy_data = pd.DataFrame({
    "Model": ["Custom CNN", "MobileNetV2"],
    "Accuracy": [98.99, 98.70]
})

st.bar_chart(
    accuracy_data,
    x="Model",
    y="Accuracy"
)

# Training Time
st.subheader("Training Time (Seconds)")

training_data = pd.DataFrame({
    "Model": ["Custom CNN", "MobileNetV2"],
    "Training Time": [213.44, 1406.21]
})

st.bar_chart(
    training_data,
    x="Model",
    y="Training Time"
)

# Model Size
st.subheader("Model Size (MB)")

size_data = pd.DataFrame({
    "Model": ["Custom CNN", "MobileNetV2"],
    "Size": [1.61, 8.77]
})

st.bar_chart(
    size_data,
    x="Model",
    y="Size"
)

# Final Conclusion
st.subheader("Conclusion")

st.success(
    "Custom CNN achieved slightly higher test accuracy, "
    "with a smaller model size and faster measured inference."
)

st.info(
    "Note: Inference time was measured using different input resolutions: "
    "28×28 for Custom CNN and 224×224 for MobileNetV2. "
    "Therefore, this timing comparison is not a perfectly equal-input comparison."
)

# Real-World Evaluation
st.header("Real-World Evaluation")

st.write(
    "Testing both models on 30 handwritten digit images "
    "written by a real person."
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Custom CNN Accuracy",
        value="100%",
        delta="30 / 30 Correct"
    )

with col2:
    st.metric(
        label="MobileNetV2 Accuracy",
        value="100%",
        delta="30 / 30 Correct"
    )

# Results Table
real_world_results = pd.DataFrame({
    "Model": ["Custom CNN", "MobileNetV2"],
    "Correct Predictions": [30, 30],
    "Total Images": [30, 30],
    "Accuracy (%)": [100.0, 100.0]
})

st.subheader("Real-World Test Results")

st.dataframe(
    real_world_results,
    use_container_width=True
)

st.warning(
    "Important: These results are based on only 30 handwritten images "
    "written by one person. More samples from different people are "
    "needed to evaluate generalization."
)