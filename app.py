import streamlit as st
from PIL import Image
from inference import load_model, predict

st.set_page_config(page_title="SurfaceGuard AI")
st.title("SurfaceGuard AI: industrial surface defect segmentation")
st.write("Single SegFormer-B3 model (not the full competition ensemble). Overlay colours: "
         "red = defect_a, green = defect_b, blue = defect_c, orange = defect_d. "
         "Images are resized to 800 x 128.")

@st.cache_resource
def get_model():
    return load_model()

upload = st.file_uploader("Upload a surface strip (png or jpg)", type=["png", "jpg", "jpeg"])
if upload is not None:
    image = Image.open(upload)
    st.image(image, caption="Input")
    if st.button("Predict"):
        with st.spinner("Running the model (the first run downloads the weights)..."):
            overlay, report = predict(get_model(), image)
        st.image(overlay, caption="Predicted masks")
        st.text(report)
