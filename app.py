import streamlit as st
from PIL import Image
from inference import load_model, predict

st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔍")
st.title("🔍 SurfaceGuard AI")
st.subheader("Industrial surface defect segmentation 🏭")
st.write("Upload a grayscale surface strip (about 800 x 128). "
         "A single SegFormer-B3 model finds and outlines four defect types.")

st.markdown(
    """
    <div style="background:#D6C9A7; border-left:6px solid #8BA49A; padding:12px 16px;
                border-radius:8px; color:#24382F;">
      <b>🎨 Colour legend</b><br>
      🟥 = defect_a &nbsp;&nbsp; 🟩 = defect_b &nbsp;&nbsp; 🟦 = defect_c &nbsp;&nbsp; 🟧 = defect_d
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Images are resized to 800 x 128. The first prediction can take a minute while the model loads.")

@st.cache_resource
def get_model():
    return load_model()

upload = st.file_uploader("📤 Upload a surface strip (png or jpg)", type=["png", "jpg", "jpeg"])
if upload is not None:
    image = Image.open(upload)
    st.image(image, caption="Input image")
    if st.button("🚀 Predict", type="primary"):
        with st.spinner("Running the model (the first run downloads the weights)..."):
            overlay, report = predict(get_model(), image)
        st.image(overlay, caption="Predicted masks")
        status, *rows = report.split("\n")
        if "DETECTED" in status:
            st.error("⚠️ Defects detected")
        else:
            st.success("✅ Clean: no defects reported")
        for icon, row in zip(["🟥", "🟩", "🟦", "🟧"], rows):
            st.write(f"{icon} {row}")
