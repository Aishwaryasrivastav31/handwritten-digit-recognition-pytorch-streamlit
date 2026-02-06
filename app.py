import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import io

# ───────────────────────────────────────────────
# 1. Model class (bilkul wahi jo tune training mein use kiya tha)
# ───────────────────────────────────────────────
class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.network(x)

# ───────────────────────────────────────────────
# 2. Model load karo (important!)
# ───────────────────────────────────────────────
@st.cache_resource   # ← sirf ek baar load hota hai → fast re-runs
def load_model():
    model = SimpleNN()
    try:
        model.load_state_dict(torch.load("my_mnist_model.pth", map_location="cpu"))
        model.eval()
        return model
    except Exception as e:
        st.error(f"Model load nahi hua: {e}")
        return None

model = load_model()
if model is None:
    st.stop()

# ───────────────────────────────────────────────
# 3. Predict function (tera wala + thoda safe bana diya)
# ───────────────────────────────────────────────
def predict_single_image(pil_image):
    if pil_image is None:
        return None, None

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    try:
        img_tensor = transform(pil_image).unsqueeze(0)  # [1, 1, 28, 28]
        
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred].item() * 100
            
        return pred, confidence
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None

# ───────────────────────────────────────────────
# 4. Streamlit UI (simple canvas + file uploader dono)
# ───────────────────────────────────────────────
st.title("Handwritten Digit Recognizer (MNIST)")

option = st.radio("Kaise image daaloge?", ["Draw here ✍️", "Upload image 📁"])

if option == "Draw here ✍️":
    st.write("Canvas pe digit banao (black pen, white background best hai)")
    
    canvas_result = st.canvas(
        fill_color="rgba(0, 0, 0, 0)",  # transparent bg
        stroke_width=20,
        stroke_color="#000000",
        background_color="#FFFFFF",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas"
    )
    
    if canvas_result.image_data is not None:
        # Canvas se PIL Image banao
        img = Image.fromarray(canvas_result.image_data.astype('uint8'), 'RGBA')
        img = img.convert("L")           # grayscale
        # Optional: invert agar white bg pe black digit draw kiya
        # img = Image.eval(img, lambda x: 255 - x)   # ← try karna agar predict galat aaye

        pred, conf = predict_single_image(img)
        if pred is not None:
            st.success(f"Predicted Digit: **{pred}**")
            st.write(f"Confidence: **{conf:.1f}%**")
            st.image(img.resize((140,140)), caption="Your drawing")

else:  # Upload
    uploaded_file = st.file_uploader("PNG/JPG image upload karo", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img.resize((140,140)), caption="Uploaded image")
        
        # Agar RGB hai to grayscale + resize predict function khud handle karega
        pred, conf = predict_single_image(img)
        if pred is not None:
            st.success(f"Predicted Digit: **{pred}**")
            st.write(f"Confidence: **{conf:.1f}%**")