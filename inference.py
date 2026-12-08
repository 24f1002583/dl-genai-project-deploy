import numpy as np, torch
from PIL import Image
import segmentation_models_pytorch as smp
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

WEIGHTS_REPO = "huggy071226/surfaceguard-segformer-b3"
NAMES  = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = np.array([[230, 57, 70], [42, 157, 143], [69, 123, 255], [244, 162, 97]], dtype=np.float32)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)    # same as training
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
THRESHOLD = 0.5
GATE_N = [0, 250, 0, 250]                  # gate tuned for this checkpoint in the notebook
GATE_P = [0.995, 0.999, 0.995, 0.8]

def load_model():
    path = hf_hub_download(repo_id=WEIGHTS_REPO, filename="model.safetensors")
    model = smp.Segformer(encoder_name="mit_b3", encoder_weights=None, in_channels=3, classes=4, activation=None)
    model.load_state_dict(load_file(path))
    return model.eval()

def preprocess(pil):
    gray = pil.convert("L").resize((800, 128))                          # width 800, height 128
    g = np.asarray(gray, dtype=np.float32) / 255.0
    x = (np.stack([g] * 3, axis=-1) - MEAN) / STD                       # 3 identical channels, ImageNet normalisation
    return gray, torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float()

def predict(model, pil):
    gray, x = preprocess(pil)
    with torch.inference_mode():
        probs = torch.sigmoid(model(x))[0].numpy()                       # (4, 128, 800)
    canvas = np.stack([np.asarray(gray, dtype=np.float32)] * 3, axis=-1)
    lines, found = [], False
    for c in range(4):
        mask = probs[c] > THRESHOLD
        area, peak = int(mask.sum()), float(probs[c].max())
        if area >= max(GATE_N[c], 1) and peak >= GATE_P[c]:              # same keep-rule as the submission
            canvas[mask] = 0.5 * canvas[mask] + 0.5 * COLORS[c]
            lines.append(f"{NAMES[c]}: DETECTED ({area} px, peak probability {peak:.3f})")
            found = True
        else:
            lines.append(f"{NAMES[c]}: none (peak probability {peak:.3f})")
    status = "STATUS: DEFECTS DETECTED" if found else "STATUS: CLEAN, no defects reported"
    return Image.fromarray(canvas.astype(np.uint8)), status + "\n" + "\n".join(lines)
