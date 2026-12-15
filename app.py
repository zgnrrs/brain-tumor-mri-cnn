"""Canlı demo arayüzü: MRI görüntüsü yükle, sınıf olasılıklarını gör."""
import torch
import gradio as gr
from torchvision import transforms
from model import TumorCNN

device = "cpu"
ck = torch.load("best_model.pth", map_location=device)
classes = ck["classes"]

model = TumorCNN(len(classes))
model.load_state_dict(ck["state"])
model.eval()

tf = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])


def tahmin(img):
    x = tf(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].numpy()
    return {c: float(v) for c, v in zip(classes, p)}


gr.Interface(
    fn=tahmin,
    inputs=gr.Image(type="pil", label="MRI görüntüsü yükle"),
    outputs=gr.Label(num_top_classes=4, label="Tahmin"),
    title="Beyin MRI Tümör Sınıflandırıcı",
).launch()
