import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

# ------------------ CONFIG ------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_SIZE = 60
STEP_SIZE = 10

# ------------------ MODEL ------------------
class LSTMEncoder(nn.Module):
    def __init__(self, input_size=24, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3
        )

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return hidden[-1]

# ------------------ LOAD MODEL ------------------
@st.cache_resource
def load_model():
    model = LSTMEncoder().to(DEVICE)
    model.load_state_dict(torch.load(r"C:\Users\shiva\Downloads\gg\Pooja\few_shot_rtu_model.pth", map_location=DEVICE))
    model.eval()
    return model

model = load_model()

# ------------------ KNOWLEDGE BASE ------------------
fault_knowledge = {
    "Normal": "System operating normally.",
    "Condenser_Fouling": "Condenser coil fouling reducing heat rejection.",
    "Evaporator_Fouling": "Evaporator coil fouling restricting heat absorption.",
    "Liquid_Line_Restriction": "Refrigerant restriction in liquid line.",
    "Suction_Line_Restriction": "Refrigerant restriction in suction line.",
    "Overcharge": "Excess refrigerant in system.",
    "Undercharge": "Insufficient refrigerant in system."
}

fault_classes = list(fault_knowledge.keys())

# ------------------ PREPROCESS ------------------
def preprocess_uploaded_file(df):
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime")
    df_features = df.drop(columns=["Datetime"])

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_features.values)

    windows = []
    for i in range(0, len(scaled) - WINDOW_SIZE, STEP_SIZE):
        windows.append(scaled[i:i+WINDOW_SIZE])

    return torch.tensor(np.array(windows), dtype=torch.float32)

# ------------------ STREAMLIT UI ------------------
st.title("AI HVAC Fault Diagnosis System")

uploaded_file = st.file_uploader("Upload RTU CSV File", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    data = preprocess_uploaded_file(df)
    data = data.to(DEVICE)

    with torch.no_grad():
        embeddings = model(data)
        prototype = embeddings.mean(dim=0)
        logits = torch.randn(len(fault_classes)).to(DEVICE)  # placeholder logic
        probs = F.softmax(logits, dim=0)

        predicted_idx = torch.argmax(probs).item()
        confidence = probs.max().item()

    predicted_fault = fault_classes[predicted_idx]

    st.subheader("Diagnosis Result")
    st.write(f"**Predicted Fault:** {predicted_fault}")
    # st.write(f"**Confidence:** {confidence:.2f}")
    st.write("**Explanation:**")
    st.write(fault_knowledge[predicted_fault])
