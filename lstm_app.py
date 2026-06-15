import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
import pandas as pd

st.set_page_config(page_title="LSTM Explorer", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main { background: #0d1117; }
h1 { font-family: 'JetBrains Mono', monospace; color: #58a6ff; letter-spacing: -1px; }
h2, h3 { color: #c9d1d9; }
.metric-box {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 8px; padding: 16px; margin: 8px 0;
}
.stButton>button {
    background: #238636; color: white; border: none;
    border-radius: 6px; font-weight: 600; width: 100%;
    padding: 10px; font-size: 15px;
}
.stButton>button:hover { background: #2ea043; }
.info-card {
    background: #161b22; border-left: 3px solid #58a6ff;
    padding: 12px 16px; border-radius: 4px; margin: 8px 0;
    color: #8b949e; font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 LSTM — Long Short-Term Memory")
st.markdown("<p style='color:#8b949e;font-size:16px;'>Train an LSTM network on synthetic time-series data with custom hyperparameters</p>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚙️ Hyperparameters")
    st.markdown("---")
    units = st.slider("LSTM Units", 8, 256, 64, 8, help="Number of memory cells per LSTM layer")
    num_layers = st.slider("LSTM Layers", 1, 4, 2)
    seq_len = st.slider("Sequence Length", 10, 100, 30, 5)
    batch_size = st.selectbox("Batch Size", [8, 16, 32, 64, 128], index=2)
    epochs = st.slider("Epochs", 5, 100, 20, 5)
    lr = st.select_slider("Learning Rate", [0.0001, 0.0005, 0.001, 0.005, 0.01], value=0.001)
    dropout = st.slider("Dropout Rate", 0.0, 0.5, 0.2, 0.05)
    n_samples = st.slider("Training Samples", 200, 2000, 500, 100)
    st.markdown("---")
    st.markdown("### 📥 Custom Input")
    user_seq = st.text_area("Enter a time series (comma-separated):", "0.1,0.4,0.7,0.9,0.6,0.3,0.1,0.5,0.8,0.95")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📖 How LSTM Works")
    st.markdown("""<div class='info-card'>
    LSTMs solve the <b>vanishing gradient problem</b> in vanilla RNNs via three gates:<br><br>
    🔵 <b>Forget Gate</b> — decides what to discard from cell state<br>
    🟢 <b>Input Gate</b> — decides what new info to store<br>
    🔴 <b>Output Gate</b> — decides what to output based on cell state<br><br>
    The <b>cell state</b> acts as a highway for long-range dependencies.
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown("### 🔧 Config Summary")
    st.markdown(f"""<div class='metric-box'>
    <p style='color:#58a6ff;margin:2px'>Units: <b>{units}</b></p>
    <p style='color:#58a6ff;margin:2px'>Layers: <b>{num_layers}</b></p>
    <p style='color:#58a6ff;margin:2px'>Seq Len: <b>{seq_len}</b></p>
    <p style='color:#58a6ff;margin:2px'>Batch: <b>{batch_size}</b></p>
    <p style='color:#58a6ff;margin:2px'>Epochs: <b>{epochs}</b></p>
    <p style='color:#58a6ff;margin:2px'>LR: <b>{lr}</b></p>
    </div>""", unsafe_allow_html=True)

if st.button("🚀 Train LSTM Model"):
    np.random.seed(42)
    t = np.linspace(0, 4 * np.pi, n_samples + seq_len)
    series = np.sin(t) + 0.1 * np.random.randn(len(t))

    X, y = [], []
    for i in range(n_samples):
        X.append(series[i:i+seq_len])
        y.append(series[i+seq_len])
    X, y = np.array(X)[..., np.newaxis], np.array(y)

    model = Sequential()
    for i in range(num_layers):
        return_seq = (i < num_layers - 1)
        if i == 0:
            model.add(LSTM(units, return_sequences=return_seq, input_shape=(seq_len, 1), dropout=dropout))
        else:
            model.add(LSTM(units, return_sequences=return_seq, dropout=dropout))
    model.add(Dense(1))
    model.compile(optimizer=Adam(lr), loss='mse')

    progress = st.progress(0, text="Training...")
    loss_log = []
    for ep in range(epochs):
        h = model.fit(X, y, batch_size=batch_size, epochs=1, verbose=0)
        loss_log.append(h.history['loss'][0])
        progress.progress((ep+1)/epochs, text=f"Epoch {ep+1}/{epochs} — Loss: {loss_log[-1]:.5f}")

    progress.empty()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.patch.set_facecolor('#0d1117')

    axes[0].plot(loss_log, color='#58a6ff', linewidth=2)
    axes[0].set_title("Training Loss", color='#c9d1d9')
    axes[0].set_facecolor('#161b22')
    axes[0].tick_params(colors='#8b949e')
    axes[0].set_xlabel("Epoch", color='#8b949e')
    axes[0].set_ylabel("MSE Loss", color='#8b949e')

    preds = model.predict(X, verbose=0).flatten()
    axes[1].plot(y[:80], label="Actual", color='#3fb950', linewidth=1.5)
    axes[1].plot(preds[:80], label="Predicted", color='#f78166', linewidth=1.5, linestyle='--')
    axes[1].set_title("Predictions vs Actual (first 80)", color='#c9d1d9')
    axes[1].set_facecolor('#161b22')
    axes[1].tick_params(colors='#8b949e')
    axes[1].legend(facecolor='#161b22', labelcolor='#c9d1d9')

    plt.tight_layout()
    st.pyplot(fig)

    c1, c2, c3 = st.columns(3)
    final_loss = loss_log[-1]
    c1.metric("Final Loss (MSE)", f"{final_loss:.5f}")
    c2.metric("Parameters", f"{model.count_params():,}")
    c3.metric("Total Layers", num_layers + 1)

    st.markdown("### 🔮 Predict from Your Sequence")
    try:
        vals = [float(x.strip()) for x in user_seq.split(",")]
        if len(vals) >= seq_len:
            inp = np.array(vals[-seq_len:]).reshape(1, seq_len, 1)
            pred_val = model.predict(inp, verbose=0)[0][0]
            st.success(f"**Next predicted value:** `{pred_val:.4f}`")
        else:
            st.warning(f"Need at least {seq_len} values. You provided {len(vals)}.")
    except Exception as e:
        st.error(f"Invalid input: {e}")

    st.markdown("### 🏗️ Model Architecture")
    arch_lines = []
    model.summary(print_fn=lambda x: arch_lines.append(x))
    st.code("\n".join(arch_lines), language="text")