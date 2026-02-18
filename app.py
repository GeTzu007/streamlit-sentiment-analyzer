import json
import io
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from typing import Dict, List, Tuple
import altair as alt  

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

from utils_preprocess import clean_keep_emoji_infer

ARTIFACTS_DIR = Path("artifacts")
LABEL_FALLBACK = {0: "Negatif", 1: "Netral", 2: "Positif"}

st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="😒",
    layout="centered"
)

@st.cache_resource(show_spinner=False)
def load_artifacts(model_name: str):
   
    model_path = ARTIFACTS_DIR / f"model_{model_name.lower()}.h5"
    if not model_path.exists():
        altp = ARTIFACTS_DIR / f"model_{model_name.lower()}.keras"
        if altp.exists():
            model_path = altp

    with open(ARTIFACTS_DIR / "tokenizer.json", "r", encoding="utf-8") as f:
        tok = tokenizer_from_json(json.load(f))

    meta_path = ARTIFACTS_DIR / "meta.json"
    if meta_path.exists():
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        max_len = int(meta.get("max_len", 64))
        lm = meta.get("label_map", None)
        if isinstance(lm, dict):
            label_map = {int(k) if isinstance(k, str) else k: v for k, v in lm.items()}
        else:
            label_map = LABEL_FALLBACK
    else:
        max_len = 64
        label_map = LABEL_FALLBACK

    model = load_model(str(model_path))
    return model, tok, max_len, label_map

def _get_oov_id(tokenizer) -> int:
   
    tok = getattr(tokenizer, "oov_token", None)
    if tok and tok in tokenizer.word_index:
        return tokenizer.word_index[tok]
    if "<OOV>" in tokenizer.word_index:
        return tokenizer.word_index["<OOV>"]
    return 1

def prep_batch(texts: List[str], tokenizer, max_len: int) -> Tuple[np.ndarray, List[str]]:
    
    cleaned = [clean_keep_emoji_infer(t) for t in texts]
    seqs = tokenizer.texts_to_sequences(cleaned)
    
    oov_id = _get_oov_id(tokenizer)
    fixed_seqs = []
    for raw, s in zip(cleaned, seqs):
        if (not s) and str(raw).strip():
            fixed_seqs.append([oov_id])
        else:
            fixed_seqs.append(s)

    X = pad_sequences(fixed_seqs, maxlen=max_len, padding="post", truncating="post")
    return X, cleaned

def predict_one(text: str, model, tokenizer, max_len: int, label_map: Dict[int, str]) -> Tuple[str, Dict[str, float]]:
    X, _ = prep_batch([text], tokenizer, max_len)
    p = model.predict(X, verbose=0)[0]
    idx = int(np.argmax(p))
    probs = {label_map[i]: float(p[i]) for i in range(len(p))}
    return label_map[idx], probs

def predict_many(texts: List[str], model, tokenizer, max_len: int, label_map: Dict[int, str]) -> pd.DataFrame:
    X, cleaned = prep_batch(texts, tokenizer, max_len)
    P = model.predict(X, verbose=0)
    idxs = np.argmax(P, axis=1)
    labels = [label_map[int(i)] for i in idxs]

    df = pd.DataFrame({"text": texts, "clean_text": cleaned, "label": labels})
    for i in range(P.shape[1]):
        df[f"prob_{label_map[i]}"] = P[:, i]
    return df

st.title("😁😤 Sentiment Analyzer")
with st.sidebar:
    st.header("⚙️ Pengaturan")
    model_choice = st.radio("Pilih algoritma/model:", ["BiLSTM", "LSTM"], horizontal=True)
    st.write("---")
    input_mode = st.radio("Mode input:", ["Teks tunggal", "Batch"], horizontal=False)
with st.spinner("Memuat model & tokenizer"):
    model, tokenizer, MAX_LEN, LABEL_MAP = load_artifacts(model_choice)

if input_mode == "Teks tunggal":
    col1, col2 = st.columns([15, 1])
    with col1:
        text = st.text_area(
            "Tulis kalimat di sini:",
            height=150,
            placeholder="Contoh: Program ini keren banget 😊🔥 atau cukup emoji saja: 😡"
        )
        go = st.button("Prediksi", type="primary", use_container_width=True)

    if go and text.strip():
        label, probs = predict_one(text, model, tokenizer, MAX_LEN, LABEL_MAP)
        st.subheader("Hasil")
        st.write("**Label:**", f":blue[{label}]")

        st.write("**Confidence per kelas:**")
        conf_df = pd.DataFrame({"kelas": list(probs.keys()), "confidence": list(probs.values())})
        conf_df = conf_df.sort_values("confidence", ascending=False, ignore_index=True)
        st.bar_chart(conf_df.set_index("kelas"))
        st.dataframe(conf_df.style.format({"confidence": "{:.4f}"}), use_container_width=True)

else:
    st.write("**Upload CSV/XLSX** yang berisi beberapa teks, lalu pilih kolom teks yang akan diprediksi.")
    file = st.file_uploader(
        "Pilih file CSV/XLSX",
        type=["csv", "xlsx"],
        accept_multiple_files=False
    )

    if file is not None:
        name = (file.name or "").lower()
        try:
            if name.endswith(".csv"):
                try:
                    df = pd.read_csv(file)
                except Exception:
                    file.seek(0)
                    df = pd.read_csv(file, sep=";")
            elif name.endswith(".xlsx"):
               
                try:
                    df = pd.read_excel(file, engine="openpyxl")
                except Exception:
                    file.seek(0)
                    df = pd.read_excel(file)  
            else:
                st.error("Format file tidak dikenali, harap unggah .csv atau .xlsx")
                df = pd.DataFrame()
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
            df = pd.DataFrame()

        if df.empty:
            st.warning("File kosong atau gagal dibaca")
        else:
            st.success(f"File terdeteksi. Bentuk: {df.shape}")
            text_col = st.selectbox("Kolom teks:", df.columns.tolist())
            run = st.button("Prediksi Batch", type="primary", use_container_width=True)

            if run:
                texts = df[text_col].astype(str).fillna("").tolist()
                with st.spinner("Memproses & memprediksi"):
                    out = predict_many(texts, model, tokenizer, MAX_LEN, LABEL_MAP)

                res = pd.concat(
                    [df.reset_index(drop=True),
                     out[["label"] + [c for c in out.columns if c.startswith("prob_")]]],
                    axis=1
                )

                st.subheader("Hasil")
                st.dataframe(res.head(50), use_container_width=True)
                
                st.subheader("Distribusi Label (Persentase)")
                dist = res["label"].value_counts(dropna=False).rename_axis("label").reset_index(name="count")
                total = dist["count"].sum()
                dist["percent_frac"] = dist["count"] / total
                dist["percent_label"] = (dist["percent_frac"] * 100).round(2).astype(str) + "%"

              
                bars = alt.Chart(dist).mark_bar().encode(
                    x=alt.X("label:N", title="Label"),
                    y=alt.Y("percent_frac:Q", title="Persentase", axis=alt.Axis(format="%"))
                )
                text = alt.Chart(dist).mark_text(dy=-6).encode(
                    x="label:N",
                    y="percent_frac:Q",
                    text="percent_label:N"
                )
                st.altair_chart((bars + text).properties(width="container", height=300), use_container_width=True)

              
                st.dataframe(
                    dist[["label", "count", "percent_label"]]
                        .rename(columns={"label": "Label", "count": "Jumlah", "percent_label": "Persentase"}),
                    use_container_width=True
                )

               
                buff = io.StringIO()
                res.to_csv(buff, index=False, encoding="utf-8-sig")
                st.download_button(
                    label="Download Hasil (CSV)",
                    data=buff.getvalue(),
                    file_name="sentiment_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )



