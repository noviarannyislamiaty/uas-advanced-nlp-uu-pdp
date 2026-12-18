"""Demo asisten tanya-jawab UU Pelindungan Data Pribadi (UU PDP).

Menjalankan model RNN, GRU, dan GRU + Attention yang dilatih di UAS_nlp.ipynb.
Cara menjalankan di VS Code (terminal):
    pip install streamlit torch pandas
    streamlit run app_demo.py
File yang dibutuhkan di folder yang sama: model_baseline.pt, data.csv, hasil_evaluasi.csv (opsional).
"""
import os
import time

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

L = 40
device = "cpu"


# ------------------------------------------------------------------ kode model (sama dengan notebook)
def tok(s):
    return s.lower().split()


class Seq2Seq(nn.Module):
    def __init__(s, V, cell="GRU", emb=128, hid=256):
        super().__init__()
        s.emb = nn.Embedding(V, emb, padding_idx=0)
        rnn = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[cell]
        s.enc = rnn(emb, hid, batch_first=True)
        s.dec = rnn(emb, hid, batch_first=True)
        s.out = nn.Linear(hid, V)


class Attn(nn.Module):
    def __init__(s, hid):
        super().__init__()
        s.Wh = nn.Linear(hid, hid, bias=False)
        s.Ws = nn.Linear(hid, hid)
        s.v = nn.Linear(hid, 1, bias=False)

    def forward(s, q, H, mask):
        e = s.v(torch.tanh(s.Wh(H) + s.Ws(q).unsqueeze(1))).squeeze(-1).masked_fill(~mask, -1e9)
        a = torch.softmax(e, -1)
        return torch.bmm(a.unsqueeze(1), H).squeeze(1), a


class Seq2SeqAttn(nn.Module):
    def __init__(s, V, cell="GRU", emb=128, hid=256):
        super().__init__()
        s.emb = nn.Embedding(V, emb, padding_idx=0)
        rnn = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[cell]
        s.enc = rnn(emb, hid, batch_first=True)
        s.dec = rnn(emb + hid, hid, batch_first=True)
        s.att = Attn(hid)
        s.out = nn.Linear(2 * hid, V)

    def step(s, y, h, H, mask):
        q = h[0][-1] if isinstance(h, tuple) else h[-1]
        ctx, a = s.att(q, H, mask)
        o, h = s.dec(torch.cat([s.emb(y), ctx], -1).unsqueeze(1), h)
        return s.out(torch.cat([o.squeeze(1), ctx], -1)), h, a


@st.cache_resource
def muat():
    ck = torch.load("model_baseline.pt", map_location="cpu")
    itos = ck["itos"]
    vocab = {w: i for i, w in enumerate(itos)}
    models = {}
    for nama, state in ck["models"].items():
        m = (Seq2SeqAttn if "Attention" in nama else Seq2Seq)(len(itos), "RNN" if nama == "RNN" else "GRU")
        m.load_state_dict(state)
        m.eval()
        models[nama] = m
    return itos, vocab, models


@torch.no_grad()
def jawab(m, q, itos, vocab):
    x = [1] + [vocab.get(w, 3) for w in tok(q)][: L - 2] + [2]
    src = torch.tensor([x + [0] * (L - len(x))])
    y = torch.tensor([1])
    ids, att = [], []
    if hasattr(m, "att"):
        H, h = m.enc(m.emb(src))
        mask = src != 0
    else:
        _, h = m.enc(m.emb(src))
    for _ in range(L):
        if hasattr(m, "att"):
            lo, h, a = m.step(y, h, H, mask)
            att.append(a[0, : len(x)].tolist())
        else:
            o, h = m.dec(m.emb(y).unsqueeze(1), h)
            lo = m.out(o[:, 0])
        y = lo.argmax(-1)
        if y.item() == 2:
            break
        ids.append(y.item())
    return " ".join(itos[i] for i in ids), att, [itos[i] for i in x], [itos[i] for i in ids]


# ------------------------------------------------------------------ tampilan
st.set_page_config(page_title="Asisten UU PDP", page_icon="🔐", layout="wide")
st.title("🔐 Asisten Tanya-Jawab UU Pelindungan Data Pribadi")
st.caption("Baseline seq2seq RNN, GRU, dan GRU + Attention yang dilatih pada 521 pasangan tanya-jawab UU Nomor 27 Tahun 2022.")
if not os.path.exists("model_baseline.pt"):
    st.error("model_baseline.pt belum ada. Jalankan UAS_nlp.ipynb terlebih dahulu.")
    st.stop()
itos, vocab, models = muat()

CONTOH = ["Berapa lama batas waktu pemberitahuan kebocoran data?", "Apa saja yang termasuk data pribadi spesifik?",
          "Kapan perusahaan wajib menunjuk pejabat pelindungan data pribadi?", "Berapa denda administratif maksimal dalam UU PDP?",
          "Apakah saya berhak meminta data pribadi saya dihapus?"]
t1, t2, t3, t4 = st.tabs(["💬 Tanya jawab", "⚖️ Bandingkan model", "📊 Hasil evaluasi", "🗂️ Dataset"])

with t1:
    nama = st.selectbox("Model", list(models), index=len(models) - 1)
    pilih = st.selectbox("Contoh pertanyaan", ["(tulis sendiri)"] + CONTOH)
    q = st.text_input("Pertanyaan", "" if pilih == "(tulis sendiri)" else pilih)
    if st.button("Jawab", type="primary") and q.strip():
        t0 = time.perf_counter()
        teks, att, src, out = jawab(models[nama], q, itos, vocab)
        dt = (time.perf_counter() - t0) * 1000
        st.success(teks or "(model tidak menghasilkan jawaban)")
        st.caption(f"{nama} · {dt:.1f} ms · {len(out) + 1} token")
        if att:
            st.markdown("**Bobot atensi** (baris = kata jawaban, kolom = kata pertanyaan)")
            df = pd.DataFrame(att, index=[f"{i}. {w}" for i, w in enumerate(out + ['<eos>'])][: len(att)],
                              columns=[f"{j}. {w}" for j, w in enumerate(src)])  # nama kolom unik bila ada kata berulang
            st.dataframe(df.style.background_gradient(cmap="Blues", axis=1).format("{:.2f}"), use_container_width=True)

with t2:
    q2 = st.text_input("Pertanyaan untuk semua model", CONTOH[0])
    if st.button("Bandingkan"):
        rows = []
        for k, m in models.items():
            t0 = time.perf_counter()
            teks = jawab(m, q2, itos, vocab)[0]
            rows.append({"Model": k, "Jawaban": teks, "Latensi (ms)": round((time.perf_counter() - t0) * 1000, 1)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with t3:
    if os.path.exists("hasil_evaluasi.csv"):
        h = pd.read_csv("hasil_evaluasi.csv")
        st.dataframe(h.round(4).fillna("—"), use_container_width=True, hide_index=True)
    if os.path.exists("manual_eval.csv"):
        me = pd.read_csv("manual_eval.csv")
        g = me.groupby("model", sort=False)[["kebenaran", "kelancaran", "relevansi"]].mean()
        g["skor manual"] = g.mean(axis=1)
        st.markdown("**Evaluasi manual (30 sampel, skala 1–5)**")
        st.dataframe(g.round(2), use_container_width=True)

with t4:
    d = pd.read_csv("data.csv")
    st.metric("Jumlah pasangan tanya-jawab", len(d))
    st.dataframe(d, use_container_width=True, hide_index=True, height=420)
