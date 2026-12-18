# Asisten Tanya-Jawab UU Pelindungan Data Pribadi

Proyek UAS Advanced NLP: asisten tanya-jawab domain-spesifik untuk Undang-Undang Nomor 27 Tahun 2022 tentang
Pelindungan Data Pribadi (UU PDP).

- Nama: Noviaranny Islamiaty
- NIM: 251012000010
- Dosen pengampu: Dr. Eng. Ahmad Musyafa, S.Kom., M.Kom.
- Program Studi Teknik Informatika S-2, Universitas Pamulang

## Isi repositori

| Berkas | Isi |
|---|---|
| `UAS_nlp.ipynb` | Notebook utama (sudah dijalankan): data, baseline seq2seq, Transformer, LoRA, Ollama, evaluasi |
| `UAS_nlp.py` | Versi skrip Python dari notebook |
| `data.csv` | 521 pasangan tanya-jawab (kolom `question`, `answer`) |
| `app_demo.py` | Aplikasi demo Streamlit |
| `model_baseline.pt` | Bobot model RNN, GRU, dan GRU + Attention hasil pelatihan |
| `Modelfile` | Konfigurasi Ollama untuk model LLM + LoRA |
| `outputs/` | Hasil evaluasi, prediksi data uji, penilaian manual, dan pemilihan epoch |
| `screenshots/` | Tangkapan layar demo |
| `demo/demo_uas.mp4` | Video demo dengan pembukaan, latar luar angkasa yang ramai, karakter pemandu astronot Astro dengan suara narator biasa, musik latar lucu, dan penutup lucu (3 menit 3 detik) |
| `Laporan UAS Advanced NLP - Noviaranny Islamiaty.pdf` | Laporan |
| `Lampiran UAS Advanced NLP - Noviaranny Islamiaty.pdf` | Lampiran: link repositori, link video demo, tangkapan layar |

## Hasil pada data uji (53 pertanyaan)

| Model | Loss | ROUGE-L | Skor manual (1–5) | Latensi |
|---|---|---|---|---|
| RNN | 0,274 | 0,332 | 2,44 | 2,4 ms |
| GRU | 0,261 | 0,473 | 2,87 | 4,6 ms |
| GRU + Attention | 0,666 | 0,578 | 3,39 | 12,9 ms |

Transformer (mT5), LLM zero/few-shot, LLM + LoRA, Ollama, dan BERTScore memerlukan GPU dan unduhan model dari
Hugging Face, sehingga sel-sel tersebut dijalankan di Google Colab.

## Cara menjalankan

```bash
pip install torch pandas rouge_score streamlit
python UAS_nlp.py            # atau buka UAS_nlp.ipynb di VS Code / Google Colab
streamlit run app_demo.py    # demo; butuh model_baseline.pt dan data.csv
```

Di Google Colab (GPU T4), unggah `UAS_nlp.ipynb` dan `data.csv`, lalu jalankan semua sel. Bagian mT5, LLM, LoRA, dan
Ollama akan ikut berjalan.

Jawaban asisten bersifat informatif dan tidak menggantikan naskah resmi undang-undang.
