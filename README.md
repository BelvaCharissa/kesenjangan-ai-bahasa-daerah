# Kesenjangan AI pada Bahasa Daerah Indonesia

**Seberapa adil AI bagi penutur bahasa Jawa, Sunda, dan Minang?**
Studi empiris pada data paralel [NusaX](https://github.com/IndoNLP/nusax).

> *English summary:* A controlled study on parallel sentences showing that an Indonesian-trained sentiment model loses 0.06–0.22 macro-F1 on Minangkabau, Javanese and Sundanese, even though each language is just as learnable with its own data. The drop tracks lexical distance from Indonesian (r = −0.85 across 10 languages), errors collapse emotional text into "neutral", ~100 labelled examples close most of the gap, and regional text costs ~1.5× more tokens.

![Kesenjangan kinerja](figures/fig1_kesenjangan.png)

## Temuan utama

| # | Temuan | Angka |
|---|---|---|
| 1 | Bahasa daerah **tidak lebih sulit** jika ada datanya | Macro-F1 0,757–0,792 vs Indonesia 0,775 |
| 2 | Model berbahasa Indonesia **turun signifikan** pada kalimat yang identik | Minang −0,063 · Jawa −0,106 · Sunda −0,217 (McNemar p < 0,002) |
| 3 | Penurunan mengikuti **jarak kosakata** dari bahasa Indonesia | r = −0,85, p = 0,002 (10 bahasa daerah) |
| 4 | Galat utama: **emosi dibaca "netral"** | Ulasan negatif Sunda dibaca netral 57% (Indonesia 14%) |
| 5 | **100 contoh** bahasa daerah menutup sebagian besar kesenjangan | 67–86% jarak tertutup |
| 6 | Bahasa daerah **lebih mahal** diproses | 1,47–1,62× token per kalimat |

📄 Laporan lengkap: [`docs/laporan_riset.pdf`](docs/laporan_riset.pdf)

## Mengapa riset ini penting

Indonesia punya 700+ bahasa daerah, tetapi AI umumnya dilatih dengan bahasa Inggris atau Indonesia. Riset ini mengukur kesenjangannya secara terkontrol: karena NusaX berisi **kalimat yang sama** dalam setiap bahasa, perbedaan skor hanya bisa disebabkan oleh bahasanya, bukan isi kalimatnya.

## Eksperimen

| Kode | Eksperimen | Pertanyaan |
|---|---|---|
| E1 | Latih & uji pada bahasa yang sama | Apakah bahasa daerah memang lebih sulit? |
| E2 | Latih pada bahasa Indonesia/Inggris → uji pada bahasa daerah | Seberapa besar penurunannya? |
| E3 | Indonesia + *k* contoh bahasa daerah (k = 0–500, 5 seed) | Berapa data yang dibutuhkan? |
| E4 | OOV, overlap kata paralel, kata kunci sentimen | Apa penyebab penurunan? |
| E5 | Tokenizer BPE Indonesia/Inggris | Berapa beban token tambahan? |
| E6 | Matriks konfusi + uji McNemar | Galat jenis apa, dan apakah signifikan? |

Model: TF-IDF (kata 1–2-gram + karakter 2–5-gram) dengan Logistic Regression, Linear SVM, dan Naive Bayes. Metrik: macro-F1 dengan bootstrap 95% CI.

<table>
<tr><td><img src="figures/fig2_few_shot.png"/></td></tr>
<tr><td><img src="figures/fig3_jarak_leksikal.png" width="49%"/> <img src="figures/fig4_token.png" width="49%"/></td></tr>
<tr><td><img src="figures/fig5_konfusi.png"/></td></tr>
</table>

## Menjalankan ulang (± 5 menit, CPU saja)

```bash
git clone https://github.com/BelvaCharissa/kesenjangan-ai-bahasa-daerah
cd kesenjangan-ai-bahasa-daerah
pip install -r requirements.txt
bash scripts/download_data.sh     # mengunduh NusaX
python src/experiments.py          # E1–E6 → results/
python src/make_figures.py         # grafik → figures/
```

Langkah lanjutan, menguji LLM secara zero-shot pada kalimat paralel yang sama:

```bash
export ANTHROPIC_API_KEY=...
python src/llm_eval.py --provider anthropic --model <nama-model> --n 100
```

## Struktur repositori

```
├── src/
│   ├── experiments.py    # seluruh eksperimen E1–E6 + korelasi
│   ├── make_figures.py   # grafik untuk README & laporan
│   └── llm_eval.py       # evaluasi LLM zero-shot (langkah lanjutan)
├── results/              # hasil mentah (CSV/JSON) + tokenizer BPE yang dilatih
├── figures/              # grafik PNG
├── docs/
│   ├── laporan_riset.pdf # laporan riset lengkap
│   └── kuesioner.md      # kuesioner pengguna siap disebar
└── scripts/download_data.sh
```

## Keterbatasan

Model yang diuji adalah model klasik yang transparan, bukan LLM; tokenizer dilatih sendiri pada korpus kecil; tugasnya hanya analisis sentimen; dan kalimat NusaX adalah terjemahan dari bahasa Indonesia. Rincian dan rencana lanjutan ada di bagian 6 laporan.

## Sitasi data

Winata, G. I., dkk. (2023). *NusaX: Multilingual Parallel Sentiment Dataset for 10 Indonesian Local Languages.* EACL 2023. Dataset berlisensi Apache 2.0 dan tidak disalin ke repositori ini; skrip `download_data.sh` mengunduhnya langsung dari sumbernya.

## Penulis

**Belva Charissa Putri Have** · riset mandiri, Desember 2026

Kode berlisensi MIT.
