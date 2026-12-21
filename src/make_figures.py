"""Membuat semua grafik untuk README dan laporan dari folder results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, F = Path("results"), Path("figures")
F.mkdir(exist_ok=True)
NAMA = {"indonesian": "Indonesia", "javanese": "Jawa", "sundanese": "Sunda", "minangkabau": "Minang",
        "english": "Inggris", "acehnese": "Aceh", "balinese": "Bali", "banjarese": "Banjar",
        "buginese": "Bugis", "madurese": "Madura", "ngaju": "Ngaju", "toba_batak": "Batak Toba"}
GREY, BLUE, LIGHT = "#9aa0a6", "#1a73e8", "#d2e3fc"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12})

# 1. In-language vs transfer dari bahasa Indonesia
e1 = pd.read_csv(R / "e1_in_language.csv")
e1 = e1[e1.model == "logreg"].set_index("language").macro_f1
e2 = pd.read_csv(R / "e2_transfer.csv")
tr = e2[(e2.source == "indonesian") & (e2.features == "word+char")].set_index("target")
langs = ["indonesian", "minangkabau", "javanese", "sundanese"]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for i, l in enumerate(langs):
    a, b = e1[l], tr.loc[l, "macro_f1"]
    ax.plot([b, a], [i, i], color=GREY, lw=2, zorder=1)
    ax.scatter(a, i, s=70, color=GREY, zorder=2, label="Dilatih dengan data bahasanya sendiri" if i == 0 else None)
    ax.scatter(b, i, s=70, color=BLUE, zorder=3, label="Dilatih hanya dengan bahasa Indonesia" if i == 0 else None)
    ax.errorbar(b, i, xerr=[[b - tr.loc[l, "ci_low"]], [tr.loc[l, "ci_high"] - b]], color=BLUE, capsize=3, lw=1)
    if l != "indonesian":
        drop = round(tr.loc["indonesian", "macro_f1"], 3) - round(b, 3)
        ax.annotate(f"−{drop:.3f} vs Indonesia", (b, i), xytext=(0, -16), textcoords="offset points",
                    ha="center", va="top", color=BLUE, fontsize=9)
ax.set_yticks(range(len(langs)), [NAMA[l] for l in langs])
ax.axvline(1 / 3, ls=":", color=GREY)
ax.text(0.338, -0.35, "tebakan acak", color=GREY, fontsize=9)
ax.set_xlim(0.3, 0.85); ax.set_ylim(3.6, -0.6)
ax.set_xlabel("Macro-F1 pada set uji (kalimat identik)")
ax.set_title("Model berbahasa Indonesia turun paling dalam pada bahasa Sunda")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(F / "fig1_kesenjangan.png", dpi=200); plt.close(fig)

# 2. Kurva adaptasi few-shot
e3 = pd.read_csv(R / "e3_few_shot.csv")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, t in zip(axes, ["javanese", "sundanese", "minangkabau"]):
    for mode, col, lab in [("indo+target", BLUE, "Indonesia + k contoh daerah"),
                           ("target_only", GREY, "k contoh daerah saja")]:
        g = e3[(e3.target == t) & (e3["mode"] == mode)].groupby("k").macro_f1.agg(["mean", "std"])
        ax.plot(g.index, g["mean"], marker="o", color=col, label=lab)
        ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=0.15)
    ax.axhline(e1[t], ls="--", color="#5f6368", lw=1)
    ax.text(500, 0.36, "garis putus = skor dengan 500 data latih penuh", ha="right", fontsize=8, color="#5f6368")
    ax.set_title(NAMA[t]); ax.set_xlabel("Jumlah contoh bahasa daerah (k)")
axes[0].set_ylabel("Macro-F1"); axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("100 contoh bahasa daerah sudah menutup sebagian besar kesenjangan", fontweight="bold")
fig.tight_layout(); fig.savefig(F / "fig2_few_shot.png", dpi=200); plt.close(fig)

# 3. OOV vs skor transfer (10 bahasa daerah)
c = pd.read_csv(R / "correlation_table.csv")
corr = json.loads((R / "correlation.json").read_text())["oov_vs_indonesian"]
fig, ax = plt.subplots(figsize=(7, 4.2))
focus = c.target.isin(["javanese", "sundanese", "minangkabau"])
ax.scatter(c.oov_vs_indonesian[~focus] * 100, c.macro_f1[~focus], color=GREY, s=50)
ax.scatter(c.oov_vs_indonesian[focus] * 100, c.macro_f1[focus], color=BLUE, s=70)
OFF = {"banjarese": (-8, 6, "right"), "minangkabau": (6, 6, "left"), "acehnese": (6, 6, "left"),
       "sundanese": (6, -12, "left"), "ngaju": (-6, 6, "right")}
for _, r in c.iterrows():
    dx, dy, ha = OFF.get(r.target, (6, 4, "left"))
    ax.annotate(NAMA[r.target], (r.oov_vs_indonesian * 100, r.macro_f1), xytext=(dx, dy),
                textcoords="offset points", fontsize=9, ha=ha)
m, b = np.polyfit(c.oov_vs_indonesian * 100, c.macro_f1, 1)
xs = np.linspace(58, 85, 10); ax.plot(xs, m * xs + b, ls="--", color=GREY, lw=1)
ax.set_xlabel("Kata yang tidak dikenal kosakata Indonesia (%)")
ax.set_ylabel("Macro-F1 model berbahasa Indonesia")
ax.set_title(f"Makin asing kosakatanya, makin buruk hasilnya (r = {corr['pearson_r']:.2f}, p = {corr['pearson_p']:.3f})")
fig.tight_layout(); fig.savefig(F / "fig3_jarak_leksikal.png", dpi=200); plt.close(fig)

# 4. Beban token
e5 = pd.read_csv(R / "e5_tokenization.csv")
t = e5[(e5.tokenizer == "indonesian") & e5.language.isin(langs)].set_index("language").loc[langs]
fig, ax = plt.subplots(figsize=(7, 3))
cols = [GREY if l == "indonesian" else BLUE for l in langs]
ax.barh([NAMA[l] for l in langs], t.length_ratio_vs_indonesian, color=cols)
for i, v in enumerate(t.length_ratio_vs_indonesian):
    ax.text(v + 0.02, i, f"{v:.2f}×", va="center")
ax.invert_yaxis(); ax.set_xlim(0, 2)
ax.set_xlabel("Jumlah token per kalimat, relatif terhadap bahasa Indonesia")
ax.set_title("Kalimat yang sama butuh ~1,5× token dalam bahasa daerah")
fig.tight_layout(); fig.savefig(F / "fig4_token.png", dpi=200); plt.close(fig)

# 5. Matriks konfusi
cm = json.loads((R / "e6_confusion.json").read_text())
lab = ["negatif", "netral", "positif"]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.9))
for ax, l in zip(axes, langs):
    m_ = np.array(cm["matrices"][l]); mn = m_ / m_.sum(1, keepdims=True)
    ax.imshow(mn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mn[i, j]:.0%}", ha="center", va="center",
                    color="white" if mn[i, j] > 0.55 else "black", fontsize=10)
    ax.set_xticks(range(3), lab); ax.set_yticks(range(3), lab)
    ax.set_title(NAMA[l]); ax.set_xlabel("Prediksi")
axes[0].set_ylabel("Label asli")
fig.suptitle("Pada bahasa daerah, ulasan negatif & positif banyak dibaca 'netral'", fontweight="bold")
fig.tight_layout(); fig.savefig(F / "fig5_konfusi.png", dpi=200); plt.close(fig)
print("figures saved:", sorted(p.name for p in F.glob("*.png")))
