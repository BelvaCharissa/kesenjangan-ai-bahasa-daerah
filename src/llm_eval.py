"""
Langkah lanjutan: uji LLM (zero-shot) pada kalimat paralel NusaX.

Karena kalimatnya identik isinya di setiap bahasa, selisih akurasi LLM antarbahasa
langsung menunjukkan kesenjangan pemahaman bahasa daerah.

Contoh:
    export ANTHROPIC_API_KEY=...
    python src/llm_eval.py --provider anthropic --model claude-haiku-5-5 --n 100

    export OPENAI_API_KEY=...
    python src/llm_eval.py --provider openai --model <nama-model> --n 100

Hasil: results/llm_<provider>_<model>.csv dan ringkasan macro-F1 per bahasa.
Hanya memakai pustaka standar Python + pandas/scikit-learn (tanpa SDK tambahan).
"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

LANGS = {"indonesian": "Indonesia", "javanese": "Jawa", "sundanese": "Sunda", "minangkabau": "Minang"}
LABELS = ["negative", "neutral", "positive"]
PROMPT = ("Klasifikasikan sentimen teks berikut sebagai salah satu dari: negative, neutral, positive.\n"
          "Jawab hanya dengan satu kata label tersebut.\n\nTeks: {text}")


def call(provider, model, text):
    if provider == "anthropic":
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps({"model": model, "max_tokens": 5,
                             "messages": [{"role": "user", "content": PROMPT.format(text=text)}]}).encode(),
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})
        out = json.loads(urllib.request.urlopen(req, timeout=60).read())
        return out["content"][0]["text"], out["usage"]["input_tokens"]
    if provider == "openai":
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps({"model": model, "max_tokens": 5,
                             "messages": [{"role": "user", "content": PROMPT.format(text=text)}]}).encode(),
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                     "content-type": "application/json"})
        out = json.loads(urllib.request.urlopen(req, timeout=60).read())
        return out["choices"][0]["message"]["content"], out["usage"]["prompt_tokens"]
    raise ValueError(provider)


def parse(answer):
    a = answer.strip().lower()
    for lab in LABELS:
        if lab in a:
            return lab
    return "neutral"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["anthropic", "openai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=100, help="jumlah kalimat paralel per bahasa")
    ap.add_argument("--data", default="data/nusax/datasets")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    ref = pd.read_csv(Path(a.data) / "sentiment" / "indonesian" / "test.csv")
    ids = ref.sample(n=min(a.n, len(ref)), random_state=42).id.tolist()
    rows = []
    for lang in LANGS:
        df = pd.read_csv(Path(a.data) / "sentiment" / lang / "test.csv").set_index("id").loc[ids]
        for i, r in df.iterrows():
            ans, ntok = call(a.provider, a.model, r.text)
            rows.append(dict(language=lang, id=i, label=r.label, pred=parse(ans), raw=ans, input_tokens=ntok))
            time.sleep(0.2)
        print(f"{lang}: selesai")
    res = pd.DataFrame(rows)
    out = Path(a.out) / f"llm_{a.provider}_{a.model.replace('/', '_')}.csv"
    res.to_csv(out, index=False)
    summary = res.groupby("language").apply(lambda g: pd.Series({
        "macro_f1": f1_score(g.label, g.pred, average="macro", labels=LABELS),
        "avg_input_tokens": g.input_tokens.mean()}), include_groups=False)
    print(summary.round(3))


if __name__ == "__main__":
    main()
