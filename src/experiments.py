"""
Kesenjangan kinerja AI pada bahasa daerah Indonesia (Jawa, Sunda, Minang).

Menjalankan semua eksperimen riset di atas dataset paralel NusaX:
  E1  In-language       : model dilatih & diuji pada bahasa yang sama
  E2  Transfer lintas    : model dilatih pada bahasa Indonesia / Inggris, diuji pada bahasa daerah
  E3  Adaptasi few-shot  : Indonesia + k contoh bahasa daerah (k = 0..500)
  E4  Jarak leksikal     : OOV, overlap kata, dan cakupan kata kunci sentimen (E4b)
  E5  Tokenisasi         : fertilitas tokenizer BPE yang dilatih pada bahasa Indonesia / Inggris
  E6  Analisis galat     : matriks konfusi + uji McNemar pada kalimat paralel

Pemakaian:
    python src/experiments.py   # data default: data/nusax/datasets
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

FOCUS = ["indonesian", "javanese", "sundanese", "minangkabau"]
REGIONAL = ["acehnese", "balinese", "banjarese", "buginese", "javanese", "madurese",
            "minangkabau", "ngaju", "sundanese", "toba_batak"]
ALL = ["indonesian", "english"] + REGIONAL
LABELS = ["negative", "neutral", "positive"]
SEEDS = [0, 1, 2, 3, 4]
TOKEN_RE = re.compile(r"[a-zA-Z\u00C0-\u024F']+")


# ----------------------------------------------------------------- data
def load(data_dir, lang, split):
    df = pd.read_csv(Path(data_dir) / "sentiment" / lang / f"{split}.csv")
    return df[["id", "text", "label"]].dropna().reset_index(drop=True)


def tokens(text):
    return TOKEN_RE.findall(str(text).lower())


# ----------------------------------------------------------------- models
def featurizer(kind="word+char"):
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True,
                           sublinear_tf=True, min_df=1)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True,
                           sublinear_tf=True, min_df=1)
    if kind == "word":
        return word
    if kind == "char":
        return char
    return FeatureUnion([("w", word), ("c", char)])


def classifier(name, C=1.0, seed=0):
    if name == "logreg":
        return LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=seed)
    if name == "svm":
        return LinearSVC(C=C, class_weight="balanced", random_state=seed)
    if name == "nb":
        return MultinomialNB(alpha=C)
    raise ValueError(name)


GRID = {"logreg": [0.5, 1, 2, 5, 10, 20], "svm": [0.05, 0.1, 0.5, 1, 2], "nb": [0.01, 0.05, 0.1, 0.5, 1]}


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=LABELS)


def fit_tuned(train, valid, model="logreg", feats="word+char", seed=0):
    """Pilih hiperparameter terbaik pada valid set, lalu latih ulang pada train+valid."""
    best_c, best = None, -1
    for c in GRID[model]:
        pipe = make_pipeline(featurizer(feats), classifier(model, c, seed))
        pipe.fit(train.text, train.label)
        s = macro_f1(valid.label, pipe.predict(valid.text))
        if s > best:
            best, best_c = s, c
    pipe = make_pipeline(featurizer(feats), classifier(model, best_c, seed))
    full = pd.concat([train, valid])
    pipe.fit(full.text, full.label)
    return pipe, best_c


def bootstrap_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        scores.append(macro_f1(y[idx], p[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def mcnemar(correct_a, correct_b):
    """Uji McNemar exact untuk dua himpunan prediksi pada kalimat yang sama (paralel)."""
    a = np.asarray(correct_a)
    b = np.asarray(correct_b)
    n01 = int(np.sum(a & ~b))  # benar di A, salah di B
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    pval = float(stats.binomtest(min(n01, n10), n, 0.5).pvalue) if n else 1.0
    return n01, n10, pval


# ----------------------------------------------------------------- experiments
def e1_in_language(data, out):
    rows = []
    for lang in FOCUS + ["english"]:
        tr, va, te = load(data, lang, "train"), load(data, lang, "valid"), load(data, lang, "test")
        for model in ["logreg", "svm", "nb"]:
            pipe, c = fit_tuned(tr, va, model)
            pred = pipe.predict(te.text)
            lo, hi = bootstrap_ci(te.label, pred)
            rows.append(dict(language=lang, model=model, C=c, macro_f1=macro_f1(te.label, pred),
                             ci_low=lo, ci_high=hi, accuracy=float(np.mean(pred == te.label))))
            print(f"[E1] {lang:12s} {model:6s} F1={rows[-1]['macro_f1']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "e1_in_language.csv", index=False)
    return df


def e2_transfer(data, out):
    rows, preds = [], {}
    for src in ["indonesian", "english"]:
        tr, va = load(data, src, "train"), load(data, src, "valid")
        for feats in ["word", "char", "word+char"]:
            pipe, c = fit_tuned(tr, va, "logreg", feats)
            for tgt in ALL:
                te = load(data, tgt, "test")
                pred = pipe.predict(te.text)
                f1 = macro_f1(te.label, pred)
                lo, hi = bootstrap_ci(te.label, pred)
                rows.append(dict(source=src, features=feats, target=tgt, macro_f1=f1, ci_low=lo, ci_high=hi))
                if feats == "word+char":
                    preds[(src, tgt)] = pd.DataFrame({"id": te.id, "text": te.text,
                                                      "label": te.label, "pred": pred})
            print(f"[E2] src={src} feats={feats} done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "e2_transfer.csv", index=False)
    return df, preds


def e3_few_shot(data, out, ks=(0, 25, 50, 100, 200, 300, 500)):
    rows = []
    ind = pd.concat([load(data, "indonesian", "train"), load(data, "indonesian", "valid")])
    for tgt in ["javanese", "sundanese", "minangkabau"]:
        tr_t = load(data, tgt, "train")
        te = load(data, tgt, "test")
        for k in ks:
            for seed in SEEDS:
                sample = tr_t.sample(n=k, random_state=seed) if k else tr_t.iloc[0:0]
                # hanya-target (tanpa Indonesia) sebagai pembanding
                for mode in ["indo+target", "target_only"]:
                    if mode == "target_only" and k == 0:
                        continue
                    train = pd.concat([ind, sample]) if mode == "indo+target" else sample
                    if train.label.nunique() < 3:
                        continue
                    pipe = make_pipeline(featurizer(), classifier("logreg", 10, seed))
                    pipe.fit(train.text, train.label)
                    f1 = macro_f1(te.label, pipe.predict(te.text))
                    rows.append(dict(target=tgt, k=k, seed=seed, mode=mode, macro_f1=f1))
        print(f"[E3] {tgt} done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "e3_few_shot.csv", index=False)
    return df


def e4_lexical(data, out):
    ind_vocab = set()
    for split in ["train", "valid"]:
        for t in load(data, "indonesian", split).text:
            ind_vocab.update(tokens(t))
    ind_test = load(data, "indonesian", "test").set_index("id")
    rows = []
    for lang in ALL:
        te = load(data, lang, "test").set_index("id")
        toks = [w for t in te.text for w in tokens(t)]
        oov = float(np.mean([w not in ind_vocab for w in toks]))
        # overlap kata per pasangan kalimat paralel (Jaccard)
        common = te.index.intersection(ind_test.index)
        jac = []
        for i in common:
            a, b = set(tokens(te.at[i, "text"])), set(tokens(ind_test.at[i, "text"]))
            if a | b:
                jac.append(len(a & b) / len(a | b))
        rows.append(dict(language=lang, n_tokens=len(toks), oov_vs_indonesian=oov,
                         parallel_jaccard=float(np.mean(jac)),
                         avg_words_per_sentence=len(toks) / len(te)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "e4_lexical.csv", index=False)
    return df


def e4b_sentiment_cues(data, out, top_n=50):
    """Berapa banyak 'kata kunci sentimen' model Indonesia yang masih muncul di teks bahasa daerah."""
    tr = pd.concat([load(data, "indonesian", "train"), load(data, "indonesian", "valid")])
    vec = TfidfVectorizer(analyzer="word", lowercase=True, sublinear_tf=True)
    X = vec.fit_transform(tr.text)
    clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(X, tr.label)
    vocab = np.array(vec.get_feature_names_out())
    cues = set()
    for ci, c in enumerate(clf.classes_):
        if c != "neutral":
            cues |= set(vocab[np.argsort(-clf.coef_[ci])[:top_n]])
    rows = []
    for lang in FOCUS + ["english"]:
        sets = [set(tokens(t)) for t in load(data, lang, "test").text]
        rows.append(dict(language=lang,
                         sentences_with_cue=float(np.mean([len(s & cues) > 0 for s in sets])),
                         cues_per_sentence=float(np.mean([len(s & cues) for s in sets]))))
    (out / "e4b_cue_words.txt").write_text("\n".join(sorted(cues)))
    df = pd.DataFrame(rows)
    df.to_csv(out / "e4b_sentiment_cues.csv", index=False)
    return df


def e5_tokenization(data, out, vocab_size=4000):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    mt = pd.read_csv(Path(data) / "mt" / "train.csv")
    corpora = {
        "indonesian": list(mt.indonesian.dropna()) + list(load(data, "indonesian", "train").text),
        "english": list(mt.english.dropna()) + list(load(data, "english", "train").text),
    }
    rows = []
    for name, corpus in corpora.items():
        tok = Tokenizer(models.BPE(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["[UNK]"], show_progress=False)
        tok.train_from_iterator([c.lower() for c in corpus], trainer)
        tok.save(str(out / f"bpe_{name}.json"))
        for lang in ALL:
            te = load(data, lang, "test")
            n_sub = sum(len(tok.encode(t.lower()).tokens) for t in te.text)
            n_words = sum(len(tokens(t)) for t in te.text)
            rows.append(dict(tokenizer=name, language=lang, subword_tokens=n_sub, words=n_words,
                             fertility=n_sub / n_words, tokens_per_sentence=n_sub / len(te)))
    df = pd.DataFrame(rows)
    base = df[df.language == "indonesian"].set_index("tokenizer").tokens_per_sentence
    df["length_ratio_vs_indonesian"] = df.apply(lambda r: r.tokens_per_sentence / base[r.tokenizer], axis=1)
    df.to_csv(out / "e5_tokenization.csv", index=False)
    return df


def e6_errors(preds, out):
    ref = preds[("indonesian", "indonesian")].set_index("id")
    summary, cms, examples = [], {}, []
    for tgt in ["javanese", "sundanese", "minangkabau"]:
        p = preds[("indonesian", tgt)].set_index("id")
        common = p.index.intersection(ref.index)
        ca = (ref.loc[common, "pred"] == ref.loc[common, "label"]).values
        cb = (p.loc[common, "pred"] == p.loc[common, "label"]).values
        n01, n10, pval = mcnemar(ca, cb)
        summary.append(dict(target=tgt, n_pairs=len(common), acc_indonesian=float(ca.mean()),
                            acc_target=float(cb.mean()), correct_ind_wrong_target=n01,
                            wrong_ind_correct_target=n10, mcnemar_p=pval))
        cms[tgt] = confusion_matrix(p.label, p.pred, labels=LABELS).tolist()
        flip = [i for i, a, b in zip(common, ca, cb) if a and not b][:5]
        for i in flip:
            examples.append(dict(target=tgt, id=int(i), indonesian=ref.at[i, "text"],
                                 regional=p.at[i, "text"], label=p.at[i, "label"],
                                 pred_regional=p.at[i, "pred"]))
    cms["indonesian"] = confusion_matrix(ref.label, ref.pred, labels=LABELS).tolist()
    pd.DataFrame(summary).to_csv(out / "e6_mcnemar.csv", index=False)
    pd.DataFrame(examples).to_csv(out / "e6_error_examples.csv", index=False)
    (out / "e6_confusion.json").write_text(json.dumps({"labels": LABELS, "matrices": cms}, indent=2))
    return pd.DataFrame(summary)


def correlation(e2, e4, e5, out):
    t = e2[(e2.source == "indonesian") & (e2.features == "word+char") & (e2.target.isin(REGIONAL))]
    m = t.merge(e4, left_on="target", right_on="language")
    m = m.merge(e5[e5.tokenizer == "indonesian"][["language", "fertility"]], on="language")
    res = {}
    for col in ["oov_vs_indonesian", "parallel_jaccard", "fertility"]:
        r, p = stats.pearsonr(m[col], m.macro_f1)
        rho, ps = stats.spearmanr(m[col], m.macro_f1)
        res[col] = dict(pearson_r=float(r), pearson_p=float(p), spearman_rho=float(rho), spearman_p=float(ps))
    m.to_csv(out / "correlation_table.csv", index=False)
    (out / "correlation.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nusax/datasets")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    e1_in_language(a.data, out)
    e2, preds = e2_transfer(a.data, out)
    e3_few_shot(a.data, out)
    e4 = e4_lexical(a.data, out)
    e4b_sentiment_cues(a.data, out)
    e5 = e5_tokenization(a.data, out)
    e6_errors(preds, out)
    print(json.dumps(correlation(e2, e4, e5, out), indent=2))


if __name__ == "__main__":
    main()
