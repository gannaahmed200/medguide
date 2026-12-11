"""
eval_ocr.py - يقيس دقة التعرف على الأدوية من الصور.

الاستخدام:
    python eval_ocr.py --meds medicines.xlsx --images test_images
    python eval_ocr.py --meds medicines.xlsx --images test_images --engine tesseract

الفكرة:
  * كل فولدر جوه test_images = دوا واحد (اسم الفولدر هو الإجابة الصح).
  * الـ OCR بيتشغل مرة واحدة على كل صورة والنص بيتحفظ في ocr_cache.json،
    فتغيير الـ threshold بعد كده بياخد ثواني مش دقايق.
  * كل صورة بتتجرب بـ 4 دورانات (0/90/180/270) وبنختار الأحسن.
  * كل صورة بتطلع واحدة من 3 نتايج: correct / wrong / retry (صوّر تاني).
    "wrong" هو أخطر رقم: البرنامج قال اسم دوا غلط بثقة.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

IMG_EXT = {".jpg", ".jpeg", ".png"}
STOP = {"and", "&", "+", "the", "of"}
BLUR_THRESHOLD = 100.0  # variance of Laplacian; اضبطيه من النتايج


# ---------------------------------------------------------------- OCR
def load_image(path):
    # imdecode بدل imread علشان الأسامي اللي فيها مسافات/عربي
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"can't read {path}")
    h, w = img.shape[:2]
    scale = 1600 / max(h, w)
    if scale < 1:  # صغّري الصور الكبيرة بس، متكبريش الصغيرة
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def preprocess(img, mode):
    if mode == "raw":
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if mode == "gray":
        return gray
    if mode == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    raise ValueError(mode)


def blur_score(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class Engine:
    def __init__(self, name):
        self.name = name
        if name == "easyocr":
            import easyocr
            self.reader = easyocr.Reader(["en", "ar"], gpu=False)
        elif name == "tesseract":
            import pytesseract
            self.pt = pytesseract
            langs = self.pt.get_languages()
            self.lang = "eng+ara" if "ara" in langs else "eng"
        else:
            raise ValueError(name)

    def read(self, img):
        """يرجّع (text, mean_conf 0..1)"""
        if self.name == "easyocr":
            res = self.reader.readtext(img)
            if not res:
                return "", 0.0
            return " ".join(r[1] for r in res), float(np.mean([r[2] for r in res]))
        d = self.pt.image_to_data(img, lang=self.lang, output_type=self.pt.Output.DICT)
        words, confs = [], []
        for t, c in zip(d["text"], d["conf"]):
            if t.strip() and float(c) >= 0:
                words.append(t)
                confs.append(float(c) / 100)
        return " ".join(words), (float(np.mean(confs)) if confs else 0.0)


ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def ocr_image(engine, path, mode):
    """يجرب 4 دورانات ويرجع النص اللي فيه أكتر كلام مقروء بثقة."""
    img = load_image(path)
    base = preprocess(img, mode)
    best = ("", 0.0, 0)
    for angle, code in ROTATIONS.items():
        im = base if code is None else cv2.rotate(base, code)
        text, conf = engine.read(im)
        score = conf * min(len(text), 80)  # نص أطول وأوثق أحسن
        if score > best[1] or not best[0]:
            best = (text, score, angle)
    return {"text": best[0], "angle": best[2], "blur": blur_score(img)}


# ---------------------------------------------------------------- matching
def norm(s):
    s = str(s).lower().replace("&", " and ")
    s = re.sub(r"[^\w\s%.]", " ", s)
    return s


def tokens(s):
    return [t for t in norm(s).split() if t not in STOP]


def numbers(s):
    return set(re.findall(r"\d+(?:\.\d+)?", str(s)))


def name_score(ocr_tokens, name, tok_thr):
    """نسبة كلمات اسم الدوا اللي لقيناها في نص الـ OCR (تقريبياً)."""
    want = tokens(name)
    if not want:
        return 0.0
    hit = 0
    for w in want:
        if any(fuzz.ratio(w, t) >= tok_thr for t in ocr_tokens):
            hit += 1
    return hit / len(want)


def decide(text, meds, tok_thr, score_thr, margin):
    ocr_tokens = tokens(text)
    scored = []
    for i, m in meds.iterrows():
        s = max(name_score(ocr_tokens, m["name_en"], tok_thr),
                name_score(ocr_tokens, m["name_ar"], tok_thr))
        scored.append((s, i))
    scored.sort(reverse=True)
    best, second = scored[0], (scored[1] if len(scored) > 1 else (0, None))
    if best[0] >= score_thr and best[0] - second[0] >= margin:
        return best[1], best[0]
    return None, best[0]  # retry


def strength_found(text, strength):
    need = numbers(strength)
    return bool(need) and need <= numbers(text)


# ---------------------------------------------------------------- data
def load_meds(path):
    df = pd.read_excel(path) if str(path).endswith((".xlsx", ".xls")) else pd.read_csv(path)
    df = df.dropna(subset=["name_en"]).reset_index(drop=True)
    return df


def folder_to_med(folder, meds):
    """الفولدر بيتربط بالدوا بالعمود test_folder لو موجود، وإلا بأول كلمات الاسم."""
    if "test_folder" in meds.columns:
        m = meds.index[meds["test_folder"].astype(str).str.strip().str.lower()
                       == folder.strip().lower()]
        if len(m):
            return m[0]
    f = norm(folder)
    f_clean = f.replace(" and ", " ")
    best, best_len = None, 0
    for i, n in meds["name_en"].items():
        nt = " ".join(tokens(n))
        if f_clean.split()[: len(nt.split())] == nt.split() and len(nt) > best_len:
            best, best_len = i, len(nt)
    return best


def condition(fname, blur, blur_thr):
    c = []
    if "dark" in fname.lower():
        c.append("dark(edited)")
    if blur < blur_thr:
        c.append("blurry")
    return c or ["normal"]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meds", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--engine", default="easyocr", choices=["easyocr", "tesseract"])
    ap.add_argument("--mode", default="clahe", choices=["raw", "gray", "clahe"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--blur-thr", type=float, default=BLUR_THRESHOLD)
    ap.add_argument("--tok-thr", type=float, default=80, help="تشابه الكلمة 0-100")
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--sweep", action="store_true", help="جرّب كذا threshold")
    a = ap.parse_args()

    meds = load_meds(a.meds)
    root = Path(a.images)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    cache_file = out / f"ocr_cache_{a.engine}_{a.mode}.json"
    cache = json.loads(cache_file.read_text("utf-8")) if cache_file.exists() else {}

    # اجمع الصور
    items = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        idx = folder_to_med(folder.name, meds)
        if idx is None:
            print(f"!! الفولدر '{folder.name}' مش لاقيله دوا في الملف، هيتخطى "
                  f"(ضيفي عمود test_folder)")
            continue
        for img in sorted(folder.iterdir()):
            if img.suffix.lower() in IMG_EXT:
                items.append((folder.name, idx, img))
    if not items:
        sys.exit("مفيش صور.")
    print(f"{len(items)} صورة من {len({i[0] for i in items})} فولدر")

    todo = [i for i in items if str(i[2]) not in cache]
    if todo:
        eng = Engine(a.engine)
        for n, (_, _, img) in enumerate(todo, 1):
            cache[str(img)] = ocr_image(eng, img, a.mode)
            if n % 10 == 0 or n == len(todo):
                print(f"  OCR {n}/{len(todo)}")
                cache_file.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")

    def run(score_thr):
        rows = []
        for folder, idx, img in items:
            r = cache[str(img)]
            got, s = decide(r["text"], meds, a.tok_thr, score_thr, a.margin)
            outcome = "retry" if got is None else ("correct" if got == idx else "wrong")
            rows.append({
                "folder": folder, "image": img.name, "expected": meds.at[idx, "name_en"],
                "predicted": "" if got is None else meds.at[got, "name_en"],
                "outcome": outcome, "score": round(s, 2),
                "strength_read": strength_found(r["text"], meds.at[idx, "strength"]),
                "blur": round(r["blur"], 1), "angle": r["angle"],
                "conditions": ",".join(condition(img.name, r["blur"], a.blur_thr)),
                "ocr_text": r["text"][:200],
            })
        return pd.DataFrame(rows)

    def summary(df, by):
        g = df.groupby(by)["outcome"].value_counts().unstack(fill_value=0)
        for c in ("correct", "wrong", "retry"):
            if c not in g:
                g[c] = 0
        g["total"] = g[["correct", "wrong", "retry"]].sum(axis=1)
        for c in ("correct", "wrong", "retry"):
            g[c + " %"] = (100 * g[c] / g["total"]).round(1)
        return g[["total", "correct", "wrong", "retry", "correct %", "wrong %", "retry %"]]

    if a.sweep:
        print("\n== threshold sweep (score_thr) ==")
        tab = []
        for thr in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0):
            df = run(thr)
            vc = df["outcome"].value_counts()
            tab.append({"score_thr": thr, "correct": vc.get("correct", 0),
                        "wrong": vc.get("wrong", 0), "retry": vc.get("retry", 0)})
        print(pd.DataFrame(tab).to_string(index=False))
        print("اختاري أقل threshold بيخلي wrong = 0.")
        return

    df = run(0.75)
    df.to_csv(out / "per_image.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("\n== per medicine ==")
    print(summary(df, "expected").to_string())
    d2 = df.assign(cond=df["conditions"].str.split(",")).explode("cond")
    print("\n== per condition ==")
    print(summary(d2, "cond").to_string())
    print(f"\nstrength read in {100*df['strength_read'].mean():.1f}% of images")
    print(f"\nالتفاصيل لكل صورة: {out/'per_image.csv'}")
    bad = df[df["outcome"] == "wrong"]
    if len(bad):
        print("\n!! الصور اللي اتغلط فيها:")
        print(bad[["folder", "image", "predicted", "ocr_text"]].to_string(index=False))


if __name__ == "__main__":
    main()