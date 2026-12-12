"""
eval_ocr.py - Measure medicine-package recognition accuracy on photos.

Usage:
    python eval_ocr.py --meds medicines_fixed.xlsx --images test_images
    python eval_ocr.py --meds medicines_fixed.xlsx --images test_images --sweep
    python eval_ocr.py --meds medicines_fixed.xlsx --images test_images --engine tesseract
    python eval_ocr.py --meds medicines_fixed.xlsx --images test_images --rotations 0

How it works:
  * Every sub-folder of the images folder is one medicine. The folder name is
    the ground truth.
  * A folder is linked to a row of the medicines file in this order:
      1. the optional `test_folder` column (several folders: "A|B"),
      2. the folder name compared with `name_en` (form words such as
         tablets / syrup and numbers are ignored).
    The mapping is printed at the start so you can check it.
  * OCR runs once per image and is cached, so changing thresholds is fast.
  * Each image is tried at several rotations; the most readable one is kept.
  * Each image ends as: correct / wrong / retry.
    "wrong" is the dangerous one: a confident but incorrect medicine.
  * Folders with no matching row are skipped (--unmapped skip) or used as
    negative tests (--unmapped negative): the app must answer "retry".
    Use --negative "folder name" to force a mapped folder to be a negative.

Medicines file columns:
    name_en (required); name_ar, strength, pack_strength, test_folder,
    active_ingr (optional, used to confirm names that were only partly read).
    pack_strength = the strength exactly as printed on the box (e.g. "0.05%"),
    for when `strength` is written differently (e.g. "0.500 mg/gm").
    If one name appears in several rows (different strengths), the strength
    printed on the package decides the row. If it cannot be read, the result
    is "retry" instead of a guess.

Strength reading (English and Arabic):
    A strength counts as read when every expected number is printed next to
    a unit. Units: mg, mcg, g, gm, ml, iu, % and the Arabic equivalents.
    Arabic digits and punctuation are understood, and the unit may come
    before or after the number (the OCR often reverses Arabic order).
    The strength column of the file may be written with Arabic digits too.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

IMG_EXT = {".jpg", ".jpeg", ".png"}
STOP = {"and", "the", "of"}
FORM_WORDS = {
    "tablet", "tablets", "capsule", "capsules", "caplet", "caplets",
    "spansule", "spansules", "syrup", "cream", "gel", "solution", "drops",
    "drop", "oral", "ointment", "spray", "sachet", "sachets", "vial",
    "ampoule", "ampoules", "mouth", "wash", "elixir", "insulin", "nan",
    "film", "coated", "mg", "ml", "g", "gm", "mcg", "iu", "tape", "lotion",
    "suspension", "powder", "injection", "pen", "cartridge",
}
# dosage-form words (English and Arabic, escaped), one set per form
FORMS = [
    {"tablet", "tablets", "caplet", "caplets", "\u0642\u0631\u0635", "\u0627\u0642\u0631\u0627\u0635"},
    {"capsule", "capsules", "\u0643\u0628\u0633\u0648\u0644\u0647", "\u0643\u0628\u0633\u0648\u0644\u0629", "\u0643\u0628\u0633\u0648\u0644\u0627\u062a", "\u0643\u0628\u0633\u0648\u0644\u0627\u0646"},
    {"syrup", "elixir", "suspension", "\u0634\u0631\u0627\u0628", "\u0645\u0639\u0644\u0642"},
    {"cream", "ointment", "\u0643\u0631\u064a\u0645", "\u0645\u0631\u0647\u0645"},
    {"drops", "\u0642\u0637\u0631\u0647", "\u0642\u0637\u0631\u0629", "\u0646\u0642\u0637"},
]
BLUR_THRESHOLD = 100.0  # variance of Laplacian; tune it from per_image.csv

# Arabic-Indic (U+0660..) and Persian (U+06F0..) digits -> ASCII digits
_AR = "".join(chr(0x0660 + i) for i in range(10))
_FA = "".join(chr(0x06F0 + i) for i in range(10))
DIGITS = str.maketrans(_AR + _FA, "0123456789" * 2)

# Letters that OCR often confuses, folded to one form for matching only:
# veh (3 dots) and feh -> qaf; alef with hamza / madda -> bare alef
LETTERS = str.maketrans({0x06A4: 0x0642, 0x0641: 0x0642,
                         0x0649: 0x064A, 0x0626: 0x064A,
                         0x0623: 0x0627, 0x0625: 0x0627, 0x0622: 0x0627})

# Arabic short vowels (harakat) and tatweel: removed, otherwise they split words
MARKS = re.compile("[" + chr(0x064B) + "-" + chr(0x065F) + chr(0x0670) + chr(0x0640) + "]")

# Used only when reading strengths: Arabic punctuation -> ASCII, and a few
# letter variants folded so the unit words match (teh marbuta -> heh, etc.)
STRENGTH_FOLD = str.maketrans({
    0x066A: "%",     # Arabic percent sign
    0x066B: ".",     # Arabic decimal separator
    0x066C: ",",     # Arabic thousands separator
    0x060C: ",",     # Arabic comma
    0x0649: 0x064A,  # alef maksura -> yeh
    0x0629: 0x0647,  # teh marbuta -> heh
    0x0623: 0x0627, 0x0625: 0x0627, 0x0622: 0x0627,
})


def _ar(*codes):
    return "".join(chr(c) for c in codes)


# Arabic unit words, built from code points so that this file contains no
# Arabic text. They are written in the folded form (see STRENGTH_FOLD).
_AR_UNITS = [
    _ar(0x0645, 0x062C, 0x0645),  # mg
    _ar(0x0645, 0x062C),          # mg (short)
    _ar(0x062C, 0x0645),          # g
    _ar(0x0645, 0x0644),          # ml
    _ar(0x0645, 0x0644, 0x062C, 0x0645),  # mg
    _ar(0x0645, 0x0644, 0x063A),          # mg
    _ar(0x0645, 0x0644, 0x063A, 0x0645),  # mg
    _ar(0x062C, 0x0631, 0x0627, 0x0645),  # g
    _ar(0x063A, 0x0631, 0x0627, 0x0645),  # g
    _ar(0x063A, 0x0645),                  # g
    _ar(0x0645, 0x064A, 0x0643, 0x0631, 0x0648, 0x062C, 0x0631, 0x0627, 0x0645),  # mcg
    _ar(0x0645, 0x064A, 0x0643, 0x0631, 0x0648, 0x063A, 0x0631, 0x0627, 0x0645),  # mcg
    _ar(0x0645, 0x0643, 0x062C, 0x0645),  # mcg
    _ar(0x0648, 0x062D, 0x062F, 0x0647),  # unit (IU)
]
_AR_LETTER = "[" + chr(0x0621) + "-" + chr(0x064A) + "]"
# an Arabic unit must be a whole word: "5 ml" counts, "5 spoons" does not
AR_UNITS_RE = (r"(?<!" + _AR_LETTER + r")(?:"
               + "|".join(sorted(_AR_UNITS, key=len, reverse=True))
               + r")(?!" + _AR_LETTER + r")")
UNITS = r"(?:(?<![a-z])(?:mg|mcg|gm|g|ml|iu)(?![a-z])|%|" + AR_UNITS_RE + r")"
NUM = r"(\d*\.?\d+)"


# ---------------------------------------------------------------- images / OCR
def load_image(path, max_side):
    # imdecode instead of imread so paths with spaces or non-ASCII work
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path}")
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:  # only shrink large images, never enlarge small ones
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
    def __init__(self, name, gpu=False):
        self.name = name
        if name == "easyocr":
            import easyocr
            self.reader = easyocr.Reader(["en", "ar"], gpu=gpu)
        elif name == "tesseract":
            import pytesseract
            self.pt = pytesseract
            langs = self.pt.get_languages()
            self.lang = "eng+ara" if "ara" in langs else "eng"
        else:
            raise ValueError(name)

    def zoom_read(self, img, res=None):
        """Read the small lines again, enlarged. Strengths are small print: the
        first pass often drops a digit (the dots of the Arabic zero, the small
        Arabic five) that an enlarged crop of the same line keeps.
        `res` is the result list of read() for this same image."""
        if self.name != "easyocr":
            return ""
        res = self.last_results if res is None else res
        if not res:
            return ""

        def height(b):
            return max(1.0, float(np.hypot(b[0][0] - b[3][0], b[0][1] - b[3][1])))

        hs = [height(r[0]) for r in res]
        med = float(np.median(hs))
        cand = []
        for (box, text, _), h in zip(res, hs):
            t = clean_num_text(text)
            key = bool(re.search(r"\d", t)) or bool(re.search(UNITS, t))
            if key or h <= med:  # lines with numbers / units, and fine print
                cand.append((0 if key else 1, min(pt[1] for pt in box), box, h))
        cand.sort(key=lambda c: (c[0], c[1]))
        H, W = img.shape[:2]
        out = []
        for _, _, box, h in cand[:12]:
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            pad = int(0.6 * h)
            x0, x1 = max(0, int(min(xs)) - pad), min(W, int(max(xs)) + pad)
            y0, y1 = max(0, int(min(ys)) - pad), min(H, int(max(ys)) + pad)
            if x1 - x0 < 5 or y1 - y0 < 5:
                continue
            crop = img[y0:y1, x0:x1]
            scale = min(4.0, max(2.0, 80.0 / h))
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            try:
                out.append(" ".join(r[1] for r in self.reader.readtext(crop)))
            except Exception:
                continue
        return " ".join(out)

    def read(self, img):
        """Return (text, mean_confidence 0..1)."""
        self.last_boxes, self.last_results = [], []
        if self.name == "easyocr":
            res = self.reader.readtext(img)
            self.last_results = res
            # where the readable text is (used by app.py to guide the user)
            self.last_boxes = [r[0] for r in res if r[2] >= 0.3]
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


TILT_MIN = 8.0  # degrees; a smaller tilt is read as it is


def tilt_of(boxes):
    """Tilt of the text in degrees (positive: the right end is lower), from
    the top edge of the wide boxes. 0 if there is not enough text to tell."""
    angles = []
    for b in boxes:
        w = np.hypot(b[1][0] - b[0][0], b[1][1] - b[0][1])
        h = np.hypot(b[3][0] - b[0][0], b[3][1] - b[0][1])
        if w > 1.5 * h:
            angles.append(float(np.degrees(np.arctan2(b[1][1] - b[0][1], b[1][0] - b[0][0]))))
    return float(np.median(angles)) if len(angles) >= 3 else 0.0


def rotate_deg(img, deg):
    """Turn the image counter-clockwise by `deg`, on a larger canvas so that
    nothing is cut off. deg = tilt_of(...) straightens the text."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _view(engine, im, angle):
    text, conf = engine.read(im)
    res = list(getattr(engine, "last_results", []))
    return {"angle": angle, "text": text, "conf": conf, "im": im,
            "boxes": list(getattr(engine, "last_boxes", [])),
            "has_unit": bool(re.search(UNITS, clean_num_text(text))),
            # enlarged re-read of the small lines; call it only if needed
            "zoom": lambda: engine.zoom_read(im, res)}


def views(engine, base, angles):
    """One view per rotation, then one more with the text straightened if the
    box was held at a slant. Lazy: the caller may stop early."""
    best, best_score = None, -1.0
    for angle in angles:
        code = ROTATIONS[angle]
        im = base if code is None else cv2.rotate(base, code)
        v = _view(engine, im, angle)
        score = v["conf"] * min(len(v["text"]), 80)
        if score > best_score:
            best, best_score = v, score
        yield v
    if best is not None:
        tilt = tilt_of(best["boxes"])
        if abs(tilt) >= TILT_MIN:
            yield _view(engine, rotate_deg(best["im"], tilt), best["angle"])


def ocr_image(engine, path, mode, max_side, angles):
    """Try the given rotations (and the slant) and keep the text with the most
    confident words as "text". "all" is every view plus the enlarged re-reads,
    used only to look for the strength."""
    img = load_image(path, max_side)
    base = preprocess(img, mode)
    best = ("", -1.0, 0)
    parts = []
    for v in views(engine, base, angles):
        parts.append(v["text"])
        if v["has_unit"]:
            parts.append(v["zoom"]())
        score = v["conf"] * min(len(v["text"]), 80)  # longer and more confident is better
        if score > best[1]:
            best = (v["text"], score, v["angle"])
    return {"text": best[0], "angle": best[2], "blur": blur_score(img),
            "all": " ".join(p for p in parts if p)}


# ---------------------------------------------------------------- text helpers
def norm(s):
    s = MARKS.sub("", str(s)).translate(DIGITS).translate(LETTERS).lower().replace("&", " and ")
    s = re.sub(r"[^\w\s.]", " ", s).replace("_", " ")
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)          # keep decimal points only
    s = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", s)  # mixtard30 -> mixtard 30
    return s


def tokens(s):
    return [t for t in norm(s).split() if t not in STOP]


def _canon(n):
    f = float(n)
    return str(int(f)) if f == int(f) else str(f)


def clean_num_text(s):
    """Lower-case, ASCII digits and punctuation, '200,000' -> '200000',
    'I.U.' -> 'iu', Arabic decimal point / percent / comma -> ASCII."""
    t = MARKS.sub("", str(s)).translate(DIGITS).translate(STRENGTH_FOLD).lower()
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"(?<![\d.,])0,(?=\d{1,3}(?!\d))", "0.", t)  # '0,05' -> '0.05'
    t = t.replace("i.u.", "iu").replace(chr(0xB5) + "g", "mcg").replace(chr(0x3BC) + "g", "mcg")
    return t


def numbers(s):
    """All numbers in a string, e.g. '500 mg + 25 mg' -> {'500', '25'}."""
    return {_canon(n) for n in re.findall(r"\d*\.?\d+", clean_num_text(s))}


def unit_numbers(text):
    """Numbers that go with a unit, e.g. '80 mg' -> {'80'}.
    Both orders are read: '500 mg' and, for Arabic units, 'unit 500'
    (Arabic is right to left, so the OCR often returns the unit first)."""
    t = clean_num_text(text)
    # common OCR slips: '2oomg' -> '200mg', '200 000' -> '200000', 'm9' -> 'mg'
    t = re.sub(r"(?<![a-z\d])\d[\do]*o[\do]*", lambda m: m.group().replace("o", "0"), t)
    t = re.sub(r"(?<=\d) (?=000(?!\d))", "", t)
    t = re.sub(r"(?<![a-z])m9(?![a-z\d])", "mg", t)
    found = set()

    def take(m):
        found.add(_canon(m.group(1)))
        return " "

    # number then unit; punctuation may sit between them: '500 , mg'
    t = re.sub(NUM + r"[\s,;:]*" + UNITS, take, t)
    # unit then number, only for Arabic units, and only for units that were
    # not already used by a number in front of them
    t = re.sub(AR_UNITS_RE + r"[\s,;:]*" + NUM, take, t)
    return found


def pack_numbers(meds, i):
    """Numbers expected on the package: `pack_strength` if filled, else `strength`."""
    ps = str(meds.at[i, "pack_strength"]).strip()
    return numbers(ps if ps else meds.at[i, "strength"])


def strength_found(text, meds, i):
    """Every expected number is next to a unit. A large number (100 or more, too
    big to be a tablet count) may stand apart if the pack shows a unit anywhere:
    box layouts often split '500' from 'mg'."""
    need = pack_numbers(meds, i)
    found = unit_numbers(text)
    if re.search(UNITS, clean_num_text(text)):
        alone = re.findall(r"(?<![\w.])\d+(?![\w.])", clean_num_text(text))
        found |= {_canon(n) for n in alone if float(n) >= 100}
    return bool(need) and need <= found


def name_key(s):
    """Name without form words and numbers: 'Tareg 80 mg tablets' -> ['tareg']."""
    return [t for t in tokens(s)
            if t not in FORM_WORDS and not re.fullmatch(r"\d+(?:\.\d+)?", t)]


# ---------------------------------------------------------------- matching
def name_score(ocr_tokens, name, tok_thr):
    """Fraction of the medicine-name words found (approximately) in the OCR text."""
    want = tokens(name)
    want = [t for t in want if len(t) > 1] or want  # ignore 1-letter parts like the N in Oplex-N
    if not want:
        return 0.0
    hit = 0
    for w in want:
        if len(w) <= 3:  # short words must match exactly to avoid false hits
            ok = w in ocr_tokens
        else:
            # a much shorter or longer word is a different word (or a fragment)
            slack = 1 if len(w) < 8 else 2
            ok = any(abs(len(w) - len(t)) <= slack and fuzz.ratio(w, t) >= tok_thr
                     for t in ocr_tokens)
        hit += ok
    return hit / len(want)


def ingredients_confirm(ocr_tokens, ingredients, tok_thr):
    """True if at least two listed ingredients (one, if only one) are on the pack."""
    want = []
    for part in re.split(r"[,+;]", str(ingredients)):
        words = [t for t in tokens(part) if len(t) >= 5 and not t.isdigit()]
        if words:
            want.append(words[0])
    hit = sum(any(fuzz.ratio(w, t) >= tok_thr for t in ocr_tokens) for w in want)
    return bool(want) and hit >= min(2, len(want))


def forms_in(words):
    return {n for n, group in enumerate(FORMS)
            if any(w in words for w in (t for g in group for t in tokens(g)))}


def form_conflict(ocr_tokens, dosage_form):
    """True if the pack names a dosage form and none of them is the listed one."""
    listed = forms_in(tokens(dosage_form))
    seen = forms_in(ocr_tokens)
    return bool(listed) and bool(seen) and not listed & seen


def pick_by_strength(text, rows, meds):
    """Several rows share one name: choose the one whose strength is printed on the pack."""
    if len(rows) == 1:
        return rows[0]
    found = unit_numbers(text)
    ok = [i for i in rows
          if pack_numbers(meds, i) and pack_numbers(meds, i) <= found]
    if not ok:
        return None
    return max(ok, key=lambda i: len(pack_numbers(meds, i)))


def decide(text, meds, tok_thr, score_thr, margin):
    """Return (row index or None, name score). None means: ask for a clearer image."""
    ocr_tokens = tokens(text)
    groups = {}
    for i, m in meds.iterrows():
        s = max(name_score(ocr_tokens, m["name_en"], tok_thr),
                name_score(ocr_tokens, m["name_ar"], tok_thr))
        # part of the name is missing: accept it only if the active ingredients
        # printed on the pack confirm the product
        if s < 1 and not ingredients_confirm(ocr_tokens, m["active_ingr"], tok_thr):
            s = 0.0
        groups.setdefault(" ".join(tokens(m["name_en"])), []).append((s, i))
    ranked = sorted(((max(s for s, _ in v), k) for k, v in groups.items()), reverse=True)
    best_s, best_k = ranked[0]
    second_s = ranked[1][0] if len(ranked) > 1 else 0.0
    if best_s < score_thr or best_s - second_s < margin:
        return None, best_s
    rows = [i for _, i in groups[best_k]
            if not form_conflict(ocr_tokens, meds.at[i, "dosage_form"])]
    if not rows:
        return None, best_s
    return pick_by_strength(text, rows, meds), best_s


# ---------------------------------------------------------------- data
def load_meds(path):
    p = str(path)
    df = pd.read_excel(p) if p.lower().endswith((".xlsx", ".xls")) \
        else pd.read_csv(p, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    if "name_en" not in df.columns:
        sys.exit("The medicines file needs a 'name_en' column.")
    df = df.dropna(subset=["name_en"]).reset_index(drop=True)
    for col in ("name_ar", "strength", "pack_strength", "test_folder", "active_ingr", "dosage_form"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["name_en"] = df["name_en"].astype(str).str.strip()
    return df


def folder_to_med(folder, meds):
    """Return (row index or None, how it was matched)."""
    f = folder.strip().casefold()
    for i, tf in meds["test_folder"].items():
        if f in [x.strip().casefold() for x in tf.split("|") if x.strip()]:
            return i, "test_folder"
    fk = name_key(folder)
    if not fk:
        return None, ""
    scored = []
    for i, n in meds["name_en"].items():
        mk = name_key(n)
        if not mk:
            continue
        if mk == fk:
            sc = 100 + len(mk)
        elif fk[:len(mk)] == mk:
            sc = 50 + len(mk)
        else:
            r = fuzz.ratio(" ".join(mk), " ".join(fk))
            sc = r if r >= 90 else 0
        if sc:
            scored.append((sc, i))
    if not scored:
        return None, ""
    top = max(sc for sc, _ in scored)
    tied = [i for sc, i in scored if sc == top]
    if len(tied) > 1:  # same name, different strengths: use numbers in the folder name
        by_num = [i for i in tied
                  if pack_numbers(meds, i) and pack_numbers(meds, i) <= numbers(folder)]
        if len(by_num) == 1:
            return by_num[0], "name+strength"
        print(f"   note: '{folder}' matches {len(tied)} rows with the same name; "
              f"using the first. Set test_folder to be exact.")
    return tied[0], "name"


def condition(fname, blur, blur_thr):
    # Edited-dark images are tagged by file name. Their Laplacian variance is
    # low only because they are dark, so they are never tagged as blurry.
    if "dark" in fname.lower():
        return ["dark(edited)"]
    return ["blurry"] if blur < blur_thr else ["normal"]


# ---------------------------------------------------------------- reporting
def summary(df, by):
    g = df.groupby(by)["outcome"].value_counts().unstack(fill_value=0)
    for c in ("correct", "wrong", "retry"):
        if c not in g:
            g[c] = 0
    g["total"] = g[["correct", "wrong", "retry"]].sum(axis=1)
    for c in ("correct", "wrong", "retry"):
        g[c + " %"] = (100 * g[c] / g["total"]).round(1)
    return g[["total", "correct", "wrong", "retry", "correct %", "wrong %", "retry %"]]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meds", required=True, help="medicines .xlsx or .csv")
    ap.add_argument("--images", required=True, help="folder of per-medicine folders")
    ap.add_argument("--engine", default="easyocr", choices=["easyocr", "tesseract"])
    ap.add_argument("--mode", default="clahe", choices=["raw", "gray", "clahe"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-side", type=int, default=1600, help="shrink images larger than this")
    ap.add_argument("--rotations", default="0,90,180,270",
                    help="comma list; use 0 for a fast first run")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--blur-thr", type=float, default=BLUR_THRESHOLD)
    ap.add_argument("--tok-thr", type=float, default=80, help="word similarity 0-100")
    ap.add_argument("--score-thr", type=float, default=0.75, help="min name score to answer")
    ap.add_argument("--margin", type=float, default=0.2, help="min gap to the 2nd best name")
    ap.add_argument("--unmapped", default="skip", choices=["skip", "negative"],
                    help="what to do with folders that match no medicine")
    ap.add_argument("--negative", action="append", default=[],
                    help="folder name to force as a negative test (repeatable)")
    ap.add_argument("--sweep", action="store_true", help="try several score thresholds")
    a = ap.parse_args()

    angles = [int(x) for x in a.rotations.split(",")]
    if any(x not in ROTATIONS for x in angles):
        sys.exit("--rotations accepts only 0, 90, 180, 270")

    meds = load_meds(a.meds)
    root = Path(a.images)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    cache_file = out / f"ocr_cache_{a.engine}_{a.mode}_{a.max_side}_{'-'.join(map(str, angles))}_z.json"
    cache = json.loads(cache_file.read_text("utf-8")) if cache_file.exists() else {}

    # collect images
    forced_neg = {x.strip().casefold() for x in a.negative}
    items = []  # (folder, row index or None, image path)
    skipped = []
    print("== folder -> medicine ==")
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name.strip().casefold() in forced_neg:
            idx, how = None, "forced negative"
        else:
            idx, how = folder_to_med(folder.name, meds)
        imgs = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)
        if not imgs:
            continue
        if idx is None and a.unmapped == "skip" and how != "forced negative":
            skipped.append(folder.name)
            continue
        label = "(negative: must be retry)" if idx is None else \
            f"{meds.at[idx, 'name_en']} {meds.at[idx, 'strength']}".strip() + f"  [{how}]"
        print(f"  {folder.name}  ->  {label}  ({len(imgs)} images)")
        items += [(folder.name, idx, p) for p in imgs]
    if skipped:
        print(f"\nskipped {len(skipped)} folders with no matching medicine "
              f"(add them to the file, or use --unmapped negative):")
        print("  " + ", ".join(skipped))
    if not items:
        sys.exit("No images found.")
    print(f"\n{len(items)} images from {len({i[0] for i in items})} folders")

    todo = [i for i in items if str(i[2]) not in cache]
    if todo:
        eng = Engine(a.engine, a.gpu)
        t0 = time.time()
        for n, (_, _, img) in enumerate(todo, 1):
            cache[str(img)] = ocr_image(eng, img, a.mode, a.max_side, angles)
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  OCR {n}/{len(todo)}  ({el/n:.1f}s per image, "
                      f"about {el/n*(len(todo)-n)/60:.0f} min left)")
                cache_file.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")

    def run(score_thr):
        rows = []
        for folder, idx, img in items:
            r = cache[str(img)]
            got, s = decide(r["text"], meds, a.tok_thr, score_thr, a.margin)
            if idx is None:  # negative test
                outcome = "rejected" if got is None else "false_accept"
                expected, strength_read = "(not in database)", ""
            else:
                outcome = "retry" if got is None else ("correct" if got == idx else "wrong")
                expected = meds.at[idx, "name_en"]
                strength_read = strength_found(r.get("all") or r["text"], meds, idx)
            rows.append({
                "folder": folder, "image": img.name, "expected": expected,
                "expected_strength": "" if idx is None else meds.at[idx, "strength"],
                "predicted": "" if got is None else meds.at[got, "name_en"],
                "predicted_strength": "" if got is None else meds.at[got, "strength"],
                "outcome": outcome, "score": round(s, 2),
                "strength_read": strength_read,
                "blur": round(r["blur"], 1), "angle": r["angle"],
                "conditions": ",".join(condition(img.name, r["blur"], a.blur_thr)),
                "ocr_text": r["text"][:200],
            })
        return pd.DataFrame(rows)

    if a.sweep:
        print("\n== threshold sweep (score_thr) ==")
        tab = []
        for thr in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0):
            vc = run(thr)["outcome"].value_counts()
            tab.append({"score_thr": thr, "correct": vc.get("correct", 0),
                        "wrong": vc.get("wrong", 0), "retry": vc.get("retry", 0),
                        "false_accept": vc.get("false_accept", 0)})
        print(pd.DataFrame(tab).to_string(index=False))
        print("Pick the lowest threshold where wrong = 0 and false_accept = 0.")
        print("Tune on one set of images and report results on another set.")
        return

    df = run(a.score_thr)
    df.to_csv(out / "per_image.csv", index=False, encoding="utf-8-sig")
    pos = df[~df["outcome"].isin(["rejected", "false_accept"])]
    neg = df[df["outcome"].isin(["rejected", "false_accept"])]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)

    if len(pos):
        per_med = summary(pos, "expected")
        d2 = pos.assign(cond=pos["conditions"].str.split(",")).explode("cond")
        per_cond = summary(d2, "cond")
        per_med.to_csv(out / "summary_per_medicine.csv", encoding="utf-8-sig")
        per_cond.to_csv(out / "summary_per_condition.csv", encoding="utf-8-sig")
        print("\n== per medicine ==")
        print(per_med.to_string())
        print("\n== per condition ==")
        print(per_cond.to_string())
        vc = pos["outcome"].value_counts()
        n = len(pos)
        print(f"\nOVERALL ({n} images): correct {100*vc.get('correct',0)/n:.1f}%  "
              f"wrong {100*vc.get('wrong',0)/n:.1f}%  retry {100*vc.get('retry',0)/n:.1f}%")
        ok = pos[pos["outcome"] == "correct"]
        if len(ok):
            print(f"strength also read on the package in {100*ok['strength_read'].astype(bool).mean():.1f}% "
                  f"of the correct images")
    if len(neg):
        fa = (neg["outcome"] == "false_accept").sum()
        print(f"\nNEGATIVE TEST: {len(neg)-fa}/{len(neg)} images correctly rejected, "
              f"{fa} wrongly accepted")
    print(f"\nPer-image details: {out/'per_image.csv'}")
    bad = df[df["outcome"].isin(["wrong", "false_accept"])]
    if len(bad):
        print("\n!! Confident wrong answers:")
        print(bad[["folder", "image", "predicted", "predicted_strength", "ocr_text"]]
              .to_string(index=False))


if __name__ == "__main__":
    main()