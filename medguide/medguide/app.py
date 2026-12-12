"""
app.py - MedGuide prototype: photograph a medicine box from the phone.
Run:  python -m streamlit run app.py --server.address 0.0.0.0
Needs eval_ocr.py and medicines_v2.xlsx in the same folder.
"""
import io
import tempfile
from pathlib import Path

import cv2
import streamlit as st
from gtts import gTTS

import eval_ocr as e

HERE = Path(__file__).parent
MEDS_FILE = HERE / "medicines_v2.xlsx"
BLUR_THR = 40

# Messages spoken to the user
MSG = {
    "ask": "مش متأكد من الدوا. اسأل حد أو الصيدلي.",
    "steady": "الصورة مهزوزة. ثبّت الموبايل وصوّر تاني.",
    "closer": "قرّب الموبايل من العلبة وصوّر تاني.",
    "back": "ابعد الموبايل شوية وصوّر تاني.",
    "flip": "لف العلبة على وش تاني وصوّر.",
    "name": "الدوا ده {name}.",
    "form": "الشكل: {form}.",
    "uses": "{uses}",
    "strength": "التركيز المكتوب على العلبة: {strength}.",
    "turn": "لسه ما قرتش التركيز.",
    "unsure": "مش متأكد من التركيز. اسأل حد أو الصيدلي قبل ما تاخد الدوا.",
    "other": "الصورة التانية شكلها دوا تاني. ابدأ من الأول.",
}


@st.cache_resource
def get_engine():
    return e.Engine("easyocr")


def guide(boxes, width, height, blur):
    """What to tell the user so the next photo is better. Thresholds are guesses."""
    if blur < BLUR_THR:
        return "steady"
    if not boxes:
        return "flip"
    xs = [pt[0] for b in boxes for pt in b]
    ys = [pt[1] for b in boxes for pt in b]
    # text running into two opposite edges: part of the box is out of the frame
    if (min(xs) <= 0.01 * width and max(xs) >= 0.99 * width) or \
       (min(ys) <= 0.01 * height and max(ys) >= 0.99 * height):
        return "back"
    # all the text fits in a small part of the photo: the box is far away
    if max((max(xs) - min(xs)) / width, (max(ys) - min(ys)) / height) < 0.4:
        return "closer"
    return "flip"


def read_photo(data, good_enough, max_side=1280, angles=(0, 90, 270, 180),
               strength_ok=None, need_name=True):
    """Read the photo upright, then turned, then straightened if it was held
    at a slant. Stops as soon as the job is done.

    good_enough(text) is checked on ONE view (it decides the medicine name).
    strength_ok(text), if given, is checked on the text of ALL views read so
    far: the strength is often printed sideways on a side panel, so after the
    name is found the other views are still read until the strength shows up.
    When it does not show up in the plain text, the small lines are read again
    enlarged (that is slower, so it is done only when a unit such as "mg" was
    seen). need_name=False is for the second photo: only the strength matters.
    "text" is the view that decided the name, "all" is every view together.
    """
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "photo.jpg"
        p.write_bytes(data)
        img = e.load_image(p, max_side)
    base = e.preprocess(img, "clahe")
    best = ("", -1.0, angles[0], [], base.shape)
    found = False
    parts = []
    for v in e.views(get_engine(), base, angles):
        text = v["text"]
        parts.append(text)
        hit = good_enough(text)
        if hit and not found:  # keep the first view that identified the medicine
            best = (text, 1.0, v["angle"], v["boxes"], v["im"].shape)
            found = True
        elif not hit and not found:
            score = v["conf"] * min(len(text), 80)
            if score > best[1]:
                best = (text, score, v["angle"], v["boxes"], v["im"].shape)
        if strength_ok is None:
            if hit:
                break
            continue
        if need_name and not found:
            continue
        if strength_ok(" ".join(parts)):
            break
        if v["has_unit"]:
            parts.append(v["zoom"]())
            if strength_ok(" ".join(parts)):
                break
    blur = e.blur_score(img)
    height, width = best[4][:2]
    return {"text": best[0], "all": " ".join(p for p in parts if p),
            "angle": best[2], "blur": blur,
            "hint": guide(best[3], width, height, blur)}


def identify(result, meds):
    """First photo. Return (row index or None, message)."""
    i, _ = e.decide(result["text"], meds, 80, 0.75, 0.2)
    if i is None:
        return None, MSG[result.get("hint", "flip")]
    row = meds.loc[i]
    parts = [MSG["name"].format(name=row["name_ar"] or row["name_en"])]
    for key, col in (("form", "dosage_form"), ("uses", "uses")):
        value = str(row.get(col, "")).strip()
        if value and value.lower() != "nan":
            parts.append(MSG[key].format(**{key: value}))
    return i, " ".join(parts)


def should_ask(hints):
    """The app cannot know that a box is not in the list. It assumes so after two
    clear photos with no match, or three failed photos of any kind."""
    return hints.count("flip") >= 2 or len(hints) >= 3


def strength_message(text, meds, i):
    """The strength is spoken only if it was really read on the box."""
    if not e.strength_found(text, meds, i):
        return None
    return MSG["strength"].format(
        strength=meds.at[i, "pack_strength"] or meds.at[i, "strength"])


def show_read_text(result):
    """For testing: what the OCR actually read."""
    with st.expander("OCR text"):
        st.write(result["text"] or "(nothing)")
        if result["all"] != result["text"]:
            st.caption("All angles:")
            st.write(result["all"] or "(nothing)")


def speak(text):
    st.subheader(text)
    try:
        audio = io.BytesIO()
        gTTS(text, lang="ar").write_to_fp(audio)
        st.audio(audio.getvalue(), format="audio/mp3", autoplay=True)
    except Exception:
        st.warning("No audio (text to speech needs internet).")


def main():
    st.title("MedGuide")
    meds = e.load_meds(MEDS_FILE)
    first = st.file_uploader("صوّر العلبة", type=["jpg", "jpeg", "png"])
    if not first:
        return
    with st.spinner("..."):
        # the strength check needs the medicine row, which is not known yet:
        # look it up from the text that identified the name
        def name_ok(t):
            return e.decide(t, meds, 80, 0.75, 0.2)[0] is not None

        row_of = {}

        def strength_ok(all_text):
            # row of the angle that identified the medicine
            i = row_of.get("i")
            return i is not None and e.strength_found(all_text, meds, i)

        def good(t):
            i = e.decide(t, meds, 80, 0.75, 0.2)[0]
            if i is not None:
                row_of.setdefault("i", i)
            return i is not None

        r1 = read_photo(first.getvalue(), good, strength_ok=strength_ok)
    show_read_text(r1)
    i, message = identify(r1, meds)
    # hint of every failed photo in a row, by photo (a rerun must not count twice)
    failed = st.session_state.setdefault("failed", {})
    if i is None:
        failed[first.file_id] = r1["hint"]
        speak(MSG["ask"] if should_ask(list(failed.values())) else message)
        return
    failed.clear()
    strength = strength_message(r1["all"], meds, i)
    if strength:
        speak(f"{message} {strength}")
        return
    speak(f"{message} {MSG['turn']} {MSG[r1['hint']]}")
    second = st.file_uploader("صورة تانية للتركيز", type=["jpg", "jpeg", "png"],
                              key=f"second_{first.file_id}")
    if not second:
        return
    with st.spinner("..."):
        r2 = read_photo(second.getvalue(), lambda t: False, 1600,
                        strength_ok=lambda t: e.strength_found(t, meds, i),
                        need_name=False)
    show_read_text(r2)
    other, _ = e.decide(r2["text"], meds, 80, 0.75, 0.2)
    if other is not None and other != i:
        speak(MSG["other"])
        return
    speak(strength_message(r2["all"], meds, i)
          or f"{MSG['unsure']} {MSG[r2['hint']]}")


if __name__ == "__main__":
    main()