"""Streamlit GUI. Run: uv run streamlit run app.py"""
import io
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

import analysis

HISTORY = Path(__file__).parent / "results" / "gui_history"
st.set_page_config(page_title="Animal Recognition", page_icon="🐾", layout="wide")


@st.cache_resource(show_spinner="Loading models (first run only)")
def get_models():
    return analysis.load_models()


def run(upload):
    folder = HISTORY / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    try:
        source = folder / f"input{Path(upload.name).suffix.lower()}"
        source.write_bytes(upload.getvalue())
        info, images = analysis.analyze(get_models(), source)
        for name, array in images.items():
            Image.fromarray(array).save(folder / f"{name}.png")
        info.update(file=upload.name, time=datetime.now().isoformat(timespec="seconds"),
                    stages=list(images))
        (folder / "result.json").write_text(json.dumps(info, indent=2))
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


def pretty(name):
    return name.replace("_", " ")


def scores(title, rows, probability=True):
    st.subheader(title)
    for row in rows:
        value = row["score"]
        text = f"{value:.1%}" if probability else f"similarity {value:.3f}"
        st.progress(min(max(value, 0.0), 1.0), text=f"{pretty(row['name'])}: {text}")


def show(folder):
    info = json.loads((folder / "result.json").read_text())
    stages = info["stages"]
    path = {s: str(folder / f"{s}.png") for s in stages}
    best = (info.get("breeds") or info["from_crop"])[0]["name"]
    st.header(f"{info['animal'].title()}: {pretty(best)}")
    if not info["mask_found"]:
        st.warning("No pixels of this animal were segmented, so a fallback image was used.")

    tabs = st.tabs(["Classification", "Detection", "Segmentation", "Pipeline", "Compare", "Export"])
    with tabs[0]:
        left, right = st.columns([2, 3])
        left.image(path["Original"])
        with right:
            scores("Animal type", info["animal_probabilities"])
            if "breeds" in info:
                scores("Breed", info["breeds"])
            else:
                scores("Species from detected crop", info["from_crop"], False)
                scores("Species from segmented bird", info["from_segmentation"], False)
                st.caption("Similarity compares the image with each species. It is not a probability.")
    with tabs[1]:
        if "Detection" not in path:
            st.info("The detector only runs on birds.")
        else:
            st.image(path["Detection"])
            if info["box"]:
                st.metric("Bird detection confidence", f"{info['detection_confidence']:.1%}")
                st.write("Box (x1, y1, x2, y2):", ", ".join(f"{v:.0f}" for v in info["box"]))
            else:
                st.warning("No bird box found. The full image was used as the crop.")
    with tabs[2]:
        names = ["Original", "Mask", "Overlay", "Segmented"]
        for column, name in zip(st.columns(4), names):
            column.image(path[name], caption=name)
        st.caption("Mask colors: bird green, cat blue, dog red.")
    with tabs[3]:
        st.write("Stages in the order they ran:")
        for column, name in zip(st.columns(len(stages)), stages):
            column.image(path[name], caption=name)
    with tabs[4]:
        left, right = st.columns(2)
        a = left.selectbox("Left image", stages, key="left")
        b = right.selectbox("Right image", stages, index=len(stages) - 1, key="right")
        left.image(path[a])
        right.image(path[b])
    with tabs[5]:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for file in [*path.values(), str(folder / "result.json")]:
                archive.write(file, Path(file).name)
        st.download_button("Download all results (ZIP)", buffer.getvalue(), f"{folder.name}.zip")
        st.download_button("Download summary (JSON)", json.dumps(info, indent=2), "result.json")
        for name in stages[1:]:
            st.download_button(f"Download {name.lower()} image",
                               Path(path[name]).read_bytes(), f"{name}.png", key=name)


missing = [p for p in analysis.MODEL_FILES if not p.exists()]
page = st.sidebar.radio("Go to", ["Home", "Analyze", "History"])

if page == "Home":
    st.title("Fine-grained animal recognition")
    st.write("Upload a photo of a bird, cat or dog to find its species or breed.")
    st.table({"Task": ["Animal type", "Bird detection", "Segmentation", "Bird species", "Cat and dog breeds"],
              "Model": ["MobileNetV2", "YOLO11n", "DeepLabV3", "Prototypical networks", "ResNet-50"]})
    st.write("Supported formats: JPG, JPEG, PNG. Choose **Analyze** in the sidebar to start.")
    if missing:
        st.error("Missing model files:\n\n" + "\n".join(f"- `{p}`" for p in missing))
    else:
        st.success("All model files found.")
elif page == "Analyze":
    st.title("Analyze an image")
    upload = st.file_uploader("Drop an image here or browse", type=["jpg", "jpeg", "png"])
    if upload:
        try:
            image = Image.open(upload)
            st.image(image, width=360)
            st.caption(f"{image.width} × {image.height} px, {image.format}, {upload.size / 1024:.0f} KB")
        except OSError:
            st.error("This file is not a readable image. Choose another one.")
            st.stop()
    if missing:
        st.error("Model files are missing. See Home for the list.")
    if st.button("Run analysis", type="primary", disabled=not upload or bool(missing)):
        try:
            with st.spinner("Classifying, detecting and segmenting"):
                st.session_state.result = (upload.file_id, run(upload))
        except Exception as error:
            st.error(f"Analysis failed: {error}")
    file_id, folder = st.session_state.get("result", (None, None))
    if upload and file_id == upload.file_id:
        show(folder)
else:
    st.title("History")
    runs = sorted(HISTORY.glob("*/result.json"), reverse=True)
    if not runs:
        st.info("No analyses yet. Run one from Analyze.")
    else:
        def label(p):
            d = json.loads(p.read_text())
            best = (d.get("breeds") or d["from_crop"])[0]["name"]
            return f"{d['time']}, {d['file']}: {pretty(best)}"
        show(st.selectbox("Previous analysis", runs, format_func=label).parent)
