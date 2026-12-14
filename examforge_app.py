"""ExamForge AI - the application.

Put this file in the project folder on UBELIX (the folder where the notebook ran, with
outputs_mcq/ and the notebook ExamForge*.ipynb), then run:

    streamlit run examforge_app.py --server.port 8501

The app always uses our best setup, found in the experiments: the fine-tuned Qwen3-1.7B (SFT + LoRA)
with Best-of-N (Qwen3-4B verifier) and RAG on the lecture. The user never sees these choices.
The app does not copy any code: it loads the functions of the notebook (everything above
"# Run the project") and calls them, so it works exactly like run("app", system="sft+bon").
"""
import glob
import json
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

st.set_page_config(page_title="ExamForge AI", page_icon=":material/school:", layout="centered")


# ---------------------------------------------------------------- notebook code (hidden)
@st.cache_resource(show_spinner="Starting ExamForge...")
def notebook():
    """Run the code cells of the notebook that only DEFINE things (settings and functions).
    We stop at the heading "# Run the project", so nothing is trained or generated here."""
    # The final team notebook first; old experiment notebooks are ignored.
    found = sorted(glob.glob("ExamForge_final*.ipynb")) or sorted(glob.glob("ExamForge*.ipynb"))
    path = os.environ.get("EXAMFORGE_NB") or (found[-1] if found else None)
    if not path:
        st.error("ExamForge is not installed correctly: start the app from the project folder.",
                 icon=":material/error:")
        st.stop()
    cells = json.load(open(path, encoding="utf-8"))["cells"]
    nb = {"__name__": "examforge_notebook"}
    for cell in cells:
        src = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and src.lstrip().startswith("# Run the project"):
            break
        # skip installs (%pip) and the Colab / GPU-check cell
        if cell["cell_type"] != "code" or src.lstrip().startswith(("%", "!")) or "google.colab" in src:
            continue
        exec(compile(src, path, "exec"), nb)
    return nb


# The models stay in GPU memory between two quizzes, so only the first quiz is slow.
@st.cache_resource(show_spinner="Starting ExamForge (first use only)...")
def models():
    nb = notebook()
    from sentence_transformers import SentenceTransformer
    return {"writer": nb["load_llm"](nb["MODEL_NAME"], nb["adapter_path"]()),    # fine-tuned SFT + LoRA
            "verifier": nb["load_llm"](nb["VERIFIER_MODEL"]),                     # Qwen3-4B for Best-of-N
            "embedder": SentenceTransformer(nb["EMBED_MODEL"], device="cpu")}


# ---------------------------------------------------------------- the pipeline (best setup)
def make_quiz(path, topic, n):
    """Same steps as app() in the notebook with system="sft+bon" and RAG:
    lecture -> 200-word pieces -> RAG on the topic -> writer -> verifier -> best n, no near-copies."""
    nb, m = notebook(), models()
    args = SimpleNamespace(file=path, topic=topic or None, n=n)
    contexts, _ = nb["lecture_contexts"](args, use_rag=True)
    per = math.ceil(2 * n / len(contexts))                     # Best-of-N writes twice as many
    prompts = [nb["PROMPT"] + c for c in contexts for _ in range(per)]
    answers, _ = nb["ask"](*m["writer"], prompts, sample=True)
    items = [{"context": p[len(nb["PROMPT"]):], "raw": a} for p, a in zip(prompts, answers)]
    nb["judge_items"](*m["verifier"], items)
    return nb["choose"](per, items, n, True, m["embedder"])


def save_upload(upload, pasted):
    """The notebook reads a file path, so we save the upload (or the pasted text) to a file."""
    folder = Path(tempfile.mkdtemp(prefix="examforge_"))
    if upload is not None:
        path = folder / Path(upload.name).name
        path.write_bytes(upload.getvalue())
    else:
        path = folder / "lecture.txt"
        path.write_text(pasted, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------- the page
st.title(":material/school: ExamForge AI")
st.write("Turn your lecture into a multiple-choice quiz.")

upload = st.file_uploader("Your lecture (PDF, PowerPoint or text file)", type=["pdf", "pptx", "txt"])
pasted = st.text_area("Or paste a text", height=120, disabled=upload is not None)
col_topic, col_n = st.columns([3, 1])
topic = col_topic.text_input("Topic (optional)", placeholder="e.g. post-training and forgetting",
                             help="Questions will be about this part of the lecture. "
                                  "Leave empty to cover the whole lecture.")
n = col_n.number_input("Questions", min_value=1, max_value=20, value=5, step=1)
go = st.button("Create the quiz", type="primary", icon=":material/auto_awesome:",
               use_container_width=True, disabled=upload is None and not pasted.strip())

if go:
    try:
        with st.spinner("Creating your quiz..."):
            st.session_state.quiz = make_quiz(save_upload(upload, pasted), topic.strip(), int(n))
        st.session_state.asked = int(n)
        st.session_state.checked = False
        st.session_state.quiz_id = st.session_state.get("quiz_id", 0) + 1
    except SystemExit:                   # the notebook stops with a message when no text is found
        st.error("No text could be read from this file. Scanned slides (pictures) are not supported.",
                 icon=":material/error:")
    except Exception as error:           # e.g. the GPU is still busy with the notebook
        if "out of memory" in str(error).lower():
            st.error("The server is busy. Please try again in a moment, or ask for fewer questions.",
                     icon=":material/error:")
        else:
            raise

questions = st.session_state.get("quiz")
if questions is not None:
    qid = st.session_state.get("quiz_id", 0)
    st.divider()
    head, mode = st.columns([3, 2])
    head.subheader(":material/quiz: Your quiz")
    teacher = mode.toggle("Teacher mode (show answers)", key="teacher")
    if not questions:
        st.warning("No question could be created from this text. Try a longer text or another topic.",
                   icon=":material/warning:")
    elif len(questions) < st.session_state.asked:
        st.info(f"Only {len(questions)} different questions could be created from this part of the lecture.",
                icon=":material/info:")

    for i, q in enumerate(questions):
        st.markdown(f"**{i + 1}. {q['question']}**")
        labels = [f"{l}. {o}" for l, o in zip("ABCD", q["options"])]
        right = labels[q["answer_index"]]
        pick = st.radio(f"Question {i + 1}", labels, index=None, key=f"q{i}_{qid}",
                        label_visibility="collapsed", disabled=teacher)
        if teacher:
            st.success(f"Answer: {right}", icon=":material/check_circle:")
            with st.expander("Where this comes from in the lecture", icon=":material/menu_book:"):
                st.write(q["context"])
        elif st.session_state.get("checked"):
            if pick == right:
                st.success("Correct", icon=":material/check_circle:")
            else:
                st.error(f"Not quite. The answer is {right}", icon=":material/cancel:")
        st.write("")

    if questions and not teacher:
        if st.button("Check my answers", icon=":material/fact_check:"):
            st.session_state.checked = True
            st.rerun()
        if st.session_state.get("checked"):
            score = sum(st.session_state.get(f"q{i}_{qid}") == f"{'ABCD'[q['answer_index']]}. "
                        f"{q['options'][q['answer_index']]}" for i, q in enumerate(questions))
            st.info(f"Your score: {score} / {len(questions)}", icon=":material/emoji_events:")

    if questions:
        export = [{"question": q["question"], "options": q["options"], "answer_index": q["answer_index"]}
                  for q in questions]
        st.download_button("Download the quiz", json.dumps(export, indent=2, ensure_ascii=False),
                           file_name="quiz.json", mime="application/json", icon=":material/download:")
