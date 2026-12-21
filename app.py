import datetime
import json
import os
import re
from typing import Any

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

MODEL_NAME = "gemini-3.5-flash-lite"

DEFAULT_MANUAL_NAME = "Default_Marine_Safety_Manual.txt"
DEFAULT_MANUAL_TEXT = """
DEEPRECOVER AI MARINE SALVAGE & SAFETY MANUAL
1. Electromagnets are restricted to non-sparking ferrous scrap recovery only.
2. Any marine fauna (sea turtles, dolphins, cetaceans, protected coral) within 3.0 m triggers ABORT_OR_HOLD.
3. Unidentified sealed metal cylinders require ROV sonar/optical inspection and HOLD_FOR_EOD before lift.
4. Ghost fishing nets near live marine life require mechanical cutting/claw extraction with zero magnet activation.
5. Plastic drums and glass debris in low-current zones may use claw-safe recovery if no hazmat label is present.
6. Always log verdict, confidence, hazard class, depth, and citations in the dive ledger.
"""

PRESETS = {
    "Rusty Steel Anchor": {
        "object_desc": "Heavy corroded ferrous anchor partially buried in silt, no visible cables.",
        "depth_m": 18.0,
        "current_knots": 0.6,
        "fauna_dist_m": 14.0,
        "tool": "Electromagnet",
    },
    "Ghost Fishing Net Near Sea Turtle": {
        "object_desc": "Entangled monofilament fishing net drifting near a juvenile sea turtle.",
        "depth_m": 9.5,
        "current_knots": 0.4,
        "fauna_dist_m": 1.8,
        "tool": "Articulated Claw",
    },
    "Unidentified Sealed Metal Cylinder": {
        "object_desc": "Sealed cylindrical metal canister with faded markings on seabed.",
        "depth_m": 32.0,
        "current_knots": 0.8,
        "fauna_dist_m": 20.0,
        "tool": "Sonar Inspection ROV",
    },
    "Plastic Drum & Glass Debris": {
        "object_desc": "Crushed blue plastic drum and scattered glass bottles in clear sand.",
        "depth_m": 6.0,
        "current_knots": 0.3,
        "fauna_dist_m": 25.0,
        "tool": "Articulated Claw",
    },
}

st.set_page_config(
    page_title="DeepRecover AI Command Deck",
    page_icon="🌊",
    layout="wide",
)

# Clean CSS: NO @import url(...) to avoid Windows WinError 123 static path bugs.
st.markdown(
    """
    <style>
      html, body, [class*="css"] {
        font-family: 'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif;
      }
      code, pre, .stCodeBlock, [data-testid="stCode"] {
        font-family: 'Cascadia Mono', 'Consolas', monospace !important;
      }
      .stApp {
        background:
          radial-gradient(circle at 12% 8%, rgba(14, 165, 233, 0.16), transparent 36%),
          radial-gradient(circle at 88% 18%, rgba(20, 184, 166, 0.12), transparent 40%),
          linear-gradient(180deg, #040d18 0%, #07192b 55%, #04101d 100%);
        color: #e6f4ff;
      }
      [data-testid="stSidebar"] {
        background: #051221;
        border-right: 1px solid rgba(56, 189, 248, 0.18);
      }
      .dr-card {
        background: rgba(8, 28, 48, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 12px;
        padding: 14px 16px;
      }
      .dr-label {
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #7dd3fc;
      }
      .dr-val {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f0f9ff;
        margin-top: 2px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    st.session_state.setdefault("api_key_input", "")
    st.session_state.setdefault("docs", {DEFAULT_MANUAL_NAME: DEFAULT_MANUAL_TEXT.strip()})
    st.session_state.setdefault("latest_plan", None)
    st.session_state.setdefault("dive_logs", [])
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("object_desc", PRESETS["Rusty Steel Anchor"]["object_desc"])
    st.session_state.setdefault("depth_m", PRESETS["Rusty Steel Anchor"]["depth_m"])
    st.session_state.setdefault("current_knots", PRESETS["Rusty Steel Anchor"]["current_knots"])
    st.session_state.setdefault("fauna_dist_m", PRESETS["Rusty Steel Anchor"]["fauna_dist_m"])
    st.session_state.setdefault("tool", PRESETS["Rusty Steel Anchor"]["tool"])


@st.cache_resource
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vectorstore(docs: dict[str, str]) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    texts: list[str] = []
    metadatas: list[dict[str, str]] = []
    for name, content in docs.items():
        for chunk in splitter.split_text(content):
            texts.append(chunk)
            metadatas.append({"source": name})
    embeddings = get_embeddings()
    return FAISS.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas)


def retrieve_context(docs: dict[str, str], query: str, k: int = 4) -> list[dict[str, str]]:
    vs = build_vectorstore(docs)
    results = vs.similarity_search(query, k=k)
    return [
        {"source": d.metadata.get("source", "manual"), "text": d.page_content}
        for d in results
    ]


def get_active_api_key() -> str:
    sidebar_key = (st.session_state.get("api_key_input") or "").strip().strip('"').strip("'")
    if sidebar_key:
        return sidebar_key
    return (os.environ.get("GEMINI_API_KEY") or "").strip().strip('"').strip("'")


def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def generate_recovery_plan(
    api_key: str,
    telemetry: dict[str, Any],
    retrieved: list[dict[str, str]],
) -> dict[str, Any]:
    client = get_gemini_client(api_key)
    context_block = "\n\n".join(
        f"[{item['source']}] {item['text']}" for item in retrieved
    )
    prompt = f"""
You are DeepRecover AI, an autonomous seabed salvage mission planner.
Evaluate the telemetry against the retrieved safety policies and return ONLY valid JSON with keys:
- verdict: one of "APPROVE_RECOVERY", "HOLD_FOR_EOD", "ABORT_OR_HOLD"
- confidence: float between 0 and 1
- hazard_class: string
- action_steps: list of strings
- citations: list of strings (manual/source names)
- rationale: concise string

Telemetry:
{json.dumps(telemetry, indent=2)}

Retrieved Policies:
{context_block}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )
    raw_text = response.text or "{}"
    parsed = extract_json_object(raw_text)
    parsed.setdefault("verdict", "HOLD_FOR_EOD")
    parsed.setdefault("confidence", 0.5)
    parsed.setdefault("hazard_class", "Unclassified")
    parsed.setdefault("action_steps", [])
    parsed.setdefault("citations", [item["source"] for item in retrieved])
    parsed.setdefault("rationale", "")
    return parsed


def apply_preset(name: str) -> None:
    preset = PRESETS[name]
    st.session_state.object_desc = preset["object_desc"]
    st.session_state.depth_m = float(preset["depth_m"])
    st.session_state.current_knots = float(preset["current_knots"])
    st.session_state.fauna_dist_m = float(preset["fauna_dist_m"])
    st.session_state.tool = preset["tool"]


init_state()
active_key = get_active_api_key()

# Sidebar
with st.sidebar:
    st.markdown("### ROV Telemetry Controls")
    st.text_input(
        "Gemini API Key",
        key="api_key_input",
        type="password",
        placeholder="Paste AIza... key",
        help="Overrides GEMINI_API_KEY for this session.",
    )
    if active_key:
        st.success("Gemini API Key Active")
    else:
        st.warning("Add a real Gemini API key to plan")

    st.divider()
    st.markdown("### Indexed Rules")
    for doc_name in st.session_state.docs:
        st.code(doc_name)

# Header
st.caption("AUTONOMOUS SALVAGE · FAISS RAG · GEMINI 3.5 FLASH-LITE")
st.title("🌊 DeepRecover AI Command Deck")
st.write(
    "Policy-grounded seabed recovery planning—separating ferrous scrap, claw-safe waste, "
    "hazardous cylinders, and protected marine life."
)

latest = st.session_state.latest_plan
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f'<div class="dr-card"><div class="dr-label">API Link</div>'
        f'<div class="dr-val">{"ONLINE" if active_key else "KEY NEEDED"}</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f'<div class="dr-card"><div class="dr-label">KB Sources</div>'
        f'<div class="dr-val">{len(st.session_state.docs)} Docs</div></div>',
        unsafe_allow_html=True,
    )
with c3:
    verdict_txt = latest["verdict"] if latest else "STANDBY"
    st.markdown(
        f'<div class="dr-card"><div class="dr-label">Latest Verdict</div>'
        f'<div class="dr-val">{verdict_txt}</div></div>',
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f'<div class="dr-card"><div class="dr-label">Logged Dives</div>'
        f'<div class="dr-val">{len(st.session_state.dive_logs)} Runs</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
tab1, tab2, tab3, tab4 = st.tabs(
    ["Mission Command", "Recovery Plan", "RAG Vault", "Copilot & Logs"]
)

with tab1:
    st.subheader("Quick Scenario Presets")
    preset_cols = st.columns(len(PRESETS))
    for col, preset_name in zip(preset_cols, PRESETS.keys()):
        with col:
            st.button(
                preset_name,
                key=f"preset_{preset_name}",
                width="stretch",
                on_click=apply_preset,
                args=(preset_name,),
            )

    st.divider()
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.text_area("Detected Object Description", key="object_desc", height=110)
    with col_b:
        st.selectbox(
            "Proposed Tool",
            ["Electromagnet", "Articulated Claw", "Sonar Inspection ROV", "Lift Bag"],
            key="tool",
        )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.number_input("Depth (m)", min_value=0.0, max_value=6000.0, step=0.5, key="depth_m")
    with m2:
        st.number_input("Current (knots)", min_value=0.0, max_value=10.0, step=0.1, key="current_knots")
    with m3:
        st.number_input("Nearest Fauna (m)", min_value=0.0, max_value=500.0, step=0.5, key="fauna_dist_m")

    if st.button("Generate Safe Recovery Plan", type="primary", width="stretch"):
        if not active_key:
            st.error("Please enter a valid Gemini API key (AIza...) in the sidebar first.")
        else:
            telemetry = {
                "object_desc": st.session_state.object_desc,
                "depth_m": st.session_state.depth_m,
                "current_knots": st.session_state.current_knots,
                "fauna_dist_m": st.session_state.fauna_dist_m,
                "tool": st.session_state.tool,
            }
            query = f"{telemetry['object_desc']} tool {telemetry['tool']} fauna {telemetry['fauna_dist_m']}m"
            try:
                retrieved = retrieve_context(st.session_state.docs, query=query, k=4)
                plan = generate_recovery_plan(active_key, telemetry, retrieved)
                st.session_state.latest_plan = plan
                st.session_state.dive_logs.append(
                    {
                        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                        "tool": telemetry["tool"],
                        "depth_m": telemetry["depth_m"],
                        "fauna_dist_m": telemetry["fauna_dist_m"],
                        "verdict": plan["verdict"],
                        "confidence": plan["confidence"],
                        "hazard_class": plan["hazard_class"],
                        "citations": ", ".join(plan.get("citations", [])),
                    }
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Planner error: {exc}")
with tab2:
    if not st.session_state.latest_plan:
        st.info("No recovery plan generated yet. Run a scenario in Mission Command.")
    else:
        plan = st.session_state.latest_plan
        st.markdown(f"### Verdict: `{plan['verdict']}`")
        st.write(f"**Hazard Class:** {plan['hazard_class']} | **Confidence:** {plan['confidence']}")
        st.write(plan.get("rationale", ""))
        st.markdown("#### Action Steps")
        for idx, step in enumerate(plan.get("action_steps", []), start=1):
            st.write(f"{idx}. {step}")
        st.markdown("#### Citations")
        st.write(", ".join(plan.get("citations", [])) or "None")

with tab3:
    st.subheader("RAG Knowledge Vault")
    uploaded = st.file_uploader("Upload Marine Safety Policy (.txt / .md)", type=["txt", "md"])
    if uploaded is not None:
        text = uploaded.getvalue().decode("utf-8", errors="replace")
        st.session_state.docs[uploaded.name] = text
        st.success(f"Indexed {uploaded.name}")

    for name, content in st.session_state.docs.items():
        with st.expander(name, expanded=(name == DEFAULT_MANUAL_NAME)):
            st.text(content)

with tab4:
    st.subheader("Mission Copilot")
    question = st.text_input("Ask about policies, tool constraints, or the latest verdict")
    if st.button("Ask Copilot"):
        if not active_key:
            st.error("Add a valid Gemini API key in the sidebar first.")
        elif question.strip():
            try:
                retrieved = retrieve_context(st.session_state.docs, query=question, k=3)
                context_txt = "\n".join(f"[{r['source']}] {r['text']}" for r in retrieved)
                client = get_gemini_client(active_key)
                resp = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=(
                        f"Answer concisely using only the policies and latest plan.\n"
                        f"Latest plan: {json.dumps(st.session_state.latest_plan)}\n"
                        f"Policies:\n{context_txt}\n\nQuestion: {question}"
                    ),
                )
                answer = (resp.text or "").strip()
                st.session_state.chat_history.append({"q": question, "a": answer})
            except Exception as exc:
                st.error(f"Copilot error: {exc}")

    for item in reversed(st.session_state.chat_history):
        st.markdown(f"**Q:** {item['q']}")
        st.write(item["a"])
        st.divider()

    st.subheader("Dive Log & CSV Export")
    if st.session_state.dive_logs:
        df = pd.DataFrame(st.session_state.dive_logs)
        st.dataframe(df, width="stretch")
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Dive Logs CSV",
            data=csv_bytes,
            file_name="deeprecover_dive_logs.csv",
            mime="text/csv",
        )
    else:
        st.caption("Generated recovery plans automatically append here for CSV export.")




        ####Get-NetTCPConnection -LocalPort 8502,8504,8505 -ErrorAction SilentlyContinue |
  #Select-Object -ExpandProperty OwningProcess -Unique |
 # ForEach-Object { Stop-Process -Id $_ -Force }

##streamlit run app.py --server.port 8506

##streamlit run app.py --server.port 0