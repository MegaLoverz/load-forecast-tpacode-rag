import streamlit as st
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
import plotly.express as px

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# 0. Page & Secrets Configuration
# ==========================================
st.set_page_config(page_title="Load Forecasting & TPA AI Assistant (PoC)", page_icon="⚡", layout="wide")

def get_secret(key: str, default: str = "") -> str:
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default

API_URL = get_secret("API_URL", "https://etp-fastapi-service.onrender.com/api/v1/forecast")
ETP_API_KEY = get_secret("ETP_API_KEY", "")
DEFAULT_GEMINI_KEY = get_secret("GEMINI_API_KEY", "")
GEMINI_MODEL = get_secret("GEMINI_MODEL", "gemini-3.5-flash-lite")

# ==========================================
# 1. Core Engines & Caching
# ==========================================
@st.cache_resource(show_spinner="กำลังโหลดฐานข้อมูลเวกเตอร์ TPA Code เข้าสู่หน่วยความจำ...")
def load_tpa_retriever():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    vector_db = FAISS.load_local(
        "faiss_tpa_index",
        embedding_model,
        allow_dangerous_deserialization=True
    )
    return vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 20}
    )

def query_tpa_rag(question: str, api_key: str):
    retriever = load_tpa_retriever()
    docs = retriever.invoke(question)
    context_text = "\n\n".join(doc.page_content for doc in docs)

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=0,
        api_key=api_key
    )

    prompt = ChatPromptTemplate.from_template("""
คุณคือวิศวกรผู้เชี่ยวชาญด้านระเบียบการเปิดให้ใช้ระบบโครงข่ายไฟฟ้าแก่บุคคลที่สาม (TPA Code) ของประเทศไทย
จงตอบคำถามโดยใช้ข้อมูลจาก "ข้อมูลบริบท" ด้านล่างนี้ 
หากไม่มีคำตอบตรงๆ ให้สรุปความหมายจากข้อกำหนดหรือนิยามที่เกี่ยวข้องที่สุดที่มีในบริบท พร้อมระบุหมายเลขข้อ (เช่น ข้อ ๔.๑๓) อ้างอิงด้วย
หากเนื้อหาไม่เกี่ยวข้องเลยจริงๆ ให้ตอบว่า "ไม่พบข้อมูลในเอกสาร" ห้ามคิดเอาเองเด็ดขาด

ข้อมูลบริบท:
{context}

คำถาม: {input}
""")

    chain = prompt | llm | StrOutputParser()
    answer = chain.stream({"context": context_text, "input": question})
    return answer, docs

def get_historical_data(meter_id: str) -> pd.DataFrame:
    bkk_tz = timezone(timedelta(hours=7))
    now = datetime.now(bkk_tz).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    profiles = {
        "M-001": [95.05, 106.75, 114.69],  # โหลดขาขึ้น (Peak Ramp-up)
        "M-002": [84.20, 89.50, 93.80],    # โหลดระดับกลาง (Steady Commercial)
        "M-003": [108.40, 101.20, 96.50],  # โหลดขาลง (Off-Peak Ramp-down)
    }
    loads = profiles.get(meter_id, [95.05, 106.75, 114.69])
    return pd.DataFrame([
        {"meter_id": meter_id, "timestamp": now - timedelta(hours=2), "load_kw": loads[0]},
        {"meter_id": meter_id, "timestamp": now - timedelta(hours=1), "load_kw": loads[1]},
        {"meter_id": meter_id, "timestamp": now, "load_kw": loads[2]}
    ])

# ==========================================
# 2. Session State
# ==========================================
if "forecast_data" not in st.session_state:
    st.session_state.forecast_data = None

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "สวัสดีครับ ผมคือ AI ผู้เชี่ยวชาญด้านข้อกำหนดการเปิดใช้ระบบโครงข่ายไฟฟ้าให้แก่บุคคลที่สาม (TPA Code) มีข้อกำหนดส่วนไหนที่ต้องการตรวจสอบไหมครับ?"
        }
    ]

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# ==========================================
# 3. Sidebar
# ==========================================
with st.sidebar:
    st.header("⚙️ Control Panel")

    st.subheader("1. ตั้งค่าพยากรณ์โหลด (AMR)")
    selected_meter = st.selectbox("เลือกรหัสเครื่องวัดฯ (AMR)", ["M-001", "M-002", "M-003"])
    submit_btn = st.button("🚀 ประมวลผลล่วงหน้า 1 ชั่วโมง", use_container_width=True)

    st.markdown("---")
    st.subheader("2. ตั้งค่าระบบ AI (TPA RAG)")
    user_gemini_key = st.text_input(
        "Gemini API Key (เว้นว่างได้หากตั้งค่าใน Secrets แล้ว)",
        value=DEFAULT_GEMINI_KEY,
        type="password"
    )
    if st.button("🗑️ ล้างประวัติการสนทนา AI", use_container_width=True):
        st.session_state.messages = [st.session_state.messages[0]]
        st.rerun()

# ==========================================
# 4. Main Layout & Multi-Tab
# ==========================================
st.title("⚡ Load Forecasting & Thai TPA Code AI Assistant")
st.markdown("Personal Proof-of-Concept (PoC): API-driven hourly load forecasting & clause-cited Thai TPA regulatory RAG assistant.")
st.caption("ℹ️ Disclaimer: Independent personal prototype built with synthetic AMR load profiles and publicly available ERC Draft TPA Code hearing documents. Not an official utility system.")

tab1, tab2 = st.tabs(["📈 Smart Load Forecasting", "🤖 TPA Code AI Assistant (RAG)"])

# ------------------------------------------
# TAB 1: Smart Load Forecasting
# ------------------------------------------
with tab1:
    if submit_btn:
        if not ETP_API_KEY:
            st.error("⚠️ ยังไม่ได้ตั้งค่า ETP_API_KEY ใน Streamlit Secrets")
        else:
            df_history = get_historical_data(selected_meter)
            payload = {"data": df_history.assign(timestamp=lambda x: x.timestamp.astype(str)).to_dict(orient="records")}
            headers = {"X-API-Key": ETP_API_KEY, "Content-Type": "application/json"}

            with st.spinner("กำลังเชื่อมต่อ FastAPI Pipeline บน Render (หากเซิร์ฟเวอร์เพิ่งตื่นอาจใช้เวลา ~30–45 วินาที)..."):
                try:
                    response = requests.post(API_URL, json=payload, headers=headers, timeout=90)
                    if response.status_code == 200:
                        st.session_state.forecast_data = {
                            "meter_id": selected_meter,
                            "df_history": df_history,
                            "result": response.json()
                        }
                        st.success("✅ เชื่อมต่อ API สำเร็จ โมเดลทำงานสมบูรณ์")
                    elif response.status_code == 401:
                        st.error("❌ การเข้าถึงถูกปฏิเสธ: ETP API Key ไม่ถูกต้อง")
                    else:
                        st.error(f"⚠️ Error {response.status_code}: {response.text}")
                except Exception as e:
                    st.error(f"🔌 ไม่สามารถเชื่อมต่อเซิร์ฟเวอร์ได้: {e}")

    if st.session_state.forecast_data:
        data = st.session_state.forecast_data
        res = data["result"]
        df_hist = data["df_history"].copy()
        m_id = data["meter_id"]

        pred_kw = res["prediction_kw"]
        target_time = pd.to_datetime(res["forecast_target_time"])

        col1, col2, col3 = st.columns(3)
        col1.metric(label="เป้าหมายเวลาพยากรณ์", value=target_time.strftime("%H:%M"))
        col2.metric(
            label="ปริมาณโหลดพยากรณ์",
            value=f"{pred_kw:.2f} kW",
            delta=f"{pred_kw - df_hist.iloc[-1]['load_kw']:.2f} kW (เทียบชั่วโมงนี้)"
        )
        col3.metric(label="API Latency", value=f"{res['latency_ms']} ms", delta_color="inverse")

        df_hist["type"] = "Actual (ข้อมูลจริง)"
        df_future = pd.DataFrame([{
            "meter_id": m_id,
            "timestamp": target_time,
            "load_kw": pred_kw,
            "type": "Forecast (พยากรณ์ AI)"
        }])
        df_plot = pd.concat([df_hist, df_future], ignore_index=True)

        fig = px.line(
            df_plot, x="timestamp", y="load_kw", color="type", markers=True,
            title=f"แนวโน้มการใช้พลังงานไฟฟ้า: {m_id}",
            labels={"timestamp": "เวลา", "load_kw": "ปริมาณโหลด (kW)"},
            color_discrete_map={"Actual (ข้อมูลจริง)": "#1f77b4", "Forecast (พยากรณ์ AI)": "#ff7f0e"}
        )
        fig.update_traces(line=dict(width=3), marker=dict(size=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("👈 เลือกรหัสเครื่องวัดฯ (AMR) และกดปุ่ม **'ประมวลผลล่วงหน้า 1 ชั่วโมง'** ที่แถบเมนูด้านซ้ายเพื่อเริ่มจำลองการพยากรณ์")

# ------------------------------------------
# TAB 2: TPA Code AI Assistant (RAG)
# ------------------------------------------
with tab2:
    st.subheader("📋 ระบบสืบค้นร่างข้อกำหนดการเปิดใช้ระบบโครงข่ายไฟฟ้าให้แก่บุคคลที่สาม (TPA Code)")

    st.caption("💡 ตัวอย่างคำถามทดสอบ (คลิกเพื่อลองถามทันที):")
    q_col1, q_col2, q_col3 = st.columns(3)
    if q_col1.button("หลักการ First come, first served คืออะไร?", use_container_width=True):
        st.session_state.pending_prompt = "หลักการ First come, first served และ Use-It-Or-Lose-It ใน TPA Code หมายความว่าอย่างไร?"
    if q_col2.button("การคิดค่าบริการ Imbalance แบ่งเป็นกี่กรณี?", use_container_width=True):
        st.session_state.pending_prompt = "การคำนวณค่าบริการ Imbalance Charge กรณี Positive และ Negative Imbalance คิดอย่างไร?"
    if q_col3.button("ผู้ขอเชื่อมต่อต้องส่งแผนล่วงหน้ากี่วัน?", use_container_width=True):
        st.session_state.pending_prompt = "ผู้ใช้บริการต้องส่งแผนการส่งจ่ายไฟฟ้ารายปี รายเดือน และรายวัน ล่วงหน้าภายในเวลาใดบ้าง?"

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg:
                with st.expander("🔍 ดูเอกสารอ้างอิงต้นฉบับ (Retrieved Chunks)"):
                    for idx, doc in enumerate(msg["sources"]):
                        page_num = doc.metadata.get("page", 0) + 1
                        st.caption(f"**[อ้างอิงชิ้นที่ {idx+1} | หน้า PDF ที่ {page_num}]**")
                        st.text(doc.page_content.strip())
                        st.divider()

    typed_query = st.chat_input("พิมพ์คำถามเกี่ยวกับระเบียบ TPA เช่น 'บุคคลที่สาม และวิธี First come, first served หมายความว่าอย่างไร?'")
    user_query = typed_query or st.session_state.pending_prompt

    if user_query:
        st.session_state.pending_prompt = None
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if not user_gemini_key:
                st.warning("⚠️ กรุณาใส่ Gemini API Key ใน Streamlit Secrets หรือในแถบเมนูด้านซ้ายก่อนใช้งานครับ")
            else:
                with st.spinner("กำลังค้นหาข้อกำหนด TPA Code และสังเคราะห์คำตอบ..."):
                    try:
                        answer, source_docs = query_tpa_rag(user_query, user_gemini_key)
                        full_answer = st.write_stream(answer)

                        with st.expander("🔍 ดูเอกสารอ้างอิงต้นฉบับ (Retrieved Chunks)"):
                            for idx, doc in enumerate(source_docs):
                                page_num = doc.metadata.get("page", 0) + 1
                                st.caption(f"**[อ้างอิงชิ้นที่ {idx+1} | หน้า PDF ที่ {page_num}]**")
                                st.text(doc.page_content.strip())
                                st.divider()

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": full_answer,
                            "sources": source_docs
                        })
                    except Exception as e:
                        st.error(f"เกิดข้อผิดพลาดในการเชื่อมต่อ AI: {e}")