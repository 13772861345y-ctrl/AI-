import streamlit as st
import os
import json
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# ================= 1. 页面基本配置 =================
st.set_page_config(page_title="转基因安全评价AI助手", layout="wide", page_icon="🌾")

# 环境变量与路径 (请确保与你的实际路径一致)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
JSONL_PATH = r"D:/HuaweiMoveData/Users/高宇/Desktop/图书馆/检索结果/gmo_project/gmo_knowledge_base.jsonl"

# ================= 2. 核心后端逻辑 (缓存加速) =================

@st.cache_resource
def init_gmo_database():
    """初始化内存数据库并加载 1260 条切片"""
    client = chromadb.Client()
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    collection = client.create_collection(name="gmo_web_db", embedding_function=emb_fn)
    
    if os.path.exists(JSONL_PATH):
        with open(JSONL_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()
            ids, docs, metas = [], [], []
            for i, line in enumerate(lines):
                data = json.loads(line)
                ids.append(f"id_{i}")
                docs.append(data["content"])
                metas.append({"source": data["source"]})
            # 批量导入
            collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection

def expand_query(query):
    """同义词扩展逻辑"""
    thesaurus = {
        "代谢组学": ["代谢物", "次生代谢", "成分分析", "营养成分", "metabolomics"],
        "非期望效应": ["意外变化", "显著差异", "unintended effects"],
        "抗虫水稻": ["Bt水稻", "Cry1Ab", "Cry1Ac", "TT31-1", "华恢1号"]
    }
    terms = [query]
    for k, v in thesaurus.items():
        if k in query: terms.extend(v)
    return " ".join(list(set(terms)))

# ================= 3. Streamlit 界面设计 =================

# 侧边栏：配置与状态
with st.sidebar:
    st.title("⚙️ 系统配置")
    api_key = st.text_input("输入 OpenAI/DeepSeek API Key:", type="password")
    model_choice = st.selectbox("选择大模型:", ["deepseek-chat", "qwen-plus"])
    st.divider()
    st.info("💡 提示：本系统已加载 13 篇专业文献，共计 1260 条知识切片。")
    if st.button("刷新知识库"):
        st.cache_resource.clear()
        st.rerun()

# 主界面
st.title("🌾 转基因非期望效应评估专家系统")
st.caption("基于 RAG (检索增强生成) 技术的科研辅助工具")

# 初始化数据库
try:
    with st.spinner("正在加载知识库..."):
        collection = init_gmo_database()
except Exception as e:
    st.error(f"数据库加载失败: {e}")

# 初始化聊天记录
if "messages" not in st.session_state:
    st.session_state.messages = []

# 显示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请提问，例如：TT31-1水稻是否存在非预期成分差异？"):
    if not api_key:
        st.warning("请先在左侧输入 API Key！")
    else:
        # 1. 显示用户消息
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 2. 生成回答
        with st.chat_message("assistant"):
            with st.spinner("查阅文献中..."):
                # A. 检索
                enhanced_q = expand_query(prompt)
                results = collection.query(query_texts=[enhanced_q], n_results=8)
                context = "\n---\n".join(results['documents'][0])
                sources = list(set([m['source'] for m in results['metadatas'][0]]))
                
                # B. 调用 LLM
                llm_client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
                response = llm_client.chat.completions.create(
                    model=model_choice,
                    messages=[
                        {"role": "system", "content": f"你是一位生物安全专家。请基于以下文献片段回答问题。若未提及请如实告知。要求严谨并注明来源。\n\n【背景文献】：\n{context}"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3
                )
                full_response = response.choices[0].message.content
                
                # C. 展示结果
                st.markdown(full_response)
                st.markdown("---")
                st.markdown(f"**📚 参考源文件：** \n`{'` | `'.join(sources)}`")
                
                # D. 详情展开（可选）
                with st.expander("查看原始检索切片"):
                    for i, doc in enumerate(results['documents'][0]):
                        st.write(f"**片段 {i+1} (来自 {results['metadatas'][0][i]['source']}):**")
                        st.text(doc)

        st.session_state.messages.append({"role": "assistant", "content": full_response})
