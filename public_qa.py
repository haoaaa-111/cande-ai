#!/usr/bin/env python
"""CANDE-AI RAG System - 企业级知识检索助手

启动方式:
    streamlit run public_qa.py --server.port 8502 --server.address 0.0.0.0

公网访问:
    ngrok http 8502
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT))

# Load environment variables
load_dotenv(_PROJECT_ROOT / ".env")

from src.core.settings import load_settings, resolve_path
from src.core.trace.trace_context import TraceContext
from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

logger = logging.getLogger(__name__)

# API Configuration from environment variables
MIMO_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
MIMO_API_KEY = os.getenv("LLM_API_KEY", "")
MIMO_MODEL = os.getenv("LLM_MODEL", "gpt-4")

SYSTEM_PROMPT = """你是一个专业的知识问答助手。请根据提供的参考资料回答用户问题。

规则：
1. 只基于参考资料回答，不要编造信息
2. 回答时必须引用来源编号，格式为 [1][2] 等
3. 如果资料中没有相关信息，明确说明"参考资料中未找到相关信息"
4. 回答要简洁、专业、有条理
5. 优先使用结构化格式（列表、表格等）展示信息"""

TRACES_PATH = resolve_path("logs/traces.jsonl")


def _get_collections(settings: Any) -> List[str]:
    try:
        store = VectorStoreFactory.create(settings)
        if hasattr(store, 'client'):
            return [c.name for c in store.client.list_collections()]
    except Exception:
        pass
    return ["default"]


def _write_trace(trace: TraceContext) -> None:
    trace.finish()
    TRACES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TRACES_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")


def _get_reranker():
    if "reranker" not in st.session_state:
        import os
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from sentence_transformers import CrossEncoder
        st.session_state.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return st.session_state.reranker


def _retrieve(
    query: str,
    collection: str,
    settings: Any,
    top_k: int = 5,
    trace: TraceContext = None,
    enable_rerank: bool = False,
) -> List[Dict]:
    t0 = time.time()
    store = VectorStoreFactory.create(settings, collection_name=collection)
    emb = EmbeddingFactory.create(settings)

    t1 = time.time()
    vec = emb.embed([query])[0]
    if trace:
        trace.record_stage("query_processing", {
            "original_query": query,
            "method": "dense_embedding",
            "provider": settings.embedding.provider,
            "model": settings.embedding.model,
            "keywords": [],
        }, elapsed_ms=(time.time() - t1) * 1000)

    t2 = time.time()
    results = store.query(vec, top_k=top_k)
    if trace:
        trace.record_stage("dense_retrieval", {
            "method": "cosine_similarity",
            "provider": settings.embedding.provider,
            "top_k": top_k,
            "collection": collection,
            "result_count": len(results),
            "chunks": [{"text": r.get("text", "")[:200], "score": r.get("score", 0)} for r in results[:5]],
        }, elapsed_ms=(time.time() - t2) * 1000)

    if enable_rerank and results:
        t3 = time.time()
        reranker = _get_reranker()
        pairs = [(query, r.get("text", "")) for r in results]
        scores = reranker.predict(pairs)
        for i, r in enumerate(results):
            r["score"] = float(scores[i])
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        results = results[:top_k]
        if trace:
            trace.record_stage("rerank", {
                "method": "cross_encoder",
                "provider": "sentence-transformers",
                "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "input_count": len(pairs),
                "output_count": len(results),
                "chunks": [{"text": r.get("text", "")[:200], "score": r.get("score", 0)} for r in results[:5]],
            }, elapsed_ms=(time.time() - t3) * 1000)

    return results


def _build_context_block(sources: List[Dict]) -> str:
    blocks = []
    for i, chunk in enumerate(sources):
        text = chunk.get('text', '')[:800]
        metadata = chunk.get('metadata', {})
        source_file = Path(metadata.get('source_path', '未知')).name
        chunk_idx = metadata.get('chunk_index', '?')
        blocks.append(f"[{i+1}] (来源: {source_file}, 片段: {chunk_idx})\n{text}")
    return "\n\n---\n\n".join(blocks)


def _generate_answer(
    query: str,
    context_chunks: List[Dict],
    trace: TraceContext = None,
) -> str:
    context = _build_context_block(context_chunks)

    t0 = time.time()
    client = OpenAI(base_url=MIMO_BASE_URL, api_key=MIMO_API_KEY)
    response = client.chat.completions.create(
        model=MIMO_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"参考资料：\n\n{context}\n\n问题：{query}"}
        ],
        max_tokens=1024,
        temperature=0.3
    )
    answer = response.choices[0].message.content

    if trace:
        trace.record_stage("llm_generation", {
            "model": MIMO_MODEL,
            "provider": "mimo",
            "input_tokens": response.usage.prompt_tokens if response.usage else 0,
            "output_tokens": response.usage.completion_tokens if response.usage else 0,
        }, elapsed_ms=(time.time() - t0) * 1000)

    return answer


def render():
    st.set_page_config(
        page_title="灿德建材AI检索助手",
        page_icon="🏗️",
        layout="wide",
    )

    st.title("🏗️ 灿德建材AI检索助手")
    st.caption("智能检索产品资料 · AI自动生成专业回答")

    settings = load_settings()
    collections = _get_collections(settings)

    with st.expander("⚙️ 调试设置", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            default_index = collections.index("sanitary-ware") if "sanitary-ware" in collections else 0
            collection = st.selectbox("知识库", collections, index=default_index, key="sqa_collection")
        with col2:
            top_k = st.slider("返回条数", 1, 10, 5, key="sqa_topk")
        enable_rerank = st.checkbox(
            "启用精排 (Cross-Encoder)",
            value=False,
            key="sqa_rerank",
            help="首次启用需加载模型（约10秒），后续查询秒出"
        )

    query = st.text_input(
        "输入你的问题",
        placeholder="例：淋浴花洒有哪些型号？",
        key="sqa_query"
    )

    if st.button("🔍 提问", type="primary", key="sqa_btn") and query:
        if "sqa_collection" not in st.session_state:
            collection = "sanitary-ware" if "sanitary-ware" in collections else collections[0]
        if "sqa_topk" not in st.session_state:
            top_k = 5
        if "sqa_rerank" not in st.session_state:
            enable_rerank = False

        trace = TraceContext(trace_type="query")
        trace.metadata = {
            "query": query,
            "collection": collection,
            "top_k": top_k,
            "source": "public_qa",
            "rerank": enable_rerank,
        }

        with st.spinner("正在检索..."):
            try:
                results = _retrieve(query, collection, settings, top_k, trace, enable_rerank)
            except Exception as e:
                st.error(f"检索失败: {e}")
                _write_trace(trace)
                return

        if not results:
            st.warning("未找到相关内容")
            _write_trace(trace)
            return

        st.success(f"找到 {len(results)} 条相关内容")

        with st.spinner("AI 正在生成回答..."):
            try:
                answer = _generate_answer(query, results, trace)
            except Exception as e:
                st.error(f"生成回答失败: {e}")
                _write_trace(trace)
                return

        _write_trace(trace)

        st.divider()
        st.subheader("📝 回答")
        st.markdown(answer)

        st.divider()
        st.subheader("📚 参考来源")
        for i, r in enumerate(results):
            metadata = r.get('metadata', {})
            source_path = metadata.get('source_path', '')
            source_name = Path(source_path).name if source_path else '未知'
            chunk_idx = metadata.get('chunk_index', '?')
            score = r.get('score', 0)
            with st.expander(f"[{i+1}] {source_name} · 片段{chunk_idx} · score={score:.3f}"):
                st.text(r.get('text', '')[:500])
                if source_path:
                    st.caption(f"完整路径: {source_path}")

    st.divider()
    st.caption("Powered by 灿德建材 · AI检索助手 v1.0")


if __name__ == "__main__":
    render()
