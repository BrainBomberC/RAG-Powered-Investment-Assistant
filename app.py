# Main application file
#python -m streamlit run app.py


import streamlit as st
import os
import json
from datetime import datetime
from pathlib import Path

# 导入你原有的配置和核心逻辑
from config import FUND_CODES, NEWS_COLUMNS, DEFAULT_EMBED_MODEL, DEFAULT_COLLECTION_NAME, DEFAULT_TARGET_FUND_CODE
from run_pipeline import ensure_dir, crawl_funds, process_fund, crawl_news, process_news, merge_rag_dataset, build_vector_db
from generate_prompt_from_recent_news import (
    fetch_recent_news_by_days, 
    fetch_recent_fund_returns, 
    query_related_cases, 
    build_prompt_text,
    detect_latest_db_run,
    load_reference_funds_from_run,
    fetch_reference_fund_snapshots,
)

# ==========================================
# 页面全局设置 (简约优雅风格)
# ==========================================
st.set_page_config(
    page_title="智能基金投研系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义一些简单的 CSS 让界面更优雅
st.markdown("""
    <style>
    .main {background-color: #FAFAFA;}
    h1, h2, h3 {color: #2C3E50;}
    .stButton>button {border-radius: 8px; font-weight: bold;}
    </style>
    """, unsafe_allow_html=True)

st.title("📈 智能基金投研与预测辅助系统")
st.markdown("基于 RAG (检索增强生成) 与大语言模型的量化辅助工具")

# ==========================================
# 使用 Tabs 分隔两大核心功能
# ==========================================
tab1, tab2 = st.tabs(["⚙️ 步骤一：构建知识库 (数据抓取与处理)", "🧠 步骤二：生成AI预测提示词 (Prompt)"])

root_dir = Path(__file__).resolve().parent
FUND_NAME_BY_CODE = {code: name for name, code in FUND_CODES.items()}
DEFAULT_FUND_NAME = FUND_NAME_BY_CODE.get(DEFAULT_TARGET_FUND_CODE, next(iter(FUND_CODES)))


def build_fund_label(fund_code, fund_name=None):
    resolved_name = (fund_name or FUND_NAME_BY_CODE.get(fund_code, fund_code) or "").strip()
    if resolved_name and fund_code and fund_code not in resolved_name:
        return f"{resolved_name} ({fund_code})"
    return resolved_name or fund_code or "未知基金"


def format_percentage_value(value, decimals=4):
    if value in (None, ""):
        return "N/A"
    try:
        return f"{float(value):+.{decimals}f}%"
    except Exception:
        text = str(value).strip()
        if not text:
            return "N/A"
        return text if text.endswith("%") else f"{text}%"


def render_history_case_details(retrieval_rows):
    """在页面中展示历史事件的摘要、事件内基金表现与当前分片全文。"""
    if not retrieval_rows:
        st.info("未检索到历史事件。")
        return

    st.markdown("#### 历史事件详情")
    st.caption("Prompt 中仅写入事件摘要；这里保留每个历史事件的完整背景与事件内多基金走势，便于人工核查。")

    for idx, row in enumerate(retrieval_rows, start=1):
        fund_rows = row.get("fund_rows", []) or []
        chunk_count = int(row.get("chunk_count", 1) or 1)
        chunk_suffix = ""
        if chunk_count > 1:
            chunk_suffix = f" | 分片 {row.get('chunk_index', 1)}/{chunk_count}"

        expander_title = (
            f"事件{idx} | {row.get('date', '')}{chunk_suffix} | "
            f"基金数 {len(fund_rows)} | 相似度 {row.get('similarity', '')}"
        )
        with st.expander(expander_title, expanded=(idx == 1)):
            st.write(f"事件日期：{row.get('date', '')}")
            st.write(f"事件内基金数：{len(fund_rows)}")
            st.caption("事件内基金表现")
            if fund_rows:
                for fund_row in fund_rows:
                    fund_label = build_fund_label(
                        str(fund_row.get("fund_code", "") or ""),
                        fund_row.get("fund_name"),
                    )
                    st.write(
                        " | ".join(
                            [
                                fund_label,
                                f"当日涨跌 {format_percentage_value(fund_row.get('return_today'))}",
                                f"后续5日趋势 {fund_row.get('future_5d_trend', '') or '无'}",
                                f"5日累计 {format_percentage_value(fund_row.get('cumulative_5d'))}",
                            ]
                        )
                    )
            else:
                st.write("无基金数据")
            st.caption("Prompt 摘要")
            st.write(row.get("doc_preview", "") or "无")
            st.caption("当前分片全文")
            st.text_area(
                f"事件{idx}完整背景",
                value=row.get("doc_full", "") or "无",
                height=220,
                disabled=True,
                key=f"history_event_full_{idx}_{row.get('event_id', idx)}",
            )

# ------------------------------------------
# Tab 1: 构建知识库 (对接 run_pipeline.py)
# ------------------------------------------
with tab1:
    st.header("1. 更新数据与构建向量库")
    st.markdown("在此处抓取最新基金净值与新闻，并重新构建 Chroma 向量知识库。")
    
    col1, col2 = st.columns(2)
    with col1:
        run_date = st.date_input("选择运行日期", datetime.now())
        selected_fund_names = st.multiselect(
            "选择入库基金（可多选）",
            list(FUND_CODES.keys()),
            default=[DEFAULT_FUND_NAME],
        )
        selected_fund_codes = [FUND_CODES[name] for name in selected_fund_names]
        if selected_fund_codes:
            st.caption(f"当前将处理 {len(selected_fund_codes)} 只基金。")
        
    with col2:
        st.write("选择要执行的步骤：")
        do_fund = st.checkbox("抓取并处理基金数据", value=True)
        do_news = st.checkbox("抓取并处理新闻数据", value=True)
        do_merge = st.checkbox("合并 RAG 数据集", value=True)
        do_db = st.checkbox("重置并构建向量数据库", value=True)

    if st.button("▶ 开始构建知识库"):
        run_date_str = run_date.strftime("%Y-%m-%d")
        run_root = ensure_dir(root_dir / "runs" / run_date_str)
        if do_fund and not selected_fund_codes:
            st.warning("请至少选择一只入库基金。")
            st.stop()
        
        # 将 st.status 替换为兼容老版本的 st.spinner
        with st.spinner("正在执行数据流水线，请耐心等待..."):
            try:
                if do_fund:
                    st.write("正在抓取基金数据...")
                    crawl_funds(run_root, run_date_str, selected_fund_codes)
                    st.write("正在处理基金标签...")
                    process_fund(run_root, run_date_str, selected_fund_codes)
                if do_news:
                    st.write("正在抓取新闻数据...")
                    crawl_news(run_root, run_date_str)
                    st.write("正在聚合新闻特征...")
                    process_news(run_root)
                if do_merge:
                    st.write("正在进行时序对齐，生成 RAG 数据集...")
                    merge_rag_dataset(run_root)
                if do_db:
                    st.write("正在进行语义嵌入，构建向量数据库...")
                    build_vector_db(run_root, reset_db=True)
                
                st.success(f"✅ 知识库已成功更新至: {run_root}")
            except Exception as e:
                st.error(f"发生错误: {str(e)}")

# ------------------------------------------
# Tab 2: 生成提示词 (对接 generate_prompt)
# ------------------------------------------
with tab2:
    st.header("2. 生成 AI 预测提示词")
    st.markdown("基于最新新闻，从知识库检索相似历史，打包成供大模型推理的 Prompt。")
    
    col_a, col_b = st.columns([1, 2])
    
    with col_a:
        st.subheader("参数设置")
        prompt_fund_name = st.selectbox("选择预测基金", list(FUND_CODES.keys()), key="prompt_fund")
        prompt_fund_code = FUND_CODES[prompt_fund_name]
        
        days_window = st.slider("回看新闻天数", min_value=1, max_value=7, value=3)
        recent_fund_days = st.slider("展示近期基金涨跌天数", min_value=5, max_value=30, value=21)
        
        # 将字典转换为多选框
        selected_news_names = st.multiselect(
            "关注的新闻栏目", 
            list(NEWS_COLUMNS.keys()), 
            default=["美股导读", "全球导读", "黄金导读"]
        )
        selected_columns = {k: NEWS_COLUMNS[k] for k in selected_news_names}
        
        n_results = st.number_input("召回相似历史事件数", min_value=1, max_value=10, value=5)
        history_preview_chars = st.slider(
            "Prompt中历史事件摘要长度",
            min_value=120,
            max_value=1000,
            value=280,
            step=40,
            help="只影响写入 Prompt 的历史事件摘要长度；页面下方会展示当前分片全文和事件内基金表现。",
        )

    with col_b:
        st.subheader("生成结果")
        if st.button("🚀 生成预测 Prompt"):
            with st.spinner("正在抓取新闻并检索向量库，请稍候..."):
                try:
                    # 1. 获取近期新闻
                    recent_news = fetch_recent_news_by_days(days_window, selected_columns)
                    if not recent_news:
                        st.warning("所选时间窗口内未抓取到新闻。")
                        st.stop()
                    
                    target_date = sorted(recent_news.keys())[-1]
                    target_news_items = recent_news[target_date]
                    
                    # 组合新闻文本用于检索
                    query_text_parts = [f"【{list(item.keys())[0]}】{list(item.values())[0] or ''}" for item in target_news_items]
                    query_text = "\n".join(query_text_parts)

                    # 2. 获取近期基金表现
                    recent_fund_returns = fetch_recent_fund_returns(prompt_fund_code, target_date, recent_fund_days)

                    # 3. 检索向量库
                    db_run_date = detect_latest_db_run(root_dir)
                    db_path = root_dir / "runs" / db_run_date / "vector_db"
                    reference_funds = load_reference_funds_from_run(root_dir, db_run_date)
                    reference_fund_rows = fetch_reference_fund_snapshots(
                        fund_refs=reference_funds,
                        target_date=target_date,
                        recent_days=recent_fund_days,
                        target_fund_code=prompt_fund_code,
                    )
                    
                    retrieved = query_related_cases(
                        db_path=db_path,
                        collection_name=DEFAULT_COLLECTION_NAME,
                        embed_model=DEFAULT_EMBED_MODEL,
                        news_text=query_text,
                        n_results=n_results,
                        preview_chars=history_preview_chars,
                    )

                    # 4. 构建最终 Prompt
                    prompt_text = build_prompt_text(
                        target_date=target_date,
                        days_window=days_window,
                        selected_columns=selected_columns,
                        target_fund_code=prompt_fund_code,
                        fund_recent_returns=recent_fund_returns,
                        news_items=target_news_items,
                        retrieval_rows=retrieved,
                        target_fund_name=prompt_fund_name,
                        reference_fund_rows=reference_fund_rows,
                    )

                    st.success(f"✅ Prompt 生成成功！匹配到最新新闻日期：{target_date}")
                    
                    # 将结果保存入 session_state 以便下载按钮使用
                    st.session_state['prompt_text'] = prompt_text
                    st.session_state['news_json'] = json.dumps(recent_news, ensure_ascii=False, indent=2)
                    st.session_state['target_date'] = target_date
                    st.session_state['retrieved_cases'] = retrieved
                    st.session_state['history_preview_chars'] = history_preview_chars
                    st.session_state['db_run_date'] = db_run_date
                    st.session_state['reference_fund_rows'] = reference_fund_rows

                except Exception as e:
                    st.error(f"生成失败: {str(e)}")

        # 显示生成的 Prompt 和下载按钮
        if 'prompt_text' in st.session_state:
            prompt_text = st.session_state['prompt_text']
            target_date = st.session_state['target_date']
            
            st.text_area("您可以直接复制以下 Prompt 发送给 ChatGPT/Claude：", value=prompt_text, height=300)
            st.caption(f"当前 Prompt 使用的历史事件摘要长度：{st.session_state.get('history_preview_chars', 280)} 字。")
            st.caption(
                f"当前使用知识库日期：{st.session_state.get('db_run_date', '-')}"
                f"，知识库基金数：{len(st.session_state.get('reference_fund_rows', []))}"
            )
            if not st.session_state.get('reference_fund_rows'):
                st.info("当前向量库未保存基金清单，重建知识库后可在 Prompt 中加入多基金参考。")
            
            # 这里的下载按钮，会通过浏览器的下载机制，将文件保存到用户电脑本地
            # 取消复杂的列嵌套，直接让按钮上下排列
            st.download_button(
                label="📥 下载 Prompt 为 TXT",
                data=prompt_text,
                file_name=f"Prompt_{target_date}.txt",
                mime="text/plain"
            )
            
            st.download_button(
                label="📥 下载当日新闻 JSON",
                data=st.session_state['news_json'],
                file_name=f"News_{target_date}.json",
                mime="application/json"
            )

            render_history_case_details(st.session_state.get('retrieved_cases', []))

# (Content of the file) 
