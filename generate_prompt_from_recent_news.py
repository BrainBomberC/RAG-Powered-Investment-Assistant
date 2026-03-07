# Generate prompts from recent news
import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from config import (
    DEFAULT_COLLECTION_NAME, # 默认 Chroma 集合名
    DEFAULT_EMBED_MODEL, # 默认 Embedding 模型
    DEFAULT_TARGET_FUND_CODE, # 默认目标基金代码
    FUND_CODES, # 可选基金代码字典，key=基金名，value=基金代码
    NEWS_COLUMNS, # 可选新闻栏目字典，key=栏目名，value=栏目ID
)

FUND_API_URL = "http://api.fund.eastmoney.com/f10/lsjz"
NEWS_API_URL = "https://np-listapi.eastmoney.com/comm/web/getNewsByColumns"
ELLIPSIS_SUFFIXES = ("...", "……", "…")
SENTENCE_ENDINGS = ("。", "！", "？", ";", "；", ".", "!", "?", "\n")
FUND_NAME_BY_CODE = {code: name for name, code in FUND_CODES.items()}


def ensure_dir(path: Path) -> Path:
    """确保目录存在。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_date(date_str: str) -> datetime:
    """解析 YYYY-MM-DD 日期字符串；格式不正确时抛出 ValueError。"""
    return datetime.strptime(date_str, "%Y-%m-%d")


def normalize_inline_text(text: Optional[str]) -> str:
    """压平空白，便于在 prompt 中单行展示。"""
    return " ".join((text or "").split())


def get_fund_name(fund_code: str) -> str:
    """根据基金代码返回基金名称。"""
    return FUND_NAME_BY_CODE.get(fund_code, fund_code)


def build_fund_label(fund_code: str, fund_name: Optional[str] = None) -> str:
    """组合基金名称和代码，便于界面或 prompt 统一展示。"""
    resolved_name = (fund_name or get_fund_name(fund_code) or "").strip()
    if resolved_name and fund_code and fund_code not in resolved_name:
        return f"{resolved_name} ({fund_code})"
    return resolved_name or fund_code or "未知基金"


def parse_int(value: object, default: int = 1) -> int:
    """把任意值稳健地转换为整数。"""
    try:
        return int(value)
    except Exception:
        return default


def format_percentage_value(value: object, decimals: int = 4) -> str:
    """统一格式化涨跌幅字段。"""
    if value in (None, ""):
        return "N/A"

    try:
        return f"{float(value):+.{decimals}f}%"
    except Exception:
        text = str(value).strip()
        if not text:
            return "N/A"
        return text if text.endswith("%") else f"{text}%"


def build_event_id_from_parts(date_str: str, chunk_index: int, news_context: Optional[str]) -> str:
    """根据日期、分片序号和新闻内容生成稳定的事件ID。"""
    normalized_text = normalize_inline_text(news_context)
    digest = hashlib.sha1(normalized_text.encode("utf-8")).hexdigest()[:12] if normalized_text else "no_context"
    return f"{date_str}__event_{chunk_index:03d}_{digest}"


def resolve_event_id_from_row(row: dict) -> str:
    """从 RAG 行或 metadata 中解析事件ID；旧数据则按内容回退生成。"""
    event_id = str(row.get("Event_ID") or row.get("event_id") or "").strip()
    if event_id:
        return event_id

    date_str = str(row.get("Date") or row.get("date") or "").strip()
    chunk_index = parse_int(row.get("Chunk_Index") or row.get("chunk_index"), default=1)
    news_context = row.get("News_Context") or row.get("news_context") or ""
    sample_id = str(row.get("Sample_ID") or row.get("sample_id") or "").strip()
    if date_str:
        return build_event_id_from_parts(date_str, chunk_index, news_context or sample_id)
    if sample_id:
        return sample_id
    return build_event_id_from_parts("unknown", chunk_index, news_context)


def sort_event_fund_rows(fund_rows: List[dict], target_fund_code: Optional[str] = None) -> List[dict]:
    """把事件内基金表现按目标基金优先、其余按名称排序。"""
    return sorted(
        fund_rows,
        key=lambda row: (
            0 if str(row.get("fund_code", "") or "") == str(target_fund_code or "") else 1,
            str(row.get("fund_name") or get_fund_name(str(row.get("fund_code", "") or ""))),
            str(row.get("fund_code", "") or ""),
        ),
    )


def build_event_fund_summary_lines(fund_rows: List[dict], target_fund_code: Optional[str] = None) -> List[str]:
    """把单个历史事件下的多基金表现整理成 prompt 可读文本。"""
    lines: List[str] = []
    for row in sort_event_fund_rows(fund_rows, target_fund_code=target_fund_code):
        fund_code = str(row.get("fund_code", "") or "")
        fund_label = build_fund_label(fund_code, row.get("fund_name"))
        if fund_code and fund_code == str(target_fund_code or ""):
            fund_label = f"{fund_label} [目标基金]"
        lines.append(
            " | ".join(
                [
                    f"- {fund_label}",
                    f"当日涨跌 {format_percentage_value(row.get('return_today'))}",
                    f"后续5日趋势 {row.get('future_5d_trend') or '无'}",
                    f"5日累计 {format_percentage_value(row.get('cumulative_5d'))}",
                ]
            )
        )
    return lines


def shorten_text_for_prompt(text: Optional[str], max_chars: int) -> str:
    """按句子优先截断文本，避免 prompt 中出现半句话。"""
    cleaned = normalize_inline_text(text)
    if not cleaned or len(cleaned) <= max_chars:
        return cleaned

    cutoff = cleaned[:max_chars]
    best_stop = max(cutoff.rfind(token) for token in SENTENCE_ENDINGS)
    if best_stop >= max_chars // 2:
        cutoff = cutoff[: best_stop + 1]

    return cutoff.rstrip("，,、；;:： ") + "..."


def title_looks_truncated(title: str) -> bool:
    """东方财富列表接口里部分标题本身就以省略号结尾。"""
    stripped = title.rstrip()
    return any(stripped.endswith(suffix) for suffix in ELLIPSIS_SUFFIXES)


def build_recent_news_lines(news_items: List[dict], summary_chars: int = 72) -> List[str]:
    """构造 prompt 中展示的近期新闻条目。"""
    lines: List[str] = []
    for item in news_items:
        for title, summary in item.items():
            line = f"- {title}"
            if title_looks_truncated(title):
                summary_snippet = shorten_text_for_prompt(summary, max_chars=summary_chars)
                if summary_snippet:
                    line = f"{line}（摘要补充：{summary_snippet}）"
            lines.append(line)
    return lines


def print_available_columns() -> None:
    """打印可选栏目，便于用户直接复制到 --columns。"""
    print("可选新闻栏目（--columns 使用以下名称或ID，逗号分隔）:")
    for name, col_id in NEWS_COLUMNS.items():
        print(f"- {name} ({col_id})")


def print_available_funds() -> None:
    """打印可选基金代码。"""
    print("可选目标基金（--target-fund-code 使用以下代码）:")
    for name, code in FUND_CODES.items():
        print(f"- {name}: {code}")


def load_reference_funds_from_run(root: Path, run_date: str) -> List[Dict[str, str]]:
    """读取某次建库时选中的基金清单。"""
    run_root = root / "runs" / run_date
    manifest_path = run_root / "fund_processed" / "selected_funds.json"
    fund_json_path = run_root / "fund_processed" / "fund_processed_data.json"

    rows: List[dict] = []
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            rows = json.load(f)
    elif fund_json_path.exists():
        with fund_json_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        return []

    selected_funds: List[Dict[str, str]] = []
    seen = set()
    for row in rows:
        fund_code = str(row.get("fund_code") or row.get("Fund_Code") or "").strip()
        if not fund_code or fund_code in seen:
            continue
        selected_funds.append(
            {
                "fund_code": fund_code,
                "fund_name": str(
                    row.get("fund_name") or row.get("Fund_Name") or get_fund_name(fund_code)
                ).strip(),
            }
        )
        seen.add(fund_code)
    return selected_funds


def load_event_case_index(db_path: Path) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """从 rag_final_dataset.json 构建事件索引与 sample->event 映射。"""
    data_file = db_path.parent / "rag_dataset" / "rag_final_dataset.json"
    if not data_file.exists():
        return {}, {}

    event_index: Dict[str, dict] = {}
    sample_to_event: Dict[str, str] = {}

    with data_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            event_id = resolve_event_id_from_row(row)
            sample_id = str(row.get("Sample_ID") or row.get("sample_id") or "").strip()
            if sample_id:
                sample_to_event[sample_id] = event_id

            event_entry = event_index.setdefault(
                event_id,
                {
                    "event_id": event_id,
                    "date": str(row.get("Date") or row.get("date") or ""),
                    "chunk_index": parse_int(row.get("Chunk_Index") or row.get("chunk_index"), default=1),
                    "chunk_count": parse_int(row.get("Chunk_Count") or row.get("chunk_count"), default=1),
                    "doc_full": row.get("News_Context") or row.get("news_context") or "",
                    "fund_rows": [],
                    "_fund_keys": set(),
                },
            )

            fund_code = str(row.get("Fund_Code") or row.get("fund_code") or "").strip()
            fund_name = str(
                row.get("Fund_Name") or row.get("fund_name") or get_fund_name(fund_code)
            ).strip()
            fund_key = (fund_code, sample_id or event_id)
            if fund_key in event_entry["_fund_keys"]:
                continue

            event_entry["_fund_keys"].add(fund_key)
            event_entry["fund_rows"].append(
                {
                    "fund_code": fund_code,
                    "fund_name": fund_name,
                    "return_today": row.get("Return_Today", row.get("return_today", "")),
                    "future_5d_trend": row.get("Future_5d_Trend", row.get("future_5d_trend", "")),
                    "cumulative_5d": row.get("Cumulative_5d", row.get("cumulative_5d", "")),
                    "close": row.get("Close", row.get("close", "")),
                    "sample_id": sample_id,
                }
            )

    for event_entry in event_index.values():
        event_entry.pop("_fund_keys", None)
        event_entry["fund_rows"] = sort_event_fund_rows(event_entry["fund_rows"])

    return event_index, sample_to_event


def fetch_recent_news_by_days(days_window: int, columns: Dict[str, str]) -> Dict[str, List[dict]]:
    """按天数窗口抓取新闻。

    参数说明：
    - days_window: 回看天数（例如 3 代表抓今天+前两天）
    - columns: 栏目字典，key=栏目名，value=栏目ID
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        ),
        "Referer": "https://stock.eastmoney.com/",
    }

    now = datetime.now()
    cutoff = (now - timedelta(days=days_window - 1)).replace(hour=0, minute=0, second=0, microsecond=0)

    data_by_date: Dict[str, List[dict]] = defaultdict(list)
    seen_titles: Dict[str, set] = defaultdict(set)

    for col_name, col_id in columns.items():
        print(f"[抓取] 栏目: {col_name} ({col_id})")
        page = 1
        stop = False

        while not stop:
            params = {
                "client": "web",
                "biz": "web_news_col",
                "column": col_id,
                "order": "1",
                "page_index": page,
                "page_size": 20,
                "req_trace": int(time.time() * 1000),
                "fields": "code,showTime,title,summary",
            }
            try:
                res = requests.get(NEWS_API_URL, headers=headers, params=params, timeout=20).json()
                if res.get("code") != "1":
                    break
                rows = res.get("data", {}).get("list", [])
                if not rows:
                    break

                for item in rows:
                    show_time = item.get("showTime")
                    title = item.get("title")
                    summary = item.get("summary")
                    if not show_time or not title:
                        continue

                    item_dt = datetime.strptime(show_time, "%Y-%m-%d %H:%M:%S")
                    if item_dt < cutoff:
                        stop = True
                        break

                    date_key = show_time.split(" ")[0]
                    if title not in seen_titles[date_key]:
                        data_by_date[date_key].append({title: summary})
                        seen_titles[date_key].add(title)

                print(f"[抓取] {col_name} 页 {page}，当前日期数 {len(data_by_date)}")
                page += 1
                time.sleep(0.05)
            except Exception as exc:
                print(f"[抓取] {col_name} 第{page}页失败: {exc}")
                break

    return dict(sorted(data_by_date.items(), reverse=True))


def parse_columns(column_names: Optional[str]) -> Dict[str, str]:
    """解析 --columns 参数。

    支持两种写法：
    - 栏目名：美股导读,美国市场
    - 栏目ID：768,792
    """
    if not column_names:
        return NEWS_COLUMNS

    names = [x.strip() for x in column_names.split(",") if x.strip()]
    result: Dict[str, str] = {}
    invalid: List[str] = []
    id_to_name = {v: k for k, v in NEWS_COLUMNS.items()}

    for token in names:
        if token in NEWS_COLUMNS:
            result[token] = NEWS_COLUMNS[token]
        elif token in id_to_name:
            result[id_to_name[token]] = token
        else:
            invalid.append(token)

    if invalid:
        raise ValueError(f"无效栏目名/ID: {invalid}")

    return result


def detect_latest_db_run(project_root: Path) -> str:
    """自动检测 runs 下最近一个包含 vector_db 的日期目录。"""
    runs_dir = project_root / "runs"
    if not runs_dir.exists():
        raise FileNotFoundError("找不到 runs 目录")

    valid_runs = []
    for sub in runs_dir.iterdir():
        if not sub.is_dir():
            continue
        try:
            datetime.strptime(sub.name, "%Y-%m-%d")
        except ValueError:
            continue
        if (sub / "vector_db").exists():
            valid_runs.append(sub.name)

    if not valid_runs:
        raise FileNotFoundError("runs 下没有可用的 vector_db 目录")

    return sorted(valid_runs)[-1]


def fetch_recent_fund_returns(
    fund_code: str,
    target_date: str,
    recent_days: int,
) -> List[Dict[str, float]]:
    """抓取目标基金截至 target_date 的最近 recent_days 个交易日涨跌幅（%）。"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        ),
        "Referer": f"http://fundf10.eastmoney.com/jjjz_{fund_code}.html",
    }

    params = {
        "fundCode": fund_code,
        "pageIndex": 1,
        "pageSize": max(40, recent_days * 3),
        "startDate": "",
        "endDate": "",
    }

    try:
        res = requests.get(FUND_API_URL, headers=headers, params=params, timeout=20)
        data_json = res.json()
    except Exception as exc:
        raise RuntimeError(f"抓取基金数据失败: {exc}") from exc

    rows = (data_json.get("Data") or {}).get("LSJZList") or []
    if not rows:
        raise RuntimeError(f"基金 {fund_code} 未返回历史净值数据")

    cutoff = parse_date(target_date)
    filtered: List[Tuple[datetime, float]] = []

    for item in rows:
        date_raw = item.get("FSRQ")
        return_raw = item.get("JZZZL")
        if not date_raw or return_raw in (None, ""):
            continue
        try:
            dt = datetime.strptime(date_raw, "%Y-%m-%d")
            if dt > cutoff:
                continue
            filtered.append((dt, float(return_raw)))
        except Exception:
            continue

    if not filtered:
        raise RuntimeError(f"基金 {fund_code} 在 {target_date} 及之前没有可用涨跌幅")

    filtered.sort(key=lambda x: x[0], reverse=True)
    top = filtered[:recent_days]

    # 输出按时间升序，阅读更直观
    return [
        {"date": dt.strftime("%Y-%m-%d"), "return_pct": round(ret, 4)}
        for dt, ret in sorted(top, key=lambda x: x[0])
    ]


def fetch_reference_fund_snapshots(
    fund_refs: List[Dict[str, str]],
    target_date: str,
    recent_days: int,
    target_fund_code: Optional[str] = None,
) -> List[dict]:
    """抓取知识库中各基金的近期表现，供 prompt 作为额外参考。"""
    snapshots: List[dict] = []
    seen = set()

    for fund in fund_refs:
        fund_code = str(fund.get("fund_code", "")).strip()
        if not fund_code or fund_code in seen:
            continue

        fund_name = str(fund.get("fund_name") or get_fund_name(fund_code)).strip()
        seen.add(fund_code)

        try:
            recent_returns = fetch_recent_fund_returns(
                fund_code=fund_code,
                target_date=target_date,
                recent_days=recent_days,
            )
            cumulative_recent = round(sum(float(row["return_pct"]) for row in recent_returns), 4)
            tail_count = min(5, len(recent_returns))
            tail_rows = recent_returns[-tail_count:] if tail_count else []
            tail_summary = ", ".join(
                f"{row['date']}:{float(row['return_pct']):+.4f}%"
                for row in tail_rows
            )
            snapshots.append(
                {
                    "fund_code": fund_code,
                    "fund_name": fund_name,
                    "recent_returns": recent_returns,
                    "recent_count": len(recent_returns),
                    "cumulative_recent": cumulative_recent,
                    "tail_count": tail_count,
                    "tail_summary": tail_summary,
                    "is_target": fund_code == target_fund_code,
                    "error": "",
                }
            )
        except Exception as exc:
            snapshots.append(
                {
                    "fund_code": fund_code,
                    "fund_name": fund_name,
                    "recent_returns": [],
                    "recent_count": 0,
                    "cumulative_recent": None,
                    "tail_count": 0,
                    "tail_summary": "",
                    "is_target": fund_code == target_fund_code,
                    "error": normalize_inline_text(str(exc)),
                }
            )

    return snapshots


def build_prompt_text(
    target_date: str,
    days_window: int,
    selected_columns: Dict[str, str],
    target_fund_code: str,
    fund_recent_returns: List[Dict[str, float]],
    news_items: List[dict],
    retrieval_rows: List[dict],
    target_fund_name: Optional[str] = None,
    reference_fund_rows: Optional[List[dict]] = None,
) -> str:
    """组合最终发给大模型的 Prompt 文本。"""
    recent_news_lines = build_recent_news_lines(news_items)
    target_fund_label = build_fund_label(target_fund_code, target_fund_name)

    fund_recent_lines: List[str] = []
    cumulative_recent = 0.0
    for row in fund_recent_returns:
        pct = float(row["return_pct"])
        cumulative_recent += pct
        fund_recent_lines.append(f"- {row['date']}: {pct:+.4f}%")

    history_parts: List[str] = []
    for i, row in enumerate(retrieval_rows, start=1):
        chunk_suffix = ""
        if int(row.get("chunk_count", 1) or 1) > 1:
            chunk_suffix = f" (分片 {row.get('chunk_index', 1)}/{row.get('chunk_count', 1)})"
        event_fund_lines = build_event_fund_summary_lines(
            row.get("fund_rows", []),
            target_fund_code=target_fund_code,
        )
        history_parts.append(
            "\n".join(
                [
                    f"[历史事件{i}] 相似度: {row['similarity']}",
                    f"日期: {row['date']}{chunk_suffix}",
                    f"事件内基金数: {len(row.get('fund_rows', []))}",
                    "事件内基金表现:",
                    *(event_fund_lines or ["- 无基金数据"]),
                    f"背景摘要: {row['doc_preview']}",
                ]
            )
        )

    reference_fund_lines: List[str] = []
    for row in reference_fund_rows or []:
        reference_label = build_fund_label(
            str(row.get("fund_code", "") or ""),
            row.get("fund_name"),
        )
        if row.get("is_target"):
            reference_label = f"{reference_label} [目标基金]"

        if row.get("error"):
            reference_fund_lines.append(f"- {reference_label}: {row['error']}")
            continue

        recent_count = int(row.get("recent_count", 0) or 0)
        if recent_count <= 0:
            reference_fund_lines.append(f"- {reference_label}: 无基金数据")
            continue

        cumulative_value = float(row.get("cumulative_recent", 0.0) or 0.0)
        tail_count = int(row.get("tail_count", 0) or 0)
        tail_summary = row.get("tail_summary") or "无近期序列"
        reference_fund_lines.append(
            f"- {reference_label}: 近{recent_count}个交易日累计 {cumulative_value:+.4f}% | 最近{tail_count}日 {tail_summary}"
        )

    prompt = f"""
# Role
你是基金量化分析师。请基于最近新闻、历史相似事件和目标基金近期表现，给出未来5个交易日的方向判断与量化预测。

# Input
- 目标日期: {target_date}
- 新闻时间窗口: 最近 {days_window} 天
- 新闻栏目: {", ".join([f"{k}({v})" for k, v in selected_columns.items()])}
- 目标基金: {target_fund_label}
- 目标基金近{len(fund_recent_returns)}个交易日净值涨跌幅（单位%）:
{os.linesep.join(fund_recent_lines) if fund_recent_lines else '- 无基金数据'}
- 目标基金近{len(fund_recent_returns)}个交易日累计涨跌幅（单位%）: {cumulative_recent:+.4f}
- 知识库已选基金近期表现（额外参考，不替代目标基金判断）:
{os.linesep.join(reference_fund_lines) if reference_fund_lines else '- 当前向量库未保存基金清单；重建知识库后可启用多基金参考'}
- 今日/近期新闻:
{os.linesep.join(recent_news_lines) if recent_news_lines else '- 无新闻'}

# RAG Similar Events
{os.linesep.join(history_parts) if history_parts else '无检索结果'}

# Task
请输出以下内容：
1. 总体方向: 看涨 / 看跌 / 震荡
2. 核心逻辑: 150字以内
3. 未来5个交易日涨跌幅预测（T+1 到 T+5，单位%）
4. 5日累计涨跌幅（单位%）
5. 交易对策建议（仓位、风险控制、触发条件）
6. 置信度（0-100%）
""".strip()

    return prompt


def query_related_cases(
    db_path: Path,
    collection_name: str,
    embed_model: str,
    news_text: str,
    n_results: int,
    preview_chars: int = 280,
) -> List[dict]:
    """在 Chroma 中检索与近期新闻最相似的历史事件。"""
    try:
        import chromadb
        from chromadb.utils import embedding_functions
    except Exception as exc:
        raise RuntimeError("未安装 chromadb/sentence-transformers，请先 pip install -r requirements.txt") from exc

    if preview_chars <= 0:
        raise ValueError("preview_chars 必须大于 0")

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    client = chromadb.PersistentClient(path=str(db_path))
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embed_model)
    collection = client.get_collection(name=collection_name, embedding_function=emb_fn)
    event_index, sample_to_event = load_event_case_index(db_path)

    res = collection.query(
        query_texts=[news_text],
        n_results=max(n_results * 4, n_results),
        include=["documents", "metadatas", "distances"],
    )

    rows = []
    seen_events = set()
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        similarity = round(1 - float(dist), 4)
        sample_id = str(meta.get("sample_id", "") or "").strip()
        event_id = str(meta.get("event_id", "") or "").strip()
        if not event_id and sample_id:
            event_id = sample_to_event.get(sample_id, "")
        if not event_id:
            event_id = resolve_event_id_from_row(
                {
                    "date": meta.get("date", ""),
                    "chunk_index": meta.get("chunk_index", 1),
                    "news_context": doc,
                    "sample_id": sample_id,
                }
            )

        if event_id in seen_events:
            continue
        seen_events.add(event_id)

        event_entry = event_index.get(event_id)
        if event_entry is None:
            fund_code = str(meta.get("fund_code", "") or "")
            fund_name = meta.get("fund_name") or get_fund_name(fund_code)
            fund_rows = []
            if fund_code or fund_name:
                fund_rows.append(
                    {
                        "fund_code": fund_code,
                        "fund_name": fund_name,
                        "return_today": meta.get("return_today", ""),
                        "future_5d_trend": meta.get("future_5d_trend", ""),
                        "cumulative_5d": meta.get("cumulative_5d", ""),
                        "close": meta.get("close", ""),
                        "sample_id": sample_id,
                    }
                )
            event_entry = {
                "event_id": event_id,
                "date": meta.get("date", ""),
                "chunk_index": parse_int(meta.get("chunk_index"), default=1),
                "chunk_count": parse_int(meta.get("chunk_count"), default=1),
                "doc_full": doc or "",
                "fund_rows": fund_rows,
            }

        rows.append(
            {
                "similarity": similarity,
                "event_id": event_id,
                "date": event_entry.get("date", meta.get("date", "")),
                "chunk_index": event_entry.get("chunk_index", parse_int(meta.get("chunk_index"), default=1)),
                "chunk_count": event_entry.get("chunk_count", parse_int(meta.get("chunk_count"), default=1)),
                "fund_rows": sort_event_fund_rows(event_entry.get("fund_rows", [])),
                "doc_preview": shorten_text_for_prompt(
                    event_entry.get("doc_full") or doc,
                    max_chars=preview_chars,
                ),
                "doc_full": event_entry.get("doc_full") or doc or "",
            }
        )

        if len(rows) >= n_results:
            break

    return rows

# 以下是主程序入口和参数解析
def parse_args():
    parser = argparse.ArgumentParser(
        description="抓取最近新闻并检索向量库中的历史相似事件，生成可发送给AI的 prompt 文本"
    )
    parser.add_argument("--days-window", type=int, default=3, help="新闻时间窗口（天），默认3")
    parser.add_argument("--target-date", default=None, help="目标新闻日期 YYYY-MM-DD，不传则自动选抓取结果中最新日期")
    parser.add_argument(
        "--columns",
        default=None,
        help="新闻栏目（栏目名或ID，逗号分隔）；不传则使用 config.py 中全部栏目",
    )
    parser.add_argument(
        "--target-fund-code",
        default=DEFAULT_TARGET_FUND_CODE,
        help=f"要预测的目标基金代码，默认 {DEFAULT_TARGET_FUND_CODE}",
    )
    parser.add_argument(
        "--recent-fund-days",
        type=int,
        default=21,
        help="在 prompt 中展示目标基金最近几个交易日净值涨跌幅，默认21",
    )
    parser.add_argument("--db-run-date", default=None, help="向量库所在运行日期 YYYY-MM-DD；不传则自动找最近可用日期")
    parser.add_argument("--output-run-date", default=datetime.now().strftime("%Y-%m-%d"), help="输出 prompt 到 runs/该日期")
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME, help="Chroma 集合名")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Embedding 模型名")
    parser.add_argument("--n-results", type=int, default=7, help="检索返回历史事件数")
    parser.add_argument("--history-preview-chars", type=int, default=280, help="prompt 中每条历史事件背景摘要的最大字符数")
    parser.add_argument("--list-columns", action="store_true", help="仅打印可选新闻栏目并退出")
    parser.add_argument("--list-funds", action="store_true", help="仅打印可选基金代码并退出")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_columns:
        print_available_columns()
        return

    if args.list_funds:
        print_available_funds()
        return

    if args.days_window <= 0:
        raise ValueError("--days-window 必须大于 0")

    if args.recent_fund_days <= 0:
        raise ValueError("--recent-fund-days 必须大于 0")

    root = Path(__file__).resolve().parent
    columns = parse_columns(args.columns)

    recent_news = fetch_recent_news_by_days(args.days_window, columns)
    if not recent_news:
        raise RuntimeError("未抓到最近新闻，无法生成 prompt")

    if args.target_date:
        parse_date(args.target_date)
        target_date = args.target_date
        if target_date not in recent_news:
            raise ValueError(f"目标日期 {target_date} 不在抓取结果中，可选日期: {list(recent_news.keys())[:5]}")
    else:
        target_date = sorted(recent_news.keys())[-1]

    target_news_items = recent_news[target_date]

    query_text_parts = []
    for item in target_news_items:
        for title, summary in item.items():
            query_text_parts.append(f"【{title}】{summary or ''}")
    query_text = "\n".join(query_text_parts)

    recent_fund_returns = fetch_recent_fund_returns(
        fund_code=args.target_fund_code,
        target_date=target_date,
        recent_days=args.recent_fund_days,
    )

    db_run_date = args.db_run_date or detect_latest_db_run(root)
    db_path = root / "runs" / db_run_date / "vector_db"
    if not db_path.exists():
        raise FileNotFoundError(f"向量库目录不存在: {db_path}")

    reference_funds = load_reference_funds_from_run(root, db_run_date)
    reference_fund_rows = fetch_reference_fund_snapshots(
        fund_refs=reference_funds,
        target_date=target_date,
        recent_days=args.recent_fund_days,
        target_fund_code=args.target_fund_code,
    )

    retrieved = query_related_cases(
        db_path=db_path,
        collection_name=args.collection_name,
        embed_model=args.embed_model,
        news_text=query_text,
        n_results=args.n_results,
        preview_chars=args.history_preview_chars,
    )

    prompt_text = build_prompt_text(
        target_date=target_date,
        days_window=args.days_window,
        selected_columns=columns,
        target_fund_code=args.target_fund_code,
        fund_recent_returns=recent_fund_returns,
        news_items=target_news_items,
        retrieval_rows=retrieved,
        target_fund_name=get_fund_name(args.target_fund_code),
        reference_fund_rows=reference_fund_rows,
    )

    out_dir = ensure_dir(root / "runs" / args.output_run_date / "prompt")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prompt_path = out_dir / f"Prompt_recent_news_{target_date}_{timestamp}.txt"
    news_path = out_dir / f"recent_news_{target_date}_{timestamp}.json"
    fund_path = out_dir / f"target_fund_recent_{args.target_fund_code}_{target_date}_{timestamp}.json"

    with prompt_path.open("w", encoding="utf-8") as f:
        f.write(prompt_text)

    with news_path.open("w", encoding="utf-8") as f:
        json.dump(recent_news, f, ensure_ascii=False, indent=2)

    with fund_path.open("w", encoding="utf-8") as f:
        json.dump(recent_fund_returns, f, ensure_ascii=False, indent=2)

    print("=" * 68)
    print("Prompt 生成完成")
    print(f"目标日期: {target_date}")
    print(f"目标基金: {args.target_fund_code}")
    print(f"近{args.recent_fund_days}个交易日基金涨跌条数: {len(recent_fund_returns)}")
    print(f"新闻条数: {len(target_news_items)}")
    print(f"栏目数: {len(columns)}")
    print(f"使用向量库: {db_path}")
    print(f"Prompt 文件: {prompt_path}")
    print(f"新闻快照: {news_path}")
    print(f"基金快照: {fund_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()

# (Content of the file) 
