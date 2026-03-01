import argparse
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


def build_prompt_text(
    target_date: str,
    days_window: int,
    selected_columns: Dict[str, str],
    target_fund_code: str,
    fund_recent_returns: List[Dict[str, float]],
    news_items: List[dict],
    retrieval_rows: List[dict],
) -> str:
    """组合最终发给大模型的 Prompt 文本。"""
    recent_news_lines = build_recent_news_lines(news_items)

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
        history_parts.append(
            "\n".join(
                [
                    f"[历史案例{i}] 相似度: {row['similarity']}",
                    f"日期: {row['date']}{chunk_suffix}",
                    f"当日涨跌: {row['return_today']}%",
                    f"后续5日趋势: {row['future_5d_trend']}",
                    f"5日累计: {row['cumulative_5d']}%",
                    f"背景摘要: {row['doc_preview']}",
                ]
            )
        )

    prompt = f"""
# Role
你是基金量化分析师。请基于最近新闻、历史相似案例和目标基金近期表现，给出未来5个交易日的方向判断与量化预测。

# Input
- 目标日期: {target_date}
- 新闻时间窗口: 最近 {days_window} 天
- 新闻栏目: {", ".join([f"{k}({v})" for k, v in selected_columns.items()])}
- 目标基金代码: {target_fund_code}
- 目标基金近{len(fund_recent_returns)}个交易日净值涨跌幅（单位%）:
{os.linesep.join(fund_recent_lines) if fund_recent_lines else '- 无基金数据'}
- 目标基金近{len(fund_recent_returns)}个交易日累计涨跌幅（单位%）: {cumulative_recent:+.4f}
- 今日/近期新闻:
{os.linesep.join(recent_news_lines) if recent_news_lines else '- 无新闻'}

# RAG Similar Cases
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
    """在 Chroma 中检索与近期新闻最相似的历史案例。"""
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

    res = collection.query(
        query_texts=[news_text],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    rows = []
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        similarity = round(1 - float(dist), 4)
        rows.append(
            {
                "similarity": similarity,
                "date": meta.get("date", ""),
                "sample_id": meta.get("sample_id", meta.get("date", "")),
                "chunk_index": meta.get("chunk_index", 1),
                "chunk_count": meta.get("chunk_count", 1),
                "return_today": meta.get("return_today", ""),
                "future_5d_trend": meta.get("future_5d_trend", ""),
                "cumulative_5d": meta.get("cumulative_5d", ""),
                "doc_preview": shorten_text_for_prompt(doc, max_chars=preview_chars),
                "doc_full": normalize_inline_text(doc),
            }
        )

    return rows

# 以下是主程序入口和参数解析
def parse_args():
    parser = argparse.ArgumentParser(
        description="抓取最近新闻并检索向量库，生成可发送给AI的 prompt 文本"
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
    parser.add_argument("--n-results", type=int, default=7, help="检索返回案例数")
    parser.add_argument("--history-preview-chars", type=int, default=280, help="prompt 中每条历史案例背景摘要的最大字符数")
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
