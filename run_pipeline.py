# Run the main pipeline
import argparse
import hashlib
import json
import os
import shutil
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests

from config import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBED_MODEL,
    DEFAULT_TARGET_FUND_CODE,
    FUND_CODES,
    NEWS_COLUMNS,
)


FUND_API_URL = "http://api.fund.eastmoney.com/f10/lsjz"
NEWS_API_URL = "https://np-listapi.eastmoney.com/comm/web/getNewsByColumns"
RAG_MAX_CONTEXT_CHARS = 500
RAG_SEGMENT_OVERLAP_CHARS = 50
FUND_NAME_BY_CODE = {code: name for name, code in FUND_CODES.items()}


# -----------------------------
# Utilities
# -----------------------------

def ensure_dir(path: Path) -> Path:
    """确保目录存在，并返回该目录路径。

    输入:
    - path: 目标目录的 `Path` 对象。

    输出:
    - Path: 已确认存在的目录路径对象。

    第一性原理:
    - 后续所有步骤都会把数据写入磁盘。
    - 在“写数据”之前，必须先保证“存放数据的容器”存在。
    - 这个函数不处理业务内容，只负责把文件系统层面的容器准备好。
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def date_for_folder(run_date: str) -> str:
    """把标准日期字符串转换成更适合文件命名的格式。

    输入:
    - run_date: 形如 `YYYY-MM-DD` 的日期字符串。

    输出:
    - str: 把 `-` 替换成 `.` 后的日期字符串，例如 `2024.06.01`。

    第一性原理:
    - 同一个“日期”在程序里可能承担不同角色。
    - 当它用于运算或校验时，保留标准格式更好；当它用于文件名时，项目作者希望采用另一种更醒目的写法。
    - 这个函数的作用就是把“同一个含义的日期”映射成“适合文件命名的表现形式”。
    """
    return run_date.replace("-", ".")


def standard_date(run_date: str) -> str:
    """校验日期字符串是否符合标准格式。

    输入:
    - run_date: 待校验的日期字符串，预期格式为 `YYYY-MM-DD`。

    输出:
    - str: 如果格式合法，原样返回输入字符串。

    第一性原理:
    - 日期是整个流水线的主索引之一，既决定输出目录，也决定数据归档位置。
    - 如果入口日期格式不稳定，后续路径拼接、文件命名和数据对齐都会出错。
    - 这个函数的作用是把“可能有问题的输入”拦在最前面。
    """
    datetime.strptime(run_date, "%Y-%m-%d")
    return run_date


def load_json_lines(file_path: Path) -> List[dict]:
    """读取 JSON Lines 文件，并还原成 Python 字典列表。

    输入:
    - file_path: JSONL 文件路径；文件中每一行都应该是一个完整的 JSON 对象。

    输出:
    - List[dict]: 由每一行解析得到的字典列表。

    第一性原理:
    - 磁盘上的 JSONL 是“文本形式的数据记录”。
    - 程序真正能处理的是“内存里的对象”，这里具体就是 `list[dict]`。
    - 这个函数负责把“逐行存储的文本记录”还原成“程序可直接遍历和加工的对象集合”。
    """
    rows: List[dict] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_fund_codes(fund_codes: Optional[Union[str, List[str]]]) -> List[str]:
    """把单个/多个基金代码输入规整为去重后的合法列表。"""
    if fund_codes is None:
        return list(FUND_CODES.values())

    if isinstance(fund_codes, str):
        raw_codes = [code.strip() for code in fund_codes.split(",") if code.strip()]
    else:
        raw_codes = [str(code).strip() for code in fund_codes if str(code).strip()]

    if not raw_codes:
        raise ValueError("至少需要选择一只基金")

    invalid = [code for code in raw_codes if code not in FUND_NAME_BY_CODE]
    if invalid:
        raise ValueError(f"未知基金代码: {invalid}")

    deduped: List[str] = []
    seen = set()
    for code in raw_codes:
        if code not in seen:
            deduped.append(code)
            seen.add(code)
    return deduped


def build_selected_fund_manifest(fund_codes: List[str]) -> List[dict]:
    """把基金代码列表展开为带名称的清单。"""
    return [
        {
            "fund_code": code,
            "fund_name": FUND_NAME_BY_CODE.get(code, code),
        }
        for code in fund_codes
    ]


def split_news_item_text(
    title: str,
    summary: Optional[str],
    max_chars: int = RAG_MAX_CONTEXT_CHARS,
    overlap_chars: int = RAG_SEGMENT_OVERLAP_CHARS,
) -> List[str]:
    """把单条新闻整理为一个或多个可入库文本片段。

    输入:
    - title: 新闻标题。
    - summary: 新闻摘要；允许为 `None`。
    - max_chars: 单个文本片段允许的最大字符数。
    - overlap_chars: 同一条超长新闻分片时的重叠字符数。

    输出:
    - List[str]: 由标题和摘要组成的一个或多个文本片段；每个片段都会保留标题前缀。

    第一性原理:
    - 向量检索依赖文本嵌入，但嵌入模型对超长文本的处理能力有限。
    - 一条新闻如果过长，直接整条送入模型会造成后半段信息被截断。
    - 这个函数先把“单条新闻”拆成较短的语义片段，同时保留标题，让每个片段仍然知道自己属于哪条新闻。
    """
    prefix = f"【{title}】"
    body = summary or ""

    if len(prefix) + len(body) <= max_chars:
        return [prefix + body]

    available = max(max_chars - len(prefix), 1)
    effective_overlap = min(overlap_chars, max(available - 1, 0))

    if not body:
        return [prefix[:max_chars]]

    parts: List[str] = []
    start = 0
    while start < len(body):
        end = min(start + available, len(body))
        parts.append(prefix + body[start:end])
        if end >= len(body):
            break
        start = end - effective_overlap if effective_overlap else end

    return parts


def chunk_news_segments(
    segments: List[str],
    max_chars: int = RAG_MAX_CONTEXT_CHARS,
) -> List[str]:
    """把多条新闻片段组合成若干个不超过长度上限的上下文块。

    输入:
    - segments: 已经按新闻粒度整理好的文本片段列表。
    - max_chars: 每个上下文块允许的最大字符数。

    输出:
    - List[str]: 可直接作为 `News_Context` 的文本块列表。

    第一性原理:
    - RAG 的最小单位不一定等于“一天所有新闻一次性拼完”。
    - 如果某个交易日累计新闻过长，需要进一步拆成多个上下文块，才能让每个块都落在更合理的长度范围内。
    - 这个函数负责把“很多小新闻片段”重新装箱，组合成多个适合入库的大块。
    """
    if not segments:
        return []

    chunks: List[str] = []
    current_segments: List[str] = []
    current_len = 0

    for segment in segments:
        projected_len = current_len + len(segment) + (1 if current_segments else 0)
        if current_segments and projected_len > max_chars:
            chunks.append("\n".join(current_segments).strip())
            current_segments = [segment]
            current_len = len(segment)
        else:
            current_segments.append(segment)
            current_len = projected_len

    if current_segments:
        chunks.append("\n".join(current_segments).strip())

    return chunks


def build_event_id(trade_date: str, chunk_index: int, chunk_text: str) -> str:
    """为同一历史新闻窗口生成跨基金共享的事件ID。"""
    normalized_text = " ".join((chunk_text or "").split())
    digest = hashlib.sha1(normalized_text.encode("utf-8")).hexdigest()[:12] if normalized_text else "no_context"
    return f"{trade_date}__event_{chunk_index:03d}_{digest}"


# -----------------------------
# Step 1: Fund crawl
# -----------------------------
def get_fund_history_data(fund_code: str) -> Optional[pd.DataFrame]:
    """抓取单只基金的全部历史净值，并整理成标准表格。

    输入:
    - fund_code: 基金代码字符串，例如 `518800`。

    输出:
    - Optional[pd.DataFrame]:
      抓取成功时返回一个 `DataFrame`，字段包含日期、单位净值、累计净值、日增长率等；
      抓取失败或接口无数据时返回 `None`。

    第一性原理:
    - 原始基金数据来自远程 API，天然是分页的、字段名偏接口化的 JSON。
    - 后续处理步骤不关心“它来自第几页”，只关心“有没有一张干净的时间序列表”。
    - 这个函数的作用就是把“远程分页原始记录”收集起来，再标准化成“本地可计算的表格对象”。
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        ),
        "Referer": f"http://fundf10.eastmoney.com/jjjz_{fund_code}.html",
    }

    page_size = 40
    params = {
        "fundCode": fund_code,
        "pageIndex": 1,
        "pageSize": page_size,
        "startDate": "",
        "endDate": "",
    }

    try:
        first = requests.get(FUND_API_URL, headers=headers, params=params, timeout=20)
        first_json = first.json()
        if not first_json or first_json.get("Data") is None:
            print(f"[基金] {fund_code} 初始化失败: API返回为空")
            return None
    except Exception as exc:
        print(f"[基金] {fund_code} 初始化失败: {exc}")
        return None

    total_count = int(first_json.get("TotalCount", 0))
    total_pages = (total_count + page_size - 1) // page_size if total_count else 0

    all_rows: List[dict] = []
    for page in range(1, total_pages + 1):
        params["pageIndex"] = page
        try:
            res = requests.get(FUND_API_URL, headers=headers, params=params, timeout=20)
            data_json = res.json()
            data = data_json.get("Data") or {}
            rows = data.get("LSJZList") or []
            all_rows.extend(rows)
            if page % 20 == 0 or page == total_pages:
                print(f"[基金] {fund_code} 抓取页 {page}/{total_pages}")
            time.sleep(0.05)
        except Exception as exc:
            print(f"[基金] {fund_code} 第{page}页失败: {exc}")

    if not all_rows:
        print(f"[基金] {fund_code} 未抓到数据")
        return None

    df = pd.DataFrame(all_rows)
    cols_map = {
        "FSRQ": "日期",
        "DWJZ": "单位净值",
        "LJJZ": "累计净值",
        "JZZZL": "日增长率",
        "SGZT": "申购状态",
        "SHZT": "赎回状态",
    }

    existing_cols = [c for c in cols_map if c in df.columns]
    df = df[existing_cols].rename(columns=cols_map)

    df["日期"] = pd.to_datetime(df["日期"])
    for col in ["单位净值", "累计净值", "日增长率"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.sort_values(by="日期", ascending=False, inplace=True)
    return df


def crawl_funds(run_root: Path, run_date: str, fund_codes: Optional[List[str]] = None) -> Path:
    """抓取配置中的所有基金历史数据，并保存为原始文件。

    输入:
    - run_root: 当前运行日期对应的根目录。
    - run_date: 标准日期字符串，用于参与文件命名。

    输出:
    - Path: 原始基金数据目录 `fund_raw` 的路径。

    第一性原理:
    - 在进入清洗和建模前，必须先把外部数据落盘，形成可复用的原始快照。
    - 这个函数不做标签计算，只做两件事：遍历基金列表、把每只基金的原始表格保存下来。
    - 这样后续步骤即使失败，也可以基于已经保存的原始数据重跑。
    """
    out_dir = ensure_dir(run_root / "fund_raw")
    date_tag = date_for_folder(run_date)

    selected_fund_codes = resolve_fund_codes(fund_codes) if fund_codes is not None else list(FUND_CODES.values())

    for fund_code in selected_fund_codes:
        df = get_fund_history_data(fund_code)
        if df is None:
            continue
        out_file = out_dir / f"{fund_code}_history_data_{date_tag}.xlsx"
        df.to_excel(out_file, index=False)
        print(f"[基金] 已保存: {out_file}")

    return out_dir


# -----------------------------
# Step 2: Fund process
# -----------------------------
def build_processed_fund_frame(raw_file: Path, fund_code: str) -> pd.DataFrame:
    """把单只基金原始净值数据转换成带未来5日标签的结构化表。"""
    if not raw_file.exists():
        raise FileNotFoundError(f"未找到基金原始文件: {raw_file}")

    df = pd.read_excel(raw_file)
    required_cols = ["日期", "单位净值", "日增长率"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"基金原始文件缺少字段: {missing}")

    df = df[required_cols].copy()
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values(by="日期", ascending=True).reset_index(drop=True)

    df["Date"] = df["日期"].dt.strftime("%Y-%m-%d")
    df["Close"] = pd.to_numeric(df["单位净值"], errors="coerce")
    df["Return_Today"] = pd.to_numeric(df["日增长率"], errors="coerce")

    future_trends: List[Optional[List[float]]] = []
    cumulative_returns: List[Optional[float]] = []
    for i in range(len(df)):
        if i + 5 < len(df):
            trend_slice = df["日增长率"].iloc[i + 1 : i + 6].tolist()
            future_trends.append(trend_slice)
            cumulative_returns.append(float(np.sum(trend_slice)))
        else:
            future_trends.append(None)
            cumulative_returns.append(None)

    df["Future_5d_Trend"] = future_trends
    df["Cumulative_5d"] = cumulative_returns

    df_final = df.dropna(subset=["Future_5d_Trend"]).copy()
    df_final["Future_5d_Trend"] = df_final["Future_5d_Trend"].apply(
        lambda x: json.dumps([round(float(i), 4) for i in x], ensure_ascii=False)
    )
    df_final["Fund_Code"] = fund_code
    df_final["Fund_Name"] = FUND_NAME_BY_CODE.get(fund_code, fund_code)

    return df_final[
        ["Fund_Name", "Fund_Code", "Date", "Close", "Return_Today", "Future_5d_Trend", "Cumulative_5d"]
    ]


def process_fund(run_root: Path, run_date: str, fund_codes: Union[str, List[str]]) -> Tuple[Path, Path]:
    """把目标基金或多只基金原始净值数据加工成后续 RAG 可用的标签数据。

    输入:
    - run_root: 当前运行日期对应的根目录。
    - run_date: 标准日期字符串，用于定位原始基金文件。
    - fund_codes: 需要生成监督标签的基金代码；支持单只或多只基金。

    输出:
    - Tuple[Path, Path]:
      依次返回处理后 Excel 文件路径和 JSONL 文件路径。

    第一性原理:
    - 原始净值表只是“历史事实”，还不是模型可直接检索和参考的标签。
    - 这个函数把“某一天的基金状态”转换成“这一天之后 5 个交易日会怎样”的监督信息。
    - 核心动作是把时间序列切成很多条样本：
      每一天作为一个样本起点，取未来 5 个交易日的涨跌幅，形成 `Future_5d_Trend` 和 `Cumulative_5d`。
    - 多基金模式下，每只基金都会独立生成自己的时间序列标签，再统一写入同一份结果表。
    """
    date_tag = date_for_folder(run_date)
    selected_fund_codes = resolve_fund_codes(fund_codes)
    out_dir = ensure_dir(run_root / "fund_processed")
    frames: List[pd.DataFrame] = []

    for fund_code in selected_fund_codes:
        raw_file = run_root / "fund_raw" / f"{fund_code}_history_data_{date_tag}.xlsx"
        frames.append(build_processed_fund_frame(raw_file, fund_code))

    df_final = pd.concat(frames, ignore_index=True)
    df_final = df_final.sort_values(by=["Fund_Code", "Date"], ascending=[True, True]).reset_index(drop=True)

    out_xlsx = out_dir / "fund_processed_data.xlsx"
    out_json = out_dir / "fund_processed_data.json"
    selected_funds_path = out_dir / "selected_funds.json"

    df_final.to_excel(out_xlsx, index=False)
    df_final.to_json(out_json, orient="records", lines=True, force_ascii=False)
    with selected_funds_path.open("w", encoding="utf-8") as f:
        json.dump(build_selected_fund_manifest(selected_fund_codes), f, ensure_ascii=False, indent=2)

    print(f"[基金处理] 已保存: {out_xlsx}")
    print(f"[基金处理] 已保存: {out_json}")
    print(f"[基金处理] 已保存: {selected_funds_path}")
    return out_xlsx, out_json


# -----------------------------
# Step 3: News crawl
# -----------------------------
def get_news_by_column(column_id: str) -> Optional[Dict[str, str]]:
    """抓取单个新闻栏目的全部新闻列表。

    输入:
    - column_id: 东方财富新闻栏目 ID，例如 `768`。

    输出:
    - Optional[Dict[str, str]]:
      成功时返回一个字典，键为 `show_time : title`，值为新闻摘要；
      失败时返回 `None`。

    第一性原理:
    - 新闻接口返回的是分页 JSON 列表，单条记录里分散着时间、标题、摘要等字段。
    - 后续步骤先不需要完整网页对象，只需要一个最小可复用的“原始新闻快照”。
    - 这个函数的作用是把“分页接口记录”压缩成“时间标题 -> 摘要”的映射，便于后续按日期再次重组。
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        ),
        "Referer": "https://stock.eastmoney.com/",
    }

    page_size = 20
    params = {
        "client": "web",
        "biz": "web_news_col",
        "column": column_id,
        "order": "1",
        "page_index": 1,
        "page_size": page_size,
        "req_trace": int(time.time() * 1000),
        "fields": "code,showTime,title,mediaName,summary,image,url,uniqueUrl,Np_dst",
    }

    try:
        first = requests.get(NEWS_API_URL, headers=headers, params=params, timeout=20)
        first_json = first.json()
        if first_json.get("code") != "1" or "data" not in first_json:
            return None
        total_hits = int(first_json["data"].get("totle_hits", 0))
    except Exception as exc:
        print(f"[新闻] 栏目 {column_id} 初始化失败: {exc}")
        return None

    total_pages = (total_hits + page_size - 1) // page_size if total_hits else 0
    out: Dict[str, str] = {}

    for page in range(1, total_pages + 1):
        params["page_index"] = page
        params["req_trace"] = int(time.time() * 1000)
        try:
            res = requests.get(NEWS_API_URL, headers=headers, params=params, timeout=20)
            data_json = res.json()
            current_list = data_json.get("data", {}).get("list", [])
            for item in current_list:
                title = item.get("title")
                summary = item.get("summary")
                show_time = item.get("showTime")
                if title and show_time:
                    out[f"{show_time} : {title}"] = summary
            if page % 20 == 0 or page == total_pages:
                print(f"[新闻] 栏目 {column_id} 抓取页 {page}/{total_pages}")
            time.sleep(0.05)
        except Exception as exc:
            print(f"[新闻] 栏目 {column_id} 第{page}页失败: {exc}")

    return out


def crawl_news(run_root: Path, run_date: str) -> Path:
    """抓取配置中的所有新闻栏目，并把每个栏目保存成原始 JSON 文件。

    输入:
    - run_root: 当前运行日期对应的根目录。
    - run_date: 标准日期字符串，用于文件命名。

    输出:
    - Path: 原始新闻目录 `news_raw` 的路径。

    第一性原理:
    - 新闻和基金一样，进入任何处理前都应先保留原始快照。
    - 这个函数的职责不是聚合新闻，而是按栏目把原始抓取结果完整落盘。
    - 这样做能把“采集层”和“处理层”拆开，便于排查接口问题或重复利用原始数据。
    """
    out_dir = ensure_dir(run_root / "news_raw")

    for column_name, col_id in NEWS_COLUMNS.items():
        data = get_news_by_column(col_id)
        if not data:
            print(f"[新闻] 栏目 {column_name} 无数据")
            continue
        out_file = out_dir / f"{column_name}_news_{run_date}.json"
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        print(f"[新闻] 已保存: {out_file}")

    return out_dir


# -----------------------------
# Step 4: News process
# -----------------------------
def process_news(run_root: Path) -> Tuple[Path, Path, Path]:
    """把按栏目保存的原始新闻，重新整理成按日期聚合的数据集。

    输入:
    - run_root: 当前运行日期对应的根目录。

    输出:
    - Tuple[Path, Path, Path]:
      依次返回处理后 Excel、JSONL 和按日期汇总 JSON 的文件路径。

    第一性原理:
    - 原始新闻文件的组织方式是“一个栏目一个文件”。
    - 但后续 RAG 需要的组织方式是“某一天发生了哪些新闻”。
    - 这个函数的作用就是改变数据视角：
      从“按栏目存”变成“按日期存”，并对同一天重复标题做去重。
    - 得到的结果是一份以日期为核心索引的新闻数据集。
    """
    raw_dir = run_root / "news_raw"
    if not raw_dir.exists():
        raise FileNotFoundError(f"未找到新闻原始目录: {raw_dir}")

    out_dir = ensure_dir(run_root / "news_processed")

    news_data_by_date: Dict[str, List[dict]] = defaultdict(list)

    for file in raw_dir.glob("*.json"):
        with file.open("r", encoding="utf-8") as f:
            news_dict = json.load(f)

        for key, summary in news_dict.items():
            if " : " not in key:
                continue
            date_key = key.split(" ")[0]
            title = key.split(" : ", 1)[1]

            existed_titles = {list(item.keys())[0] for item in news_data_by_date[date_key]}
            if title in existed_titles:
                continue

            news_data_by_date[date_key].append({title: summary})

    rows = [[d, content] for d, content in news_data_by_date.items()]
    df_news = pd.DataFrame(rows, columns=["Date", "News_Content"]).sort_values(by="Date", ascending=True)

    out_xlsx = out_dir / "news_data.xlsx"
    out_jsonl = out_dir / "news_data.json"
    out_dict_json = out_dir / "all_news_data.json"

    df_news.to_excel(out_xlsx, index=False)
    df_news.to_json(out_jsonl, orient="records", lines=True, force_ascii=False)

    sorted_dict = dict(sorted(news_data_by_date.items(), key=lambda x: x[0], reverse=True))
    with out_dict_json.open("w", encoding="utf-8") as f:
        json.dump(sorted_dict, f, ensure_ascii=False, indent=4)

    print(f"[新闻处理] 已保存: {out_xlsx}")
    print(f"[新闻处理] 已保存: {out_jsonl}")
    print(f"[新闻处理] 已保存: {out_dict_json}")

    return out_xlsx, out_jsonl, out_dict_json


# -----------------------------
# Step 5: Build RAG dataset
# -----------------------------
def merge_rag_dataset(run_root: Path) -> Tuple[Path, Path]:
    """把新闻上下文和基金标签按时间对齐，构造成最终 RAG 样本。

    输入:
    - run_root: 当前运行日期对应的根目录。

    输出:
    - Tuple[Path, Path]:
      依次返回最终 RAG 数据集的 Excel 和 JSONL 文件路径。

    第一性原理:
    - 单独的新闻数据只能说明“发生了什么”，单独的基金标签只能说明“结果怎样”。
    - 真正可用于检索和类比的样本，必须把“背景”和“结果”绑定到同一条记录里。
    - 这个函数做的就是时间对齐：
      把基金交易日之间积累的新闻拼成 `News_Context`，再附上该交易日对应的收益标签。
    - 如果同一个交易日对应的新闻上下文太长，就继续切成多个分片；这些分片共享同一个交易日标签，但会拥有不同的分片编号。
    - 最终每一条样本都回答一个问题：
      “在这段新闻背景下，这只基金随后表现如何？”
    - 多基金模式下，同一个新闻窗口会形成共享的 `Event_ID`，
      不同基金只是在该事件下附加各自走势标签。
    """
    news_json_path = run_root / "news_processed" / "news_data.json"
    fund_json_path = run_root / "fund_processed" / "fund_processed_data.json"

    if not news_json_path.exists():
        raise FileNotFoundError(f"未找到新闻处理文件: {news_json_path}")
    if not fund_json_path.exists():
        raise FileNotFoundError(f"未找到基金处理文件: {fund_json_path}")

    news_raw = load_json_lines(news_json_path)
    fund_raw = load_json_lines(fund_json_path)

    processed_news: List[dict] = []
    for entry in news_raw:
        date = entry["Date"]
        content_list = entry["News_Content"]
        daily_segments: List[str] = []
        for item in content_list:
            for title, summary in item.items():
                daily_segments.extend(split_news_item_text(title=title, summary=summary))
        processed_news.append({"Date": pd.to_datetime(date), "News_Segments": daily_segments})

    df_news = pd.DataFrame(processed_news).drop_duplicates("Date").set_index("Date")

    df_fund = pd.DataFrame(fund_raw)
    if df_fund.empty:
        raise ValueError("基金处理结果为空，无法合并 RAG 数据")

    if "Fund_Code" not in df_fund.columns:
        df_fund["Fund_Code"] = DEFAULT_TARGET_FUND_CODE
    if "Fund_Name" not in df_fund.columns:
        df_fund["Fund_Name"] = df_fund["Fund_Code"].map(lambda code: FUND_NAME_BY_CODE.get(code, code))

    df_fund["Date"] = pd.to_datetime(df_fund["Date"])
    df_fund = df_fund.sort_values(by=["Fund_Code", "Date"], ascending=[True, True])

    merged_data: List[dict] = []

    for fund_code, fund_group in df_fund.groupby("Fund_Code", sort=False):
        fund_name = str(fund_group["Fund_Name"].iloc[0])
        fund_group = fund_group.set_index("Date")
        all_dates = pd.date_range(
            start=min(df_news.index.min(), fund_group.index.min()),
            end=max(df_news.index.max(), fund_group.index.max()),
        )

        news_buffer_segments: List[str] = []
        for current_date in all_dates:
            today_segments = df_news.loc[current_date, "News_Segments"] if current_date in df_news.index else []
            if isinstance(today_segments, list) and today_segments:
                news_buffer_segments.extend(today_segments)

            if current_date in fund_group.index:
                fund_info = fund_group.loc[current_date]
                if isinstance(fund_info, pd.DataFrame):
                    fund_info = fund_info.iloc[0]

                context_chunks = chunk_news_segments(news_buffer_segments)
                if not context_chunks:
                    context_chunks = ["无重大市场新闻"]

                trade_date = current_date.strftime("%Y-%m-%d")
                chunk_count = len(context_chunks)

                for chunk_index, chunk_text in enumerate(context_chunks, start=1):
                    event_id = build_event_id(trade_date, chunk_index, chunk_text)
                    sample_prefix = f"{fund_code}__{trade_date}"
                    sample_id = (
                        sample_prefix
                        if chunk_count == 1
                        else f"{sample_prefix}__chunk_{chunk_index:03d}"
                    )
                    merged_data.append(
                        {
                            "Event_ID": event_id,
                            "Sample_ID": sample_id,
                            "Fund_Name": fund_name,
                            "Fund_Code": fund_code,
                            "Date": trade_date,
                            "Chunk_Index": chunk_index,
                            "Chunk_Count": chunk_count,
                            "News_Context": chunk_text,
                            "Return_Today": float(fund_info["Return_Today"]),
                            "Close": float(fund_info["Close"]),
                            "Future_5d_Trend": fund_info["Future_5d_Trend"],
                            "Cumulative_5d": float(fund_info["Cumulative_5d"]),
                        }
                    )

                news_buffer_segments = []

    df_final = pd.DataFrame(merged_data)
    if not df_final.empty:
        df_final = df_final.sort_values(by=["Date", "Chunk_Index", "Fund_Code"], ascending=[True, True, True]).reset_index(drop=True)
        df_final = df_final[
            [
                "Event_ID",
                "Sample_ID",
                "Fund_Name",
                "Fund_Code",
                "Date",
                "Chunk_Index",
                "Chunk_Count",
                "News_Context",
                "Return_Today",
                "Close",
                "Future_5d_Trend",
                "Cumulative_5d",
            ]
        ]

    out_dir = ensure_dir(run_root / "rag_dataset")
    out_xlsx = out_dir / "rag_final_dataset.xlsx"
    out_jsonl = out_dir / "rag_final_dataset.json"

    df_final.to_excel(out_xlsx, index=False)
    df_final.to_json(out_jsonl, orient="records", lines=True, force_ascii=False)

    print(f"[RAG数据] 已保存: {out_xlsx}")
    print(f"[RAG数据] 已保存: {out_jsonl}")
    return out_xlsx, out_jsonl


# -----------------------------
# Step 6: Build vector DB (Chroma)
# -----------------------------
def build_vector_db(
    run_root: Path,
    reset_db: bool,
    embed_model: str = DEFAULT_EMBED_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Path:
    """把最终 RAG 数据集写入 Chroma，构建可检索的向量库。

    输入:
    - run_root: 当前运行日期对应的根目录。
    - reset_db: 是否在构建前删除已有向量库。
    - embed_model: 用于文本嵌入的模型名。
    - collection_name: Chroma 集合名称。

    输出:
    - Path: 构建完成后的向量库目录路径。

    第一性原理:
    - 检索系统不能直接拿长文本做逐字匹配，它需要把文本变成向量表示。
    - 这个函数先从 RAG 数据集中抽出三样东西：
      `documents` 负责存语义文本，`metadatas` 负责存事件信息，`ids` 负责唯一标识。
    - 在多基金模式下，向量库以“历史事件”为最小检索单元：
      同一个 `Event_ID` 只入库一份新闻文本，不同基金的走势保留在 RAG 数据集中，供检索命中后再展开。
    - 然后把这些对象交给 Chroma，让嵌入模型把文本转换为向量并持久化。
    - 结果是：后续你可以用“新的新闻文本”去检索“语义上相似的历史样本”。
    """
    try:
        import chromadb
        from chromadb.utils import embedding_functions
    except Exception as exc:
        raise RuntimeError(
            "未安装 chromadb 或 sentence-transformers。请先执行: pip install -r requirements.txt"
        ) from exc

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    data_file = run_root / "rag_dataset" / "rag_final_dataset.json"
    if not data_file.exists():
        raise FileNotFoundError(f"未找到RAG数据集文件: {data_file}")

    db_path = run_root / "vector_db"
    if reset_db and db_path.exists():
        shutil.rmtree(db_path)

    client = chromadb.PersistentClient(path=str(db_path))
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embed_model)
    collection = client.get_or_create_collection(name=collection_name, embedding_function=emb_fn)

    event_documents: Dict[str, str] = {}
    event_metadatas: Dict[str, dict] = {}
    event_fund_codes: Dict[str, set] = defaultdict(set)

    with data_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            event_id = str(row.get("Event_ID") or "").strip() or build_event_id(
                str(row.get("Date") or ""),
                int(row.get("Chunk_Index", 1) or 1),
                str(row.get("News_Context") or ""),
            )
            chunk_index = int(row.get("Chunk_Index", 1))
            chunk_count = int(row.get("Chunk_Count", 1))
            fund_code = str(row.get("Fund_Code", "") or "")
            event_fund_codes[event_id].add(fund_code)

            if event_id not in event_documents:
                event_documents[event_id] = row["News_Context"]
                event_metadatas[event_id] = {
                    "event_id": event_id,
                    "date": row["Date"],
                    "chunk_index": chunk_index,
                    "chunk_count": chunk_count,
                    "fund_count": 0,
                }

    documents: List[str] = []
    metadatas: List[dict] = []
    ids: List[str] = []

    for event_id, document in event_documents.items():
        metadata = dict(event_metadatas[event_id])
        metadata["fund_count"] = len(event_fund_codes.get(event_id, set()))
        documents.append(document)
        metadatas.append(metadata)
        ids.append(event_id)

    batch = 200
    for i in range(0, len(documents), batch):
        j = min(i + batch, len(documents))
        collection.add(
            documents=documents[i:j],
            metadatas=metadatas[i:j],
            ids=ids[i:j],
        )

    print(f"[向量库] 已构建: {db_path}")
    print(f"[向量库] 集合: {collection_name}, 向量数: {len(documents)}")
    return db_path


# -----------------------------
# Pipeline
# -----------------------------
def parse_args():
    """解析命令行参数，形成流水线运行配置。

    输入:
    - 无显式参数；输入来自命令行，例如 `--run-date`、`--steps`、`--target-fund-code`。

    输出:
    - argparse.Namespace: 各项命令行参数组成的配置对象。

    第一性原理:
    - 流水线本身是一套固定步骤，但每次运行的日期、执行范围、目标基金可能不同。
    - 程序需要先把“人输入的文本参数”整理成“机器可读取的结构化配置”。
    - 这个函数就是整个 CLI 入口的配置解释器。
    """
    parser = argparse.ArgumentParser(description="基金+新闻+RAG 一体化流水线")
    parser.add_argument(
        "--run-date",
        default=datetime.now().strftime("%Y-%m-%d"),
        help="执行日期，格式 YYYY-MM-DD，默认今天",
    )
    parser.add_argument(
        "--steps",
        default="all",
        help=(
            "执行步骤，逗号分隔。可选: fund_crawl,fund_process,news_crawl,news_process,rag_merge,vector_db 或 all"
        ),
    )
    parser.add_argument(
        "--target-fund-code",
        default=DEFAULT_TARGET_FUND_CODE,
        help="用于RAG标签生成的目标基金代码",
    )
    parser.add_argument(
        "--fund-codes",
        default=None,
        help="参与建库的基金代码，逗号分隔；不传则沿用单基金模式",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="构建向量库前先删除旧库",
    )
    return parser.parse_args()

def resolve_steps(steps_arg: str) -> List[str]:
    """把用户指定的步骤字符串解析成合法且有序的步骤列表。

    输入:
    - steps_arg: 用户输入的步骤字符串，例如 `all` 或 `fund_crawl,news_crawl`。

    输出:
    - List[str]: 经过校验并按流水线标准顺序排列的步骤列表。

    第一性原理:
    - 用户输入的步骤顺序不一定可靠，甚至可能带有非法名称。
    - 但流水线执行顺序必须稳定，否则后面的步骤会找不到前面的产物。
    - 这个函数的作用是把“自由输入”约束成“系统认可的标准执行计划”。
    """
    ordered_steps = [
        "fund_crawl",
        "fund_process",
        "news_crawl",
        "news_process",
        "rag_merge",
        "vector_db",
    ]
    if steps_arg.strip().lower() == "all":
        return ordered_steps

    req = [s.strip() for s in steps_arg.split(",") if s.strip()]
    invalid = [s for s in req if s not in ordered_steps]
    if invalid:
        raise ValueError(f"非法步骤: {invalid}")

    return [s for s in ordered_steps if s in req]


def run_pipeline() -> None:
    """执行完整或部分基金新闻 RAG 流水线。

    输入:
    - 无显式函数参数；实际输入来自命令行解析结果和配置文件。

    输出:
    - None: 主要副作用是创建目录、写出文件、构建向量库并打印日志。

    第一性原理:
    - 单个函数只能解决一个局部问题，但项目目标是把“抓取 -> 处理 -> 对齐 -> 建库”连成一条完整链路。
    - 这个函数充当总调度器：先确定运行配置，再按依赖顺序调用各步骤函数。
    - 它不深入处理每一份数据，而是负责确保整个系统以正确顺序流动起来。
    """
    args = parse_args()
    run_date = standard_date(args.run_date)

    project_root = Path(__file__).resolve().parent
    run_root = ensure_dir(project_root / "runs" / run_date)

    print("=" * 70)
    print("集成流水线开始")
    print(f"运行日期: {run_date}")
    print(f"输出目录: {run_root}")
    print("=" * 70)

    steps = resolve_steps(args.steps)
    crawl_fund_codes = resolve_fund_codes(args.fund_codes) if args.fund_codes else None
    process_fund_codes = (
        resolve_fund_codes(args.fund_codes)
        if args.fund_codes
        else resolve_fund_codes([args.target_fund_code])
    )

    if "fund_crawl" in steps:
        crawl_funds(run_root, run_date, fund_codes=crawl_fund_codes)

    if "fund_process" in steps:
        process_fund(run_root, run_date, process_fund_codes)

    if "news_crawl" in steps:
        crawl_news(run_root, run_date)

    if "news_process" in steps:
        process_news(run_root)

    if "rag_merge" in steps:
        merge_rag_dataset(run_root)

    if "vector_db" in steps:
        build_vector_db(run_root, reset_db=args.reset_db)

    print("=" * 70)
    print("集成流水线完成")
    print(f"运行产物目录: {run_root}")
    print("=" * 70)


if __name__ == "__main__":
    run_pipeline()

# (Content of the file) 
