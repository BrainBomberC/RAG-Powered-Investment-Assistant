# Configuration settings
"""Configuration for the integrated fund-news-RAG project."""

FUND_CODES = {
    "国泰黄金ETF联接C (004253)": "004253",
    "国泰黄金ETF联接A (000218)": "000218",
    "国泰黄金ETF (518800)": "518800",
    "国泰纳斯达克100指数 (160213)": "160213",
    "华安纳斯达克100ETF联接(QDII)C (014978)": "014978",
    "博时标普500ETF联接C (006075)": "006075",
    "摩根日本精选股票(QDII)C (019449)": "019449",
    "华安三菱日联日经225ETF发起式联接(QDII)A": "014977"
}

NEWS_COLUMNS = {
    "美股导读": "768",
    "股市直播": "406",
    "美国市场": "792",
    "全球导读": "790",
    "黄金导读": "767",
    "报刊头条": "395",
    "外汇导读": "764",
    "期货导读": "765",
    "港股导读": "797",
    "财经导读": "344",
    "经济时评": "371",
    "宏观研究": "352",
    "国际经济": "351",
    "国内经济": "350",
    "产经资讯": "355",
    "商业资讯": "670",
    "纵深调查": "363",
}

DEFAULT_TARGET_FUND_CODE = "004253"
DEFAULT_EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_COLLECTION_NAME = "fund_market_history"

# (Content of the file) 
