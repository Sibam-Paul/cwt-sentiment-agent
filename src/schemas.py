from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class SocialPost(BaseModel):
    post_id: str
    exchange: Literal["HKEX", "KRX"]
    ticker: str
    source: str
    created_utc: datetime
    text: str
    likes: int = 0
    reposts: int = 0
    views: int = 0
    author_followers: int = 0
    url: str = ""


class NewsArticle(BaseModel):
    article_id: str
    exchange: Literal["HKEX", "KRX"]
    ticker: str
    title: str
    published_utc: datetime
    snippet: str
    url: str
    source_domain: str = ""


class PostSentiment(BaseModel):
    post_id: str
    is_relevant_financial: bool = Field(description="False for spam, ads, or unrelated chatter")
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    direction: Literal["bullish", "bearish", "neutral"]
    conviction: float = Field(ge=0.0, le=1.0)
    stated_position: Literal["long", "short", "watching", "exited", "none"]
    sarcasm_detected: bool
    mentioned_price_targets: list[float] = Field(default_factory=list)


class BatchPostSentiment(BaseModel):
    items: list[PostSentiment]


class NewsSentiment(BaseModel):
    article_id: str
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    catalyst_type: Literal["earnings", "macro", "analyst", "product", "regulatory", "rumor", "other"]
    summary: str


class BatchNewsSentiment(BaseModel):
    items: list[NewsSentiment]


class TechnicalSnapshot(BaseModel):
    ticker: str
    current_price: float
    as_of_utc: datetime
    rsi_14: float
    atr_14: float
    atr_pct: float
    vwap_10d: float
    poc_price: float
    support_levels: list[float]
    resistance_levels: list[float]