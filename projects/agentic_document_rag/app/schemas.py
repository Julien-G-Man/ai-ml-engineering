from pydantic import BaseModel, Field

class AgentResponse(BaseModel):
    content: str
    

class StockQuoteResponse(BaseModel):
    symbol: str = Field(description="Stock ticker symbol")
    price: str | None = Field(default=None, description="Latest stock price")
    change: str | None = Field(default=None, description="Price change")
    change_percent: str | None = Field(
        default=None,
        description="Percentage price change",
    )
    latest_trading_day: str | None = Field(
        default=None,
        description="Latest trading date",
    )