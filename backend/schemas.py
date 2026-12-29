from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, field_validator

Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Publication(Record):
    id: Text
    title: Text
    source: Text
    url: HttpUrl
    text: Text
    author: str | None = None
    published_at: date | None = None

    @field_validator("published_at", mode="before")
    @classmethod
    def parse_date(cls, value: str | None) -> date | None:
        if value is None or value == "":
            return None
        if not isinstance(value, str):
            raise ValueError("Expected date string")
        return date.fromisoformat(value)


class Assertion(Record):
    kind: Literal["role", "ownership", "work", "employment", "education", "event",
                  "birth_year", "birth_place", "patronymic", "qualification", "activity", "achievement",
                  "colleague", "colleagues", "coowner", "partner", "business_partners", "manager",
                  "former_supervisor", "consults", "competitors", "same_board", "same_event"]
    value: Text
    surface: Text | None = None
    person: Text | None = None
    company: Text | None = None
    period: Text | None = None
    quote: Text


class Entry(Record):
    name: Text
    quote: Text
    claims: list[Assertion]


class Extraction(Record):
    mentions: list[Entry]


class Stats(BaseModel):
    partial: int = 0
    rejected_claims: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[dict] = Field(default_factory=list)


class Checked(Extraction):
    issues: list[dict] = Field(default_factory=list)
