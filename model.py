from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Operator(str, Enum):
    eq = "="
    ne = "!="
    gt = ">"
    gte = ">="
    lt = "<"
    lte = "<="


class NumericFilter(BaseModel):
    operator: Operator
    value: int


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card_type: str | None = None
    atk: NumericFilter | None = None
    def_: NumericFilter | None = Field(None, alias="def")
    level: NumericFilter | None = None
    race: str | None = None
    attribute: str | None = None
    archetype: str | None = None
    has_effect: int | None = None


class SearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    in_scope: bool = True
    out_of_scope_reply: str | None = None
    filters: SearchFilters
    fts: str | None = None
    semantic: str | None = None


class SelectedCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card_id: int
    rationale: str


class CardAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    selected_cards: list[SelectedCard]
    evaluation: str
