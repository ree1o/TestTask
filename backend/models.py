from sqlalchemy import JSON, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(primary_key=True)
    original: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str]
    error: Mapped[str | None]
    cache_key: Mapped[str | None]


class Person(Base):
    __tablename__ = "persons"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]


class Mention(Base):
    __tablename__ = "mentions"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    document: Mapped[Document] = relationship()
    person_id: Mapped[int | None] = mapped_column(ForeignKey("persons.id"))
    name: Mapped[str]
    quote: Mapped[str]
    claims: Mapped[list["Claim"]] = relationship()


class Claim(Base):
    __tablename__ = "claims"
    id: Mapped[int] = mapped_column(primary_key=True)
    mention_id: Mapped[int] = mapped_column(ForeignKey("mentions.id"), index=True)
    kind: Mapped[str]
    value: Mapped[str]
    surface: Mapped[str | None]
    person: Mapped[str | None]
    company: Mapped[str | None]
    period: Mapped[str | None]
    quote: Mapped[str]


class Resolution(Base):
    __tablename__ = "resolutions"
    mention_id: Mapped[int] = mapped_column(ForeignKey("mentions.id"), primary_key=True)
    explanation: Mapped[dict] = mapped_column(JSON)
