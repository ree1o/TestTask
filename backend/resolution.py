"""Rebuild derived identities from verified mentions only."""
import hashlib
import re
from difflib import SequenceMatcher

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, selectinload

from .models import Mention, Person, Resolution
from .llm import PROMPT_INJECTION

LETTERS = dict(zip("абвгдежзийклмнопрстуфхцчшщъыьэюяқғңәөүұіһ",
                   "a b v g d e zh z i i k l m n o p r s t u f kh ts ch sh shch _ y _ e yu ya k g n a o u u i h".split()))
REL = {"partner", "business_partners", "coowner", "colleague", "colleagues", "manager",
       "former_supervisor", "consults", "competitors", "same_board", "same_event"}


def latin(value: str) -> str:
    value = value.casefold().replace("ё", "е").replace("ь", "").replace("ъ", "")
    return "".join(LETTERS.get(c, c) for c in value if c.isalpha()).replace("kh", "h")


def tokens(name: str) -> tuple[str, ...]:
    words = re.findall(r"[^\W\d_]+", name.casefold())
    result = []
    for word in words:
        word = re.sub(r"(ов|ев|ин|ич)(?:ым|ом|у|а|е)$", r"\1", word)
        word = re.sub(r"(ск)ого$", r"\1ий", word)
        word = re.sub(r"([ср])ея$", r"\1ей", word)
        result.append(latin(word))
    return tuple(sorted(result))


def compatible(a: str, b: str) -> bool:
    if min(len(a), len(b)) == 1:
        return a[0] == b[0]
    return a == b or min(len(a), len(b)) >= 5 and SequenceMatcher(None, a, b).ratio() >= .8


def matches(left: str, right: str, search: bool = False) -> bool:
    a, b = tokens(left), tokens(right)
    if not search and len(a) > len(b):
        a, b = b, a
    if not a:
        return search and not left.strip()
    if not search and len(a) < 2:
        return False
    if not search and abs(len(a) - len(b)) > 1:
        return False

    def fit(parts, available):
        if not parts:
            return True
        return any((compatible(parts[0], word) or search and word.startswith(parts[0]))
                   and fit(parts[1:], available[:i] + available[i+1:])
                   for i, word in enumerate(available))

    return len(a) <= len(b) <= 5 and fit(a, b)


def organization(value: str) -> str:
    return re.sub("c(?=[aou])", "k", latin(value))


def employer(claim) -> str | None:
    if claim.company and claim.company in claim.quote:
        return claim.company
    if claim.kind == "role":
        match = re.search(r"(?:основал компанию|основатель(?: компании)?) «([^»]+)»|(?:founder of|runs) ([A-Z]\w+)",
                          claim.surface or claim.value, re.I)
        if match:
            return match[1] or match[2]
    return None


def founder_company(m: Mention) -> str | None:
    """Only use a literal, adjacent apposition. Founding conveys no equity."""
    name = re.escape(m.name)
    title = r"основатель(?: компании)?(?: и (?:действующий )?директор)?"
    match = re.search(rf"(?:{name}, {title} «([^»]+)»|{title} «([^»]+)» {name}(?!\w))",
                      m.quote, re.I)
    if match and not re.search(r"\bне основатель", m.quote, re.I):
        return match[1] or match[2]
    return None


def features(m: Mention) -> dict[str, set[str]]:
    data = {key: set() for key in ("отчество", "год", "город", "компания", "роль", "период", "контакт", "работа")}
    for token in tokens(m.name) if len(tokens(m.name)) >= 3 else ():
        if token.endswith(("ovich", "evich", "ovna", "evna", "uly", "kyzy")):
            data["отчество"].add(token)
    quote = "" if PROMPT_INJECTION.search(m.quote) else m.quote
    if quote.count(m.name) == 1 and len(re.findall(r"\b[А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+", quote)) <= 1:
        data["год"].update(re.findall(r"(?:родил[а-я]+ в |born in )(\d{4})\b", quote, re.I))
        data["год"].update(re.findall(r"\b(\d{4}) года рождения", quote))
        data["город"].update(map(latin, re.findall(r"(?:родил[а-я]+ в (?:\d{4} году в )?|born in )([А-ЯЁA-Z][а-яёa-z]+)", quote)))
        data["город"].update(map(latin, re.findall(r"\b\d{4} года рождения в ([А-ЯЁ][а-яё]+)", quote)))
    founder = founder_company(m)
    if founder:
        data["компания"].add(organization(founder))
        data["роль"].add("founder")
        data["работа"].add("founder / " + organization(founder))
    for c in m.claims:
        company = employer(c)
        # An appositive founder affiliation is not the board appointment.
        if founder and company == founder and re.search(
                r"независим\w* директор\w*|independent director", c.value, re.I):
            if company not in m.quote.split(m.name)[0]:
                company = None
        if company and c.kind in ("role", "work", "employment"):
            data["компания"].add(organization(company))
        if c.period and c.period in c.quote:
            data["период"].add(c.period)
        if c.kind == "birth_year":
            data["год"].update(re.findall(r"\b(?:19|20)\d{2}\b", c.value))
        if c.kind == "birth_place":
            data["город"].add(latin(c.value))
        if c.kind == "patronymic":
            data["отчество"].add(latin(c.value))
        if c.kind in REL and c.person:
            data["контакт"].add(c.kind + "/" + latin(c.person))
        if c.kind in ("role", "work", "employment"):
            role = latin(c.value)
            if re.fullmatch(r"покинул[аи]? пост директора", c.value, re.I):
                role = latin("директор")
            source_value = c.surface or c.value
            if re.search(r"генеральный директор|^возглавляет$|^runs ", source_value, re.I):
                role = "chief"
            elif re.search("основа|founder|негізін қалаушы", source_value, re.I):
                role = "founder"
            elif re.search("независим|independent director", source_value, re.I):
                role = "independentdirector"
            data["роль"].add(role)
            if company:
                data["работа"].add(role + " / " + organization(company))
    return data


def evidence(a, b):
    if any(a[k] and b[k] and a[k].isdisjoint(b[k]) for k in ("отчество", "год", "город")):
        return []
    shared = [k for k in a if a[k] & b[k]]
    if "отчество" in shared and any(k in shared for k in ("год", "город", "работа", "контакт")):
        return shared
    if {"год", "город"} <= set(shared):
        return shared
    if "год" in shared and "работа" in shared:
        return shared
    if len(a["работа"] & b["работа"]) >= 2:
        if a["период"] and b["период"] and a["период"].isdisjoint(b["период"]) and len(shared) <= 3:
            return []
        return shared
    return []


def resolve(db: Session) -> None:
    rows = list(db.scalars(select(Mention).options(selectinload(Mention.claims))
                           .order_by(Mention.document_id, Mention.name, Mention.quote)))
    info = {m: features(m) for m in rows}
    seeds = []
    for m in rows:
        words = tokens(m.name)
        if len([w for w in words if len(w) > 1]) >= 2 and evidence(info[m], info[m]):
            seeds.append(m)

    groups = []
    for m in sorted(seeds, key=lambda n: -sum(bool(v) for v in info[n].values())):
        targets = [g for g in groups if all(matches(m.name, n.name) and evidence(info[m], info[n]) for n in g)]
        if len(targets) == 1:
            targets[0].append(m)
        elif not targets:
            groups.append([m])

    db.execute(delete(Resolution))
    db.execute(update(Mention).values(person_id=None))
    db.execute(delete(Person))
    profiles = {}
    for group in groups:
        first = info[group[0]]
        # A single source can seed a provisional person when it contains a birth
        # attribute plus work evidence, or multiple stages of a documented career.
        distinctive = bool(first["год"] and first["город"]
                           or len(first["работа"]) >= 2 and first["компания"]
                           or first["отчество"] and (first["год"] or first["город"] or first["работа"]))
        standalone = distinctive
        if len({m.document.original["text"] for m in group}) < 2 and not (
                standalone or first["отчество"] or first["год"] and first["город"]):
            continue
        anchor = min(group, key=lambda n: (tokens(n.name), n.name, n.document_id))
        group.remove(anchor)
        group.insert(0, anchor)
        common = {k: set.intersection(*(info[n][k] for n in group)) for k in info[anchor]}
        keys = ("отчество", "год", "город", "работа", "контакт")
        # Prefer the common professional signature to incidental extra biographical details.
        if common["работа"]:
            keys = ("работа", "отчество")
        signature = [tokens(anchor.name), [(k, sorted(common[k])) for k in keys if common[k]]]
        pid = int(hashlib.sha256(repr(signature).encode()).hexdigest()[:13], 16)
        if pid in profiles:
            pid = int(hashlib.sha256(repr([signature, anchor.document_id, anchor.quote]).encode()).hexdigest()[:13], 16)
        db.add(Person(id=pid, name=anchor.name))
        profiles[pid] = group
    db.flush()
    for m in rows:
        candidates = []
        strong = []
        for pid, group in profiles.items():
            anchor = group[0]
            if not any(matches(m.name, n.name) for n in group):
                continue
            reasons = [evidence(info[m], info[n]) if matches(m.name, n.name) else [] for n in group]
            if all(reasons):
                strong.append(pid)
            signs = sorted(info[anchor]["компания"] | info[anchor]["роль"])
            common_keys = set(reasons[0]).intersection(*reasons)
            explanation = ", ".join(sorted(common_keys - {"работа"}))
            candidates.append(dict(id=pid, name=anchor.name, signs=signs,
                                   reason=explanation or "Только имя или конфликт признаков"))
        m.person_id = strong[0] if len(strong) == 1 else None
        why = "Несколько кандидатов" if strong else "Недостаточно доказательств"
        if m.person_id:
            why = next(c["reason"] for c in candidates if c["id"] == m.person_id)
        confidence = "unresolved"
        if m.person_id:
            if len({n.document.original["text"] for n in profiles[m.person_id]}) == 1:
                confidence = "provisional"
                why = "Одно самостоятельное свидетельство: " + why
            else:
                confidence = "high"
        db.add(Resolution(mention_id=m.id, explanation=dict(reason=why, candidates=candidates,
                          confidence=confidence)))
    db.commit()
