import React, { useEffect, useState } from "react"
import { createRoot } from "react-dom/client"
import "./style.css"

type Mention = { id: number, name: string, source: string, quote: string, reason: string, candidates: Person[] }
const kinds = {
  role: "Должность", ownership: "Владение", work: "Работа", education: "Образование",
  event: "Событие", colleague: "Коллега", coowner: "Совладелец", partner: "Партнёр", manager: "Руководитель"
}
type Card = {
  name: string
  quote: string
  publication: {id: string, title: string, url: string, source: string, published_at: string | null}
  claims: Array<{
    published_at: string | null, event_year: number | null, reliability: string, reasons: string[], actuality: string, document_id: string, url: string, id: number, kind: keyof typeof kinds, value: string,
    company: string | null, period: string | null, quote: string
  }>
}

function useApi<T>(path: string): { data?: T, error?: string } {
  const [response, setResponse] = useState<{path: string, data?: T, error?: string}>()
  useEffect(() => {
    const controller = new AbortController()
    fetch("/api" + path, {signal: controller.signal})
      .then(res => {
        if (!res.ok) throw Error()
        return res.json()
      })
      .then(data => setResponse({path, data}))
      .catch(() => {
        if (!controller.signal.aborted)
          setResponse({path, error: "Не удалось получить данные. Проверьте API и обновите страницу."})
      })
    return () => controller.abort()
  }, [path])
  return response?.path === path ? response : {}
}

function Details({id}: {id: number}) {
  const {data, error} = useApi<Card>("/mentions/" + id)
  if (!data) return <p role="status">{error || "Загрузка цитат…"}</p>
  const pub = data.publication
  return <article>
    <h2>{data.name}</h2>
    <a href={pub.url} target="_blank" rel="noreferrer">{pub.title}</a>
    <small>{pub.source} · {pub.published_at || "Дата неизвестна"} · {pub.id}</small>
    <blockquote>{data.quote}</blockquote>
    <h3>Утверждения публикации</h3>
    {!data.claims.length && <p>Деловых сведений не найдено.</p>}
    {data.claims.map(c => <section key={c.id}>
      <strong>{kinds[c.kind]}</strong>
      <div>{[c.value, c.company, c.period].filter(Boolean).join(" · ")}</div>
      <Rating claim={c} /><details><summary>Цитата из {pub.id}</summary><blockquote>{c.quote}</blockquote></details>
    </section>)}
  </article>
}

type Person = { id: number, name: string, signs: string[], reason?: string }
type Profile = {
  conflicts: Array<{reason: string, versions: Card["claims"]}>
  name: string
  mentions: Array<{ extraction?: {provider: string, model: string, prompt: string} | null, document_id: string, quote: string, reason: string, url: string, title: string }>
  facts: Card["claims"]
  relations: Card["claims"]
}

const labels: Record<string, string> = {
  confirmed: "Подтверждено", probable: "Вероятно", unverified: "Без подтверждения",
  disputed: "Оспаривается", historical: "В прошлом", current: "Действует", unknown: "Актуальность неизвестна"
}

function Rating({claim}: {claim: Card["claims"][number]}) {
  return <details><summary>{labels[claim.reliability]} · {labels[claim.actuality]}</summary>
    {claim.reasons.join(". ")}
    <small>Публикация · {claim.published_at || "Дата неизвестна"}</small>
    {claim.event_year && <small>Событие · {claim.event_year}</small>}
    {claim.period && <small>Период · {claim.period}</small>}</details>
}

function ProfileView({id}: {id: number}) {
  const {data, error} = useApi<Profile>("/persons/" + id)
  if (!data) return <p>{error || "Загрузка…"}</p>
  return <article><h2>{data.name}</h2>
    {data.mentions.map((m, i) => <section key={i}>
      <a href={m.url} target="_blank" rel="noreferrer">{m.document_id} · {m.title}</a>
      <small>Основание привязки — {m.reason}</small>
      {m.extraction && <small>{m.extraction.provider} · {m.extraction.model} · {m.extraction.prompt}</small>}
      <blockquote>{m.quote}</blockquote>
    </section>)}
    {data.conflicts.map((pair, index) => <section key={index}>
      <h3>{pair.reason}</h3>
      {pair.versions.map((v,j) => <div key={j}><a href={v.url}>{v.document_id}</a> · {v.value}
        <blockquote>{v.quote}</blockquote><Rating claim={v}/></div>)}
    </section>)}
    <h3>Сведения из публикаций</h3>
    {data.facts.map((c,i) => <section key={i}>{kinds[c.kind]} · {c.value}
      <Rating claim={c} /><details><summary>{c.document_id}</summary>{c.quote}</details></section>)}
    <h3>Связи</h3>
    {data.relations.map((c,i) => <section key={i}>
      {[kinds[c.kind], c.company, c.value, c.period].filter(Boolean).join(" · ")}
      <Rating claim={c} /><small><a href={c.url}>{c.document_id}</a></small><blockquote>{c.quote}</blockquote>
    </section>)}
  </article>
}

function App() {
  const [name, setName] = useState("")
  const [selected, select] = useState<number>()
  const [pending, setPending] = useState(false)
  const path = pending ? "/mentions/unresolved" : "/persons"
  const {data, error} = useApi<Array<Person & Mention>>(path + "?name=" + encodeURIComponent(name))
  const current = data?.find(m => m.id === selected) || data?.[0]
  return <main>
    <header><h1>Люди в публикациях</h1>
      <button aria-pressed={!pending} onClick={() => {setPending(false); select(undefined)}}>Люди</button>
      <button aria-pressed={pending} onClick={() => {setPending(true); select(undefined)}}>Неопределённые упоминания</button>
    </header>
    <div className="reader">
      <aside>
        <input type="search" aria-label="Поиск по имени" placeholder="Имя или фамилия"
          value={name} onChange={e => setName(e.target.value)} />
        {!data && <p role="status">{error || "Загрузка…"}</p>}
        {data?.length === 0 && <p>Совпадений нет</p>}
        <nav>{data?.map(m => <button key={m.id} aria-pressed={current?.id === m.id}
          onClick={() => select(m.id)}>{m.name}<small>{pending ? m.source : m.signs.join(" · ")}</small>
          {pending && <span>{m.quote}</span>}</button>)}</nav>
      </aside>
      {current && (pending ? <div><p>{current.reason}</p>
        {current.candidates.map(c => <p key={c.id}>{c.name} · {c.signs.join(", ")} · {c.reason}</p>)}
        <Details id={current.id} /></div> : <ProfileView id={current.id} />)}
    </div>
  </main>
}

createRoot(document.getElementById("root")!).render(<App />)
