import React, { useEffect, useState } from "react"
import { createRoot } from "react-dom/client"
import "./style.css"

type Mention = { id: number, name: string, source: string, quote: string }
const kinds = {
  role: "Должность", ownership: "Владение", work: "Работа", education: "Образование",
  event: "Событие", colleague: "Коллега", coowner: "Совладелец", partner: "Партнёр", manager: "Руководитель"
}
type Card = {
  name: string
  quote: string
  publication: {id: string, title: string, url: string, source: string, published_at: string | null}
  claims: Array<{
    id: number, kind: keyof typeof kinds, value: string,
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
      <details><summary>Цитата из {pub.id}</summary><blockquote>{c.quote}</blockquote></details>
    </section>)}
  </article>
}

function App() {
  const [name, setName] = useState("")
  const [selected, select] = useState<number>()
  const {data, error} = useApi<Mention[]>("/mentions/unresolved?name=" + encodeURIComponent(name))
  const current = data?.find(m => m.id === selected) || data?.[0]
  return <main>
    <header><h1>Указатель публикаций</h1>
      <p>Каждая запись относится к одной публикации. Личность и достоверность сведений ещё проверяются.</p>
    </header>
    <div className="reader">
      <aside>
        <input type="search" aria-label="Поиск по имени" placeholder="Имя или фамилия"
          value={name} onChange={e => setName(e.target.value)} />
        {!data && <p role="status">{error || "Загрузка…"}</p>}
        {data?.length === 0 && <p>{name ? "Совпадений нет. Попробуйте часть фамилии." : "Упоминаний пока нет. Загрузите публикации через API."}</p>}
        <nav>{data?.map(m => <button key={m.id} aria-pressed={current?.id === m.id}
          onClick={() => select(m.id)}>{m.name}<small>{m.source}</small>
          <span>{m.quote}</span></button>)}</nav>
      </aside>
      {current && <Details id={current.id} />}
    </div>
  </main>
}

createRoot(document.getElementById("root")!).render(<App />)
