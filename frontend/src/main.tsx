import React, { useEffect, useState } from "react"
import { createRoot } from "react-dom/client"
import "./style.css"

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

type Person = {id:number, name:string, signs:string[], reason?:string}
type Origin = {id:string, title:string, source:string, published_at:string|null, url:string}
type Fact = {
  kind:string, value:string, surface?:string|null, person:string|null, company:string|null, period:string|null, document_id:string,
  url:string, source:string, published_at:string|null, reliability:string, reasons:string[],
  actuality:string, quote:string, event_year:number|null, independent_sources:string[]
}
type Evidence = Origin & {document_id:string, quote:string, reason:string, confidence:string,
  extraction?:{model:string}|null}
type Profile = {name:string, mentions:Evidence[], facts:Fact[], relations:Fact[],
  conflicts:{reason:string, versions:Fact[], potential?:boolean}[]}
type Pending = {id:number, name:string, normalized_name?:string|null, quote:string, source:string, document_id:string,
  reason:string, candidates:Person[]}
type RecordCard = {name:string, normalized_name?:string, quote:string, publication:Origin, claims:Fact[]}
type Corpus = {total:number, done:number, partial:number, failed:number}
const labels:Record<string,string> = {
  confirmed:"Подтверждено", probable:"Вероятно", unverified:"Не проверено", disputed:"Спорно",
  current:"Актуально", historical:"История", unknown:"Актуальность неизвестна",
  role:"Должность", ownership:"Доля", work:"Работа", employment:"Трудовая история",
  education:"Образование", biography:"Биография", birth_year:"Год рождения", birth_place:"Место рождения",
  patronymic:"Отчество", qualification:"Квалификация", activity:"Деятельность", achievement:"Достижение",
  event:"Событие", colleague:"Коллега", colleagues:"Коллеги", coowner:"Совладелец", partner:"Партнёр",
  business_partners:"Деловые партнёры", manager:"Руководитель", former_supervisor:"Бывший руководитель",
  consults:"Консультирует", competitors:"Конкуренты", same_board:"Совет директоров", same_event:"Общее мероприятие"
}
const dateOf = (iso:string|null) => iso ? iso.split("-").reverse().join(".") : "Без даты"

function Source({doc}:{doc:Origin}) {
  return <footer>
    {/^https?:\/\//i.test(doc.url) ? <a href={doc.url} target="_blank" rel="noreferrer">{doc.title}</a> : doc.title}
    <small>{doc.source} · {dateOf(doc.published_at)} · {doc.id}</small>
  </footer>
}

function FactRow({fact,docs,open=false}:{fact:Fact,docs:Origin[],open?:boolean}) {
  const doc = docs.find(d=>d.id===fact.document_id)
  return <details className="fact" open={open}>
    <summary>
      <div><small>{labels[fact.kind]}{fact.company && " · " + fact.company}</small>
        <strong>{fact.value}</strong>
        {fact.surface && fact.surface !== fact.value && <small>Формулировка в источнике: {fact.surface}</small>}
        {fact.person && <small>С участием: {fact.person}</small>}
        {(fact.period || fact.event_year) && <small>{fact.period || "Год события · " + fact.event_year}</small>}
      </div>
      <span className={"rating " + fact.reliability}>{labels[fact.reliability]}</span>
    </summary>
    <div className="proof">
      <p>{fact.reasons.join(". ")}</p>
      <blockquote>{fact.quote}</blockquote>
      {doc && <Source doc={doc}/>}
    </div>
  </details>
}

function ProfileView({id}:{id:number}) {
  const {data, error} = useApi<Profile>("/persons/"+id)
  const [tab,setTab] = useState("Сведения")
  if (!data) return <p role="status">{error || "Загрузка карточки…"}</p>
  const docs = data.mentions.map(m=>({...m,id:m.document_id}))
  const groups = ["current","historical","unknown"]
  const companies = Array.from(new Map(data.relations.map(c=>c.company).filter((c): c is string=>Boolean(c))
    .map(c=>[c.toLocaleLowerCase("ru").replace(/[«»\"']/g, "").trim(),c])).values())
  const bio = data.facts.filter(f=>f.kind==="biography" || f.kind==="education")
  const professional = data.facts.filter(f=>!bio.includes(f))
  return <article>
    <header><div className="avatar">{data.name.split(" ").slice(0,2).map(n=>n[0]).join("")}</div>
      <div><h2>{data.name}</h2>
        <small>{data.mentions.some(m=>m.confidence==="provisional") ? "Предварительная привязка" : "Несколько свидетельств"} · Упоминания: {docs.length}</small>
      </div>
    </header>
    <div className="tabs">{["Сведения","Связи","Расхождения","Источники"].map((t,i)=>
      <button key={t} aria-pressed={tab===t} onClick={()=>setTab(t)}>{t}
        {i===2 && data.conflicts.length>0 && <b>{data.conflicts.length}</b>}</button>)}</div>
    {tab==="Сведения" && <>
      {bio.length>0 && <><h3>Биография и образование</h3>{bio.map((f,i)=><FactRow key={i} fact={f} docs={docs}/>)}</>}
      {companies.length>0 && <><h3>Компании</h3><div className="companies">{companies.map(c=>
        <button key={c} onClick={()=>setTab("Связи")}>{c}</button>)}</div></>}
      {professional.length>0 && <h3>Профессиональная деятельность</h3>}
      {groups.map(g=>{
        const facts=professional.filter(f=>f.actuality===g)
        return facts.length>0 && <section key={g}><h4>{labels[g]}</h4>
          {facts.map((f,i)=><FactRow key={i} fact={f} docs={docs}/>)}</section>
      })}
      {!data.facts.length && <p>В привязанных публикациях нет проверенных утверждений.</p>}
    </>}
    {tab==="Связи" && <>
      <h3>Организации и люди</h3>
      {!data.relations.length && <p>Связи пока не подтверждены цитатами.</p>}
      {data.relations.map((f,i)=><FactRow key={i} fact={f} docs={docs}/>)}
    </>}
    {tab==="Расхождения" && <>
      {!data.conflicts.length && <p>В привязанных публикациях расхождений не найдено.</p>}
      {data.conflicts.map((c,i)=><section key={i}><h3>{c.potential ? "Требует проверки" : "Противоречие"}</h3>
        <p>{c.reason}</p><div className="versions">{c.versions.map((f,j)=>
          <FactRow key={j} fact={f} docs={docs} open/>)}</div></section>)}
    </>}
    {tab==="Источники" && docs.map((d,i)=><section key={i}>
      <Source doc={d}/><blockquote>{d.quote}</blockquote><small>Основание привязки · {d.reason}</small>
      {d.extraction && <small>Извлечение · {d.extraction.model}</small>}
    </section>)}
  </article>
}

function Unresolved({item}:{item:Pending}) {
  const {data,error}=useApi<RecordCard>("/mentions/"+item.id)
  if (!data) return <p role="status">{error || "Загрузка упоминания…"}</p>
  return <article><h2>{item.name}</h2>
    {data.normalized_name && <p>Форма в ответе модели · {data.normalized_name}</p>}
    <p>{item.reason}</p><blockquote>{item.quote}</blockquote><Source doc={data.publication}/>
    <h3>Возможные совпадения</h3>
    {!item.candidates.length && <p>Подходящих карточек пока нет.</p>}
    {item.candidates.map(c=><section key={c.id}><strong>{c.name}</strong>
      <small>{c.signs.join(" · ")}</small>{c.reason}</section>)}
    {data.claims.length>0 && <h3>Утверждения в публикации</h3>}
    {data.claims.map((c,i)=><FactRow key={i} fact={c} docs={[data.publication]}/>)}
  </article>
}

function App() {
  const [name,setName]=useState("")
  const [selected,select]=useState<number>()
  const [pending,setPending]=useState(false)
  const corpus=useApi<Corpus>("/corpus")
  const query="?name="+encodeURIComponent(name.trim())
  const people=useApi<Person[]>("/persons"+query)
  const mentions=useApi<Pending[]>("/mentions/unresolved"+query)
  const {data,error}=pending ? mentions : people
  const current=data?.find(row=>row.id===selected) || data?.[0]
  const stats=corpus.data
  return <main>
    <div className="mast"><strong><i aria-hidden="true">¶</i> Указатель публикаций</strong>
      <small>{stats ? `Публикаций: ${stats.total}  ·  Полностью: ${stats.done}  ·  Частично: ${stats.partial}  ·  Ошибок: ${stats.failed}` : corpus.error || "Загрузка корпуса…"}</small>
    </div>
    <h1>Поиск людей</h1>
    <div className="search"><span aria-hidden="true">⌕</span>
      <input type="search" aria-label="Имя или фамилия" placeholder="Введите имя или фамилию" value={name}
        onChange={e=>{setName(e.target.value);select(undefined)}}/></div>
    <div className="switch">{["Люди","Неопределённые упоминания"].map((title,i)=>
      <button key={title} aria-pressed={pending===Boolean(i)} onClick={()=>{setPending(Boolean(i));select(undefined)}}>
        {title} <b>{(i?mentions:people).data?.length ?? "…"}</b></button>)}</div>
    {error ? <p role="alert">{error}</p> : !data ? <p role="status">Идёт поиск…</p> :
      !current ? <p role="status">{name ? "Совпадений нет. Попробуйте часть фамилии." : "Здесь пока нет записей."}</p> :
      <div className="reader">
        <nav aria-label="Результаты поиска">{data.map(row=><button key={row.id}
          aria-pressed={current.id===row.id} onClick={()=>select(row.id)}>
          <strong>{row.name}</strong>
          {"signs" in row ? <span>{row.signs.slice(0,2).join(" · ")}</span> :
            <><small>{row.document_id} · {row.source}</small><span>{row.quote}</span></>}
        </button>)}</nav>
        {"quote" in current ? <Unresolved item={current}/> : <ProfileView id={current.id} key={current.id}/>}
      </div>}
  </main>
}

createRoot(document.getElementById("root")!).render(<App />)
