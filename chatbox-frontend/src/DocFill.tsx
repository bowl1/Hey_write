import React, { useEffect, useMemo, useRef, useState } from "react";
import { apiFetch } from "./supabase";
import type { Account } from "./Auth";
import {
  Activity, Alert, Badge, Button, Cell, Evidence, Example, ExportBox, Intro, LawBox, Page, PhotoCrop, PreviewDialog, ResultHead, SavedList, Sheet, Source,
  StartGrid, TopBar, UploadForm, Workspace, type Tone,
} from "./docfill-style";

const MAX_SILENCE_MS = 100_000;

const BASE_URL = process.env.NODE_ENV === "development" ? process.env.REACT_APP_API_URL || "http://localhost:8000" : "/api";
const FILE_TYPES = ".jpg,.jpeg,.png,.heic,.webp,.pdf,.docx,.xlsx,.eml,.txt";
const PHOTO = /\.(jpe?g|png|heic|webp)$/i;

type Slot = { id: string; label: string; column: string; group: string; group_label: string; ref: string };
type Citation = {
  source_id: string; document_id: string; box?: number[] | null; document: string; kind: "file" | "web"; location: string; quote: string; text: string;
  url: string | null; official: boolean; retrieved_on: string | null; repealed_on: string | null;
};
type Option = { value: string; citations: Citation[]; calculation?: string; status?: Tone };
type Answer = {
  slot_id: string; kind: string; status: Tone; value: string; suggestion: string; note: string; problem: string;
  calculation: string; citations: Citation[]; alternatives: Option[];
  depends_on?: string; // the disputed blank that this one is worked out from; its alternatives have the same order
};
type Law = { name: string; url: string; sections: string[]; reason: string; citations: Citation[] };
type Sample = { id: string; title: string; description: string; template: string; files: string[] };
type LawChoice = { laws: Law[]; problem: string };
type SavedForm = { id: string; name: string; updated_at: string };
/** What is kept of a form. The source files are not saved, only the quotes in the answers. */
type Result = {
  slots: Slot[]; answers: Record<string, Answer>; failed: Record<string, string>; edits: Record<string, string>;
  law: LawChoice | null; sampleId?: string;
};
type Props = {
  user?: Account | null; signingIn?: boolean; onSignIn?: () => void; onSignOut?: () => void; accountError?: string;
};
type Request = { sampleId?: string; template?: File; files?: File[] };

const LABELS: Record<Tone, string> = {
  verified: "Verified", analysis: "AI analysis", unofficial: "Unofficial source", conflict: "Sources disagree",
  unverified: "Not verified", missing: "Not found", not_applicable: "Not needed", confirmed: "Confirmed by you",
  pending: "Working…",
};
const NEEDS_USER: Tone[] = ["conflict", "unverified", "missing"];

/** Mark the quoted words inside the source text, ignoring spacing and quote style. */
export function highlight(text: string, quote: string): React.ReactNode {
  const pattern = quote.trim().split(/\s+/).map(word =>
    word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/['’‘]/g, "['’‘]").replace(/["“”]/g, "[\"“”]")).join("\\s+");
  const match = pattern ? new RegExp(pattern, "i").exec(text) : null;
  if (!match) return text;
  const end = match.index + match[0].length;
  return <>{text.slice(0, match.index)}<mark>{text.slice(match.index, end)}</mark>{text.slice(end)}</>;
}

async function readError(response: Response): Promise<string> {
  try {
    const { detail } = await response.json();
    if (typeof detail === "string") return detail;
  } catch { /* not JSON */ }
  return "The service is unavailable. Please try again.";
}

const messageOf = (problem: unknown) =>
  problem instanceof Error ? problem.message : "Something went wrong. Please try again.";

function requestBody(request: Request): FormData {
  const body = new FormData();
  if (request.sampleId) body.append("sample_id", request.sampleId);
  if (request.template) body.append("template", request.template);
  return body;
}

/** Position of a slot inside its table: "t:0:3:2" for Word, "x:0:B9" for Excel. */
function rowOf(slot: Slot): string {
  const parts = slot.ref.split(":");
  return parts[0] === "t" ? parts[2] : parts[2].replace(/\D/g, "");
}

/** The part of a photo that holds the quoted line, with the line outlined. */
function PhotoProof({ url, box, name }: { url: string; box: number[]; name: string }) {
  const [broken, setBroken] = useState(false);
  const corners = box.slice(0, 8);
  const [width, height] = box.slice(8);
  const ys = corners.filter((_, i) => i % 2);
  const shown = Math.min(height, width * 0.6);
  const top = Math.max(0, Math.min(height - shown, (Math.min(...ys) + Math.max(...ys) - shown) / 2));
  if (broken) return null; // some browsers cannot show HEIC photos
  return <PhotoCrop href={url} target="_blank" rel="noopener noreferrer" aria-label={`Open ${name}`}
    style={{ aspectRatio: `${width} / ${shown}` }}>
    <img src={url} alt="" style={{ top: `${-100 * top / shown}%` }} onError={() => setBroken(true)} />
    <svg viewBox={`0 ${top} ${width} ${shown}`} aria-hidden="true"><polygon points={corners.join(" ")} /></svg>
  </PhotoCrop>;
}

function Citations({ items, urlOf }: { items: Citation[]; urlOf?: (documentId: string) => string | undefined }) {
  return <>{items.map((item, index) => {
    const photo = item.box && urlOf?.(item.document_id);
    return <Source key={`${item.source_id}-${index}`}>
      <figcaption>
        <strong>{item.kind === "web" ? "Web: " : "File: "}{item.document}</strong>
        <span>{item.location}{item.retrieved_on && `, retrieved ${item.retrieved_on}`}
          {item.kind === "web" && (item.official ? ", official source" : ", not an official source")}</span>
      </figcaption>
      {photo && item.box && <PhotoProof url={photo} box={item.box} name={item.document} />}
      <blockquote>{highlight(item.text, item.quote)}</blockquote>
      {item.box && <p>Text read from the picture. Compare it with the picture.</p>}
      {item.url && <a href={item.url} target="_blank" rel="noopener noreferrer">Open the page</a>}
    </Source>;
  })}</>;
}

type Part = { text?: string; rows?: string[][] };

/** Shows an example file without leaving the page. PDFs use the browser's own viewer. */
function Preview({ url, name, onClose }: { url: string; name: string; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [parts, setParts] = useState<Part[] | null>(null);
  const [error, setError] = useState("");
  const pdf = name.toLowerCase().endsWith(".pdf");
  const image = PHOTO.test(name);

  useEffect(() => {
    const element = dialog.current;
    if (!element || element.open) return;
    if (element.showModal) element.showModal(); else element.setAttribute("open", "");
    // No close() on cleanup: its event would dismiss the preview when React runs effects twice.
  }, []);

  useEffect(() => {
    if (pdf || image) return;
    let active = true;
    fetch(`${url}/preview`).then(async response => {
      if (!response.ok) throw new Error(await readError(response));
      return response.json();
    }).then(data => active && setParts(data))
      .catch(() => active && setError("The preview could not be loaded. You can still download the file."));
    return () => { active = false; };
  }, [url, pdf, image]);

  return <PreviewDialog ref={dialog} aria-label={`Preview of ${name}`} onClose={onClose}
    onClick={event => event.target === dialog.current && onClose()}>
    <header>
      <h2>{name}</h2>
      <a href={url}>Download</a>
      <Button type="button" onClick={onClose}>Close</Button>
    </header>
    {pdf ? <iframe title={name} src={`${url}?inline=true`} /> : <div tabIndex={0} role="group" aria-label="File content">
      {image ? <img src={`${url}?inline=true`} alt={name} /> : error ? <p role="alert">{error}</p> : !parts ? <p role="status">Loading…</p> : parts.map((part, index) =>
        part.rows ? <table key={index}><tbody>{part.rows.map((row, r) => <tr key={r}>
          {row.map((value, c) => <td key={c}>{value}</td>)}</tr>)}</tbody></table>
          : <p key={index}>{part.text}</p>)}
    </div>}
  </PreviewDialog>;
}

export default function DocFill({ user = null, signingIn = false, onSignIn, onSignOut, accountError }: Props) {
  const [preview, setPreview] = useState<{ url: string; name: string } | null>(null);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [template, setTemplate] = useState<File | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [request, setRequest] = useState<Request | null>(null);
  const [name, setName] = useState("");
  const [slots, setSlots] = useState<Slot[]>([]);
  const [answers, setAnswers] = useState<Record<string, Answer>>({});
  const [failed, setFailed] = useState<Record<string, string>>({});
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [law, setLaw] = useState<LawChoice | null>(null);
  const [steps, setSteps] = useState<string[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [running, setRunning] = useState(false);
  const [reviewed, setReviewed] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState<SavedForm[]>([]);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [saving, setSaving] = useState<"" | "waiting" | "busy" | "done">("");
  const controller = useRef<AbortController | null>(null);
  const panel = useRef<HTMLElement>(null);

  useEffect(() => {
    let active = true;
    fetch(`${BASE_URL}/fill/samples`).then(r => (r.ok ? r.json() : [])).then(data => active && setSamples(data)).catch(() => {});
    return () => { active = false; controller.current?.abort(); };
  }, []);

  const userId = user?.id;
  const lastUser = useRef(userId);
  const latestEdits = useRef(edits);
  latestEdits.current = edits;
  useEffect(() => {
    if (lastUser.current && lastUser.current !== userId) reset(); // never show one account's form to the next
    lastUser.current = userId;
    setSaved([]);
    if (!userId) return;
    let active = true;
    apiFetch(`${BASE_URL}/fills`).then(async response => {
      if (!response.ok) throw new Error(await readError(response));
      return response.json();
    }).then(data => active && setSaved(data)).catch(problem => active && setError(messageOf(problem)));
    return () => { active = false; };
  }, [userId]);

  // "Save" while signed out opens the sign-in window; the form is saved as soon as the user is known.
  useEffect(() => {
    if (saving !== "waiting") return;
    if (userId) save(); else if (!signingIn) setSaving("");
  }, [saving, userId, signingIn]); // eslint-disable-line react-hooks/exhaustive-deps

  // The backend numbers the files in the order they were sent: D1, D2, ...
  const photos = useMemo(() => {
    const chosen = samples.find(item => item.id === request?.sampleId);
    const list = chosen ? chosen.files.map(file => ({ name: file, url: `${BASE_URL}/fill/samples/${chosen.id}/${file}?inline=true` }))
      : (request?.files || []).map(file => ({ name: file.name, url: PHOTO.test(file.name) ? URL.createObjectURL(file) : "" }));
    return new Map(list.map((file, index) => [`D${index + 1}`, PHOTO.test(file.name) ? file.url : ""]));
  }, [request, samples]);
  useEffect(() => () => photos.forEach(url => url.startsWith("blob:") && URL.revokeObjectURL(url)), [photos]);
  const photoUrl = (id: string) => photos.get(id) || undefined;

  /** The answer that follows from the user's choice in the disputed blank, if there is one. */
  const derived = (id: string): Option | undefined => {
    const source = answers[id]?.depends_on;
    const choice = source ? answers[source]?.alternatives.findIndex(option => option.value === edits[source]) ?? -1 : -1;
    return answers[id]?.alternatives[choice];
  };
  const waiting = (id: string) => Boolean(answers[id]?.depends_on) && !(id in edits) && !(answers[id].depends_on! in edits);
  const toneOf = (id: string): Tone =>
    id in edits ? "confirmed" : derived(id)?.status ?? answers[id]?.status ?? (failed[id] || !running ? "unverified" : "pending");
  const valueOf = (id: string) => edits[id] ?? derived(id)?.value ?? answers[id]?.value ?? "";

  function receive(event: any) {
    if (event.type === "template") { setName(event.name); setSlots(event.slots); }
    if (event.type === "step") setSteps(all => [...all, event.group ? `${event.group}: ${event.text}` : event.text]);
    if (event.type === "law") setLaw({ laws: event.laws, problem: event.problem });
    if (event.type === "answers") {
      setAnswers(all => ({ ...all, ...Object.fromEntries(event.answers.map((a: Answer) => [a.slot_id, a])) }));
    }
    if (event.type === "failed") {
      setFailed(all => ({ ...all, ...Object.fromEntries(event.slots.map((id: string) => [id, event.message])) }));
      setError(event.message);
    }
    if (event.type === "error") setError(event.message);
  }

  function reset() {
    controller.current?.abort();
    controller.current = null;
    setRequest(null); setRunning(false); setError(""); setSlots([]); setAnswers({}); setFailed({}); setEdits({});
    setSteps([]); setLaw(null); setSelected(null); setReviewed(false); setSavedId(null); setSaving(""); setName("");
  }

  async function save() {
    if (!request) return;
    if (!userId) { setSaving("waiting"); onSignIn?.(); return; }
    setSaving("busy"); setError("");
    const result: Result = { slots, answers, failed, edits, law, sampleId: request.sampleId };
    const body = savedId ? new FormData() : requestBody(request);
    body.append("result", JSON.stringify(result));
    try {
      const response = await apiFetch(`${BASE_URL}/fills${savedId ? `/${savedId}` : ""}`, { method: savedId ? "PUT" : "POST", body });
      if (!response.ok) throw new Error(await readError(response));
      const id = savedId || (await response.json()).id;
      setSavedId(id);
      setSaving(latestEdits.current === edits ? "done" : ""); // changed again while saving
      setSaved(all => [{ id, name, updated_at: new Date().toISOString() }, ...all.filter(item => item.id !== id)]);
    } catch (problem) { setSaving(""); setError(messageOf(problem)); }
  }

  async function openSaved(item: SavedForm) {
    setError("");
    try {
      const [form, template] = await Promise.all([`/fills/${item.id}`, `/fills/${item.id}/template`].map(async path => {
        const response = await apiFetch(BASE_URL + path);
        if (!response.ok) throw new Error(await readError(response));
        return response;
      }));
      const { result }: { result: Result } = await form.json();
      const file = new File([await template.blob()], item.name);
      reset();
      setName(item.name); setSlots(result.slots); setAnswers(result.answers); setFailed(result.failed); setEdits(result.edits);
      setLaw(result.law); setSavedId(item.id); setSaving("done");
      setRequest(result.sampleId ? { sampleId: result.sampleId } : { template: file });
    } catch (problem) { setError(messageOf(problem)); }
  }

  async function removeSaved(item: SavedForm) {
    if (!window.confirm(`Delete the saved form ${item.name}? This cannot be undone.`)) return;
    try {
      const response = await apiFetch(`${BASE_URL}/fills/${item.id}`, { method: "DELETE" });
      if (!response.ok && response.status !== 404) throw new Error(await readError(response));
      setSaved(all => all.filter(other => other.id !== item.id));
    } catch (problem) { setError(messageOf(problem)); }
  }

  async function start(next: Request) {
    const lost = "The connection was lost before everything was filled in. Please try again.";
    reset();
    const current = new AbortController();
    controller.current = current;
    setRequest(next); setRunning(true);
    try {
      const body = requestBody(next);
      next.files?.forEach(file => body.append("files", file));
      const response = await fetch(`${BASE_URL}/fill/run`, { method: "POST", body, signal: current.signal });
      if (!response.ok || !response.body) throw new Error(await readError(response));
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finished = false;
      for (;;) {
        // The server reports every few seconds. A proxy can keep a dead connection open, so silence also counts as lost.
        let timer = 0;
        const silence = new Promise<never>((_, reject) => {
          timer = window.setTimeout(() => reject(new Error(lost)), MAX_SILENCE_MS);
        });
        const { done, value } = await Promise.race([reader.read(), silence]).finally(() => window.clearTimeout(timer));
        buffer += decoder.decode(value, { stream: !done });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const text of lines.filter(Boolean)) {
          const event = JSON.parse(text);
          finished = finished || event.type === "done" || event.type === "error";
          receive(event);
        }
        if (done) break;
      }
      if (!finished) setError(lost);
    } catch (problem) {
      if (current.signal.aborted) return;
      setError(messageOf(problem));
      current.abort();
    }
    if (controller.current === current) setRunning(false);
  }

  function select(id: string) {
    setSelected(id);
    setDraft(valueOf(id) || answers[id]?.suggestion || "");
    if (window.innerWidth <= 1100) window.setTimeout(() => panel.current?.scrollIntoView?.({ block: "start" }));
  }

  function confirm(id: string, value: string) {
    setEdits(all => ({ ...all, [id]: value }));
    setDraft(value);
    setReviewed(false);
    if (saving === "done") setSaving("");
  }

  async function download() {
    if (!request) return;
    setError("");
    const word = name.toLowerCase().endsWith(".docx");
    const values = Object.fromEntries(slots.map(({ id }) => {
      const tone = toneOf(id);
      // A Word reader needs to see that a blank was checked; spreadsheet cells stay empty.
      const fallback = !word ? "" : tone === "missing" ? "Not found" : tone === "not_applicable" ? "–" : "";
      return [id, valueOf(id) || fallback];
    }));
    try {
      const body = requestBody(request);
      body.append("answers", JSON.stringify(values));
      const response = await fetch(`${BASE_URL}/fill/export`, { method: "POST", body });
      if (!response.ok) throw new Error(await readError(response));
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = name.replace(/(\.\w+)$/, "-filled$1");
      link.click();
      URL.revokeObjectURL(url);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "The file could not be created.");
    }
  }

  const { details, tables } = useMemo(() => {
    const byTable = new Map<string, Slot[]>();
    slots.filter(s => s.group !== "fields").forEach(slot => {
      const key = slot.ref.split(":").slice(0, 2).join(":");
      byTable.set(key, [...(byTable.get(key) || []), slot]);
    });
    return {
      details: slots.filter(s => s.group === "fields"),
      tables: Array.from(byTable, ([key, items]) => ({
        key,
        columns: Array.from(new Map(items.map(s => [s.column, s.label]))),
        rows: Array.from(new Set(items.map(rowOf)), row => items.filter(s => rowOf(s) === row)),
        labelled: items.some(s => !/^Table( rows| \d+)$/.test(s.group_label)),
      })),
    };
  }, [slots]);

  const cell = (slot: Slot) => {
    const tone = toneOf(slot.id);
    const value = valueOf(slot.id);
    return <Cell type="button" $selected={selected === slot.id} aria-pressed={selected === slot.id}
      disabled={tone === "pending"} onClick={() => select(slot.id)}>
      {value && <span>{value}</span>}
      <Badge $tone={tone}>{waiting(slot.id) ? "Follows your choice" : LABELS[tone]}</Badge>
    </Cell>;
  };

  const header = <TopBar>
    <strong>HeyWrite</strong>
    <nav>
      {request && <Button type="button" onClick={() => {
        if (savedId && !saving && !window.confirm("Leave without saving your changes?")) return;
        reset();
      }}>{userId ? "All forms" : "Start over"}</Button>}
      {user ? <><span>{user.email}</span><Button type="button" onClick={onSignOut}>Sign out</Button></>
        : <Button type="button" onClick={onSignIn}>Sign in</Button>}
    </nav>
  </TopBar>;

  if (!request || (!slots.length && !running)) {
    return <Page>
      {header}
      <Intro>
        <h1>Fill in any form from your files, with proof for every answer</h1>
        <p>Add a template and the documents that hold the answers. Each answer links to the exact words it came from.
          Law and exchange rates are looked up online.</p>
      </Intro>
      {(error || accountError) && <Alert role="alert">{error || accountError}</Alert>}
      {saved.length > 0 && <SavedList aria-label="Saved forms">
        <h2>Your saved forms</h2>
        <ul>{saved.map(item => <li key={item.id}>
          <span>{item.name}<small>Saved {new Date(item.updated_at).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })}</small></span>
          <Button type="button" aria-label={`Open ${item.name}`} onClick={() => openSaved(item)}>Open</Button>
          <Button type="button" aria-label={`Delete ${item.name}`} onClick={() => removeSaved(item)}>Delete</Button>
        </li>)}</ul>
      </SavedList>}
      <StartGrid>
        <UploadForm onSubmit={event => { event.preventDefault(); if (template && files.length) start({ template, files }); }}>
          <h2>Use your own files</h2>
          <fieldset>
            <label htmlFor="template">Template</label>
            <small>Word or Excel. Leave table cells empty, or mark blanks with [Name] or ____.</small>
            <input id="template" type="file" accept=".docx,.xlsx" onChange={e => setTemplate(e.target.files?.[0] || null)} />
          </fieldset>
          <fieldset>
            <label htmlFor="files">Documents with the answers</label>
            <small>Photos, screenshots, scans, PDF, Word, Excel, email (.eml) or text. Up to 10 files, 10 MB each.</small>
            <input id="files" type="file" multiple accept={FILE_TYPES} onChange={e => {
              const added = Array.from(e.target.files || []);
              setFiles(all => [...all, ...added].slice(0, 10));
              e.target.value = "";
            }} />
            {files.length > 0 && <ul>{files.map((file, index) => <li key={`${file.name}-${index}`}>
              <span>{file.name}</span>
              <button type="button" aria-label={`Remove ${file.name}`}
                onClick={() => setFiles(all => all.filter((_, i) => i !== index))}>Remove</button>
            </li>)}</ul>}
          </fieldset>
          <Button $primary type="submit" disabled={!template || !files.length}>Fill in the template</Button>
          <small style={{ margin: "1rem 0 0" }}>You do not need an account. Your files are not stored; if you
            save a form, only the template and its answers with their quotes are kept. Photos are read on our server; the text
            is sent to DeepSeek and OpenAI to find the answers.</small>
        </UploadForm>
        <section>
          <h2>Or try an example</h2>
          {samples.map(item => <Example key={item.id}>
            <h3>{item.title}</h3>
            <p>{item.description}</p>
            <ul>{[item.template, ...item.files].map(file => <li key={file}>
              <button type="button" onClick={() => setPreview({ url: `${BASE_URL}/fill/samples/${item.id}/${file}`, name: file })}>
                {file}</button>{file === item.template && " (template)"}
            </li>)}</ul>
            <Button type="button" onClick={() => start({ sampleId: item.id })}>Try this example</Button>
          </Example>)}
          {!samples.length && <p>Examples are not available right now.</p>}
        </section>
      </StartGrid>
      {preview && <Preview key={preview.url} {...preview} onClose={() => setPreview(null)} />}
    </Page>;
  }

  const open = slots.filter(s => NEEDS_USER.includes(toneOf(s.id)) && !waiting(s.id)).length;
  const ready = slots.filter(s => toneOf(s.id) !== "pending").length;
  const slot = slots.find(s => s.id === selected);
  const answer = selected ? answers[selected] : undefined;
  const result = selected ? derived(selected) : undefined;
  const source = slots.find(s => s.id === answer?.depends_on);

  return <Page>
    {header}
    {(error || accountError) && <Alert role="alert">{error || accountError}</Alert>}
    <ResultHead>
      <div>
        <h1>{name || "Reading your files"}</h1>
        <p role="status">{running
          ? slots.length ? `${ready} of ${slots.length} blanks checked` : "Reading your files…"
          : open ? `${open} ${open === 1 ? "blank needs" : "blanks need"} your attention` : "Every blank has an answer"}</p>
      </div>
      <ExportBox>
        <label><input type="checkbox" checked={reviewed} disabled={running} onChange={e => setReviewed(e.target.checked)} />
          I have reviewed the answers</label>
        <Button type="button" disabled={running || saving === "busy" || saving === "done"} onClick={save}>
          {saving === "busy" ? "Saving…" : saving === "done" ? "Saved" : savedId ? "Save changes" : "Save"}</Button>
        <Button $primary type="button" disabled={!reviewed || running} onClick={download}>
          Download {name.toLowerCase().endsWith(".xlsx") ? "Excel" : "Word"} file</Button>
      </ExportBox>
    </ResultHead>
    {steps.length > 0 && <Activity>
      <summary>{running ? steps[steps.length - 1] : `How the answers were found (${steps.length} steps)`}</summary>
      <ol>{steps.map((step, index) => <li key={index}>{step}</li>)}</ol>
    </Activity>}
    {law && <LawBox aria-label="Law used">
      {law.laws.length ? <>
        <h2>Law used for this check</h2>
        <ul>{law.laws.map(item => <li key={item.name}>
          <a href={item.url} target="_blank" rel="noopener noreferrer">{item.name.split(" | ")[0]}</a>
          {item.sections.length > 0 && `, ${item.sections.join(", ")}`}
          <p>{item.reason}</p>
          <details><summary>Why it applies</summary><Citations items={item.citations} urlOf={photoUrl} /></details>
        </li>)}</ul>
        <small>Chosen by AI and checked against the official text and dates. This is not legal advice.</small>
      </> : <><h2>The law could not be confirmed</h2>
        <p>Answers about the law are left blank. {law.problem}</p></>}
    </LawBox>}
    <Workspace>
      <div>
        {details.length > 0 && <Sheet><dl>{details.map(item => <React.Fragment key={item.id}>
          <dt>{item.label}</dt><dd>{cell(item)}</dd>
        </React.Fragment>)}</dl></Sheet>}
        {tables.map(table => <Sheet key={table.key}><table>
          <thead><tr>{table.labelled && <th scope="col">Item</th>}
            {table.columns.map(([column, label]) => <th scope="col" key={column}>{label}</th>)}</tr></thead>
          <tbody>{table.rows.map(row => <tr key={rowOf(row[0])}>
            {table.labelled && <th scope="row">{row[0].group_label}</th>}
            {table.columns.map(([column]) => {
              const item = row.find(s => s.column === column);
              return <td key={column}>{item && cell(item)}</td>;
            })}
          </tr>)}</tbody>
        </table></Sheet>)}
      </div>
      <Evidence ref={panel} aria-label="Evidence" aria-live="polite" tabIndex={0}>
        {!slot ? <><h2>Evidence</h2><p>Select an answer to see where it came from.</p></> : <>
          <h2>{slot.group === "fields" || /^Table/.test(slot.group_label) ? slot.label : `${slot.group_label}: ${slot.label}`}</h2>
          <p><Badge $tone={toneOf(slot.id)}>{waiting(slot.id) ? "Follows your choice" : LABELS[toneOf(slot.id)]}</Badge></p>
          {source && waiting(slot.id) && <p>This follows from {source.label}. Choose the right value there first.
            {" "}<Button type="button" onClick={() => select(source.id)}>Go to {source.label}</Button></p>}
          {source && !waiting(slot.id) && <p>{result ? `Based on ${source.label} ${edits[source.id]}, which you chose.`
            : `You entered another value for ${source.label}, so work this one out again.`}</p>}
          {answer?.kind === "analysis" && valueOf(slot.id) && <p>This is the AI's assessment, not a legal opinion.</p>}
          {answer?.note && <p>{answer.note}</p>}
          {(answer?.problem || failed[slot.id]) && <p>Left blank because: {answer?.problem || failed[slot.id]}</p>}
          {(result || answer)?.calculation && <p>Calculation: {(result || answer)?.calculation}</p>}
          {source ? !result && answer?.alternatives.map((option, index) => <section key={index}>
            <h3>{option.value}</h3>
            <p>If {source.label} is {answers[source.id]?.alternatives[index]?.value}{option.calculation && `: ${option.calculation}`}</p>
          </section>) : answer?.alternatives.map((option, index) => <section key={index}>
            <h3>{option.value}</h3>
            <Citations items={option.citations} urlOf={photoUrl} />
            <Button type="button" onClick={() => confirm(slot.id, option.value)}>Use {option.value}</Button>
          </section>)}
          {answer && (result || answer).citations.length > 0 && <><h3>Sources</h3>
            <Citations items={(result || answer).citations} urlOf={photoUrl} /></>}
          <label htmlFor="answer">Your answer</label>
          <textarea id="answer" value={draft} onChange={e => setDraft(e.target.value)} />
          <Button type="button" onClick={() => confirm(slot.id, draft.trim())}>Save answer</Button>
        </>}
      </Evidence>
    </Workspace>
  </Page>;
}
