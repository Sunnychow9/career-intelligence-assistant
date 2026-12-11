import { useRef, useState } from "react";
import { api, type DocKind, type DocumentInfo } from "../api";

interface Props {
  documents: DocumentInfo[];
  onChange: () => Promise<void>;
  onError: (msg: string) => void;
}

const ACCEPT = ".pdf,.txt,.md";

function DropZone({ kind, label, hint, onFiles }: { kind: DocKind; label: string; hint: string; onFiles: (files: File[], kind: DocKind) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div
      className={`dropzone ${over ? "over" : ""}`}
      onClick={() => input.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        onFiles(Array.from(e.dataTransfer.files), kind);
      }}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => e.key === "Enter" && input.current?.click()}
    >
      <span className="dz-label">{label}</span>
      <span className="dz-hint">{hint}</span>
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        multiple={kind === "job"}
        hidden
        onChange={(e) => {
          onFiles(Array.from(e.target.files ?? []), kind);
          e.target.value = "";
        }}
      />
    </div>
  );
}

export function DocumentPanel({ documents, onChange, onError }: Props) {
  const [busy, setBusy] = useState(false);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [pasteText, setPasteText] = useState("");
  const [pasteKind, setPasteKind] = useState<DocKind>("job");

  const resume = documents.find((d) => d.kind === "resume");
  const jobs = documents.filter((d) => d.kind === "job");

  async function run(task: () => Promise<unknown>) {
    setBusy(true);
    try {
      await task();
      await onChange();
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const upload = (files: File[], kind: DocKind) =>
    run(async () => {
      for (const f of kind === "resume" ? files.slice(0, 1) : files) await api.upload(f, kind);
    });

  return (
    <aside className="panel">
      <section>
        <h2>Your resume</h2>
        {resume ? (
          <div className="doc-item resume">
            <div>
              <div className="doc-title">{resume.title}</div>
              <div className="doc-meta">
                {resume.filename} · {resume.chunks} chunks
              </div>
            </div>
            <button className="icon-btn" title="Remove" onClick={() => run(() => api.remove(resume.id))}>
              ✕
            </button>
          </div>
        ) : (
          <DropZone kind="resume" label="Drop your resume" hint="PDF, TXT or Markdown" onFiles={upload} />
        )}
      </section>

      <section>
        <h2>
          Job postings <span className="count">{jobs.length}</span>
        </h2>
        <ul className="doc-list">
          {jobs.map((j) => (
            <li key={j.id} className="doc-item">
              <span className="badge">{j.label.replace("Job ", "")}</span>
              <div className="grow">
                <div className="doc-title">{j.title}</div>
                <div className="doc-meta">
                  {j.filename} · {j.chunks} chunks
                </div>
              </div>
              <button className="icon-btn" title="Remove" onClick={() => run(() => api.remove(j.id))}>
                ✕
              </button>
            </li>
          ))}
        </ul>
        <DropZone kind="job" label="Add job postings" hint="Drop one or more files" onFiles={upload} />
        <button className="link-btn" onClick={() => setPasteOpen((v) => !v)}>
          {pasteOpen ? "Cancel" : "…or paste text"}
        </button>
        {pasteOpen && (
          <div className="paste">
            <div className="seg">
              {(["job", "resume"] as DocKind[]).map((k) => (
                <button key={k} className={pasteKind === k ? "active" : ""} onClick={() => setPasteKind(k)}>
                  {k === "job" ? "Job posting" : "Resume"}
                </button>
              ))}
            </div>
            <textarea value={pasteText} onChange={(e) => setPasteText(e.target.value)} placeholder="Paste the full text here…" rows={7} />
            <button
              className="primary"
              disabled={busy || pasteText.trim().length < 20}
              onClick={() =>
                run(async () => {
                  await api.paste(pasteKind, pasteText);
                  setPasteText("");
                  setPasteOpen(false);
                })
              }
            >
              Add
            </button>
          </div>
        )}
      </section>

      <section className="panel-footer">
        <button className="secondary" disabled={busy} onClick={() => run(api.loadSamples)}>
          Load sample resume + 3 jobs
        </button>
        {documents.length > 0 && (
          <button className="link-btn danger" disabled={busy} onClick={() => run(api.clear)}>
            Clear all
          </button>
        )}
        {busy && <div className="busy">Processing…</div>}
      </section>
    </aside>
  );
}
