import { useCallback, useEffect, useState } from "react";
import { api, type DocumentInfo, type FitReport, type Health } from "./api";
import { Chat } from "./components/Chat";
import { DocumentPanel } from "./components/DocumentPanel";
import { FitCards } from "./components/FitCards";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [fit, setFit] = useState<FitReport[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    const [docs, reports, h] = await Promise.all([api.documents(), api.fit(), api.health()]);
    setDocuments(docs);
    setFit(reports);
    setHealth(h);
  }, []);

  useEffect(() => {
    refresh().catch(() => setError("Can't reach the backend. Is it running on port 8000?"));
  }, [refresh]);

  useEffect(() => {
    if (!error) return;
    const t = setTimeout(() => setError(null), 6000);
    return () => clearTimeout(t);
  }, [error]);

  // drop the selection if that job was removed
  const selectedJob = fit.find((r) => r.job_id === selectedJobId) ?? null;

  const hasResume = documents.some((d) => d.kind === "resume");
  const hasJobs = documents.some((d) => d.kind === "job");

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">🧭</span>
          <div>
            <h1>Career Intelligence</h1>
            <p>See how your resume stacks up against the jobs you want</p>
          </div>
        </div>
        {health && (
          <div className={`mode ${health.llm_mode}`} title={`Embeddings: ${health.embedder}`}>
            <span className="dot" />
            {health.llm_mode === "claude" ? `Claude · ${health.model}` : "Offline mode (no API key)"}
          </div>
        )}
      </header>

      <main className="layout">
        <DocumentPanel documents={documents} onChange={refresh} onError={setError} />
        <div className="workspace">
          {hasResume && hasJobs ? (
            <FitCards reports={fit} selectedId={selectedJob?.job_id ?? null} onSelect={setSelectedJobId} onAsk={setPending} />
          ) : (
            <div className="hint-card">
              <strong>Step {hasResume ? 2 : 1} of 2:</strong>{" "}
              {hasResume ? "add one or more job postings to see your fit." : "upload your resume, then add job postings."} Or click{" "}
              <em>Load sample resume + 3 jobs</em> to try it instantly.
            </div>
          )}
          <Chat
            enabled={documents.length > 0}
            focusLabel={selectedJob?.job_label ?? null}
            pending={pending}
            onPendingConsumed={() => setPending(null)}
          />
        </div>
      </main>

      {error && (
        <div className="toast" role="alert" onClick={() => setError(null)}>
          {error}
        </div>
      )}
    </div>
  );
}
