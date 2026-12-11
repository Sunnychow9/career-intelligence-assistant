import type { FitReport } from "../api";

function ScoreRing({ score }: { score: number }) {
  const r = 26;
  const c = 2 * Math.PI * r;
  const tone = score >= 75 ? "good" : score >= 50 ? "ok" : "low";
  return (
    <svg className={`ring ${tone}`} viewBox="0 0 64 64" width="64" height="64" aria-label={`Fit score ${score} out of 100`}>
      <circle cx="32" cy="32" r={r} className="track" />
      <circle cx="32" cy="32" r={r} className="value" strokeDasharray={`${(score / 100) * c} ${c}`} transform="rotate(-90 32 32)" />
      <text x="32" y="37" textAnchor="middle">
        {score}
      </text>
    </svg>
  );
}

function Chips({ items, tone }: { items: string[]; tone: "match" | "miss" | "soft" }) {
  if (!items.length) return <span className="muted">none</span>;
  return (
    <span className="chips">
      {items.map((s) => (
        <span key={s} className={`chip ${tone}`}>
          {s}
        </span>
      ))}
    </span>
  );
}

interface Props {
  reports: FitReport[];
  selectedId: string | null;
  onSelect: (jobId: string | null) => void;
  onAsk: (q: string) => void;
}

export function FitCards({ reports, selectedId, onSelect, onAsk }: Props) {
  if (!reports.length) return null;
  const best = Math.max(...reports.map((r) => r.score));
  return (
    <div className="fit-row">
      {reports.map((r) => (
        <article
          key={r.job_id}
          className={`fit-card ${r.job_id === selectedId ? "selected" : ""}`}
          onClick={() => onSelect(r.job_id === selectedId ? null : r.job_id)}
          role="button"
          tabIndex={0}
          aria-pressed={r.job_id === selectedId}
          title={r.job_id === selectedId ? "Click to stop focusing the chat on this job" : "Click to focus the chat on this job"}
        >
          <header>
            <ScoreRing score={r.score} />
            <div>
              <div className="fit-label">
                {r.job_label}
                {r.score === best && reports.length > 1 && <span className="best-tag">Best match</span>}
              </div>
              <div className="fit-title">{r.job_title}</div>
              {r.years_required != null && (
                <div className={`years ${r.years_candidate != null && r.years_candidate >= r.years_required ? "ok" : "warn"}`}>
                  {r.years_required}+ yrs asked · you ~{r.years_candidate ?? "?"}
                </div>
              )}
            </div>
          </header>
          <dl>
            <dt>Have</dt>
            <dd>
              <Chips items={[...r.matched_required, ...r.matched_preferred]} tone="match" />
            </dd>
            <dt>Missing</dt>
            <dd>
              <Chips items={r.missing_required} tone="miss" />
            </dd>
            {r.missing_preferred.length > 0 && (
              <>
                <dt>Nice to have</dt>
                <dd>
                  <Chips items={r.missing_preferred} tone="soft" />
                </dd>
              </>
            )}
          </dl>
          <footer onClick={(e) => e.stopPropagation()}>
            <button className="link-btn" onClick={() => onAsk(`How can I close my skill gaps for ${r.job_label}?`)}>
              Close the gaps →
            </button>
            <button className="link-btn" onClick={() => onAsk(`What interview questions should I prepare for ${r.job_label}?`)}>
              Interview prep →
            </button>
          </footer>
        </article>
      ))}
    </div>
  );
}
