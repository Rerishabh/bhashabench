import React from "react";
import { FileText, Filter } from "lucide-react";
import { ModeBadge, StatusBadge, formatMetric } from "./Badges";

const PRODUCT_LABELS = {
  mayura: "Mayura / Sarvam Translate",
  document_ai: "Document AI",
  prism: "Sarvam Prism",
  token_factory: "Token Factory (Sarvam 105B)",
  dictate: "Dictate",
  saaras: "Saaras STT",
  voice_agents: "Voice Agents (Samvaad)",
};

function extractTextFields(record) {
  const ev = record.evidence || {};
  const input =
    ev.source_text ||
    ev.prompt ||
    ev.reference ||
    ev.state?.source_text ||
    (ev.raw?.status?.documents?.[0]?.filename ? `Document: ${ev.raw.status.documents[0].filename}` : null) ||
    record.input_id;

  const expected =
    ev.expected_text ||
    ev.reference ||
    ev.state?.source_text ||
    null;

  let actual =
    ev.translated_text ||
    ev.text ||
    ev.transcript ||
    ev.user_transcript ||
    ev.state?.translated_text ||
    null;

  if (!actual && ev.raw?.answers) {
    actual = Object.entries(ev.raw.answers)
      .map(([k, v]) => `${k}: ${typeof v?.noul === "number" ? v.noul.toFixed(4) : JSON.stringify(v)}`)
      .join(" | ");
  }

  let docBlocks = [];
  const docPages = ev.raw?.results?.documents?.[0]?.pages;
  if (Array.isArray(docPages) && docPages[0]?.blocks) {
    docBlocks = docPages[0].blocks
      .map((b) => b.text || b.content || b.type)
      .filter(Boolean)
      .slice(0, 6);
  } else if (ev.result && typeof ev.result === "object") {
    docBlocks = Object.entries(ev.result)
      .slice(0, 6)
      .map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`);
  }

  return { input, expected, actual, docBlocks };
}

export default function IntegrationsExplorer({ integrations, initialProductFilter = "all" }) {
  const [productFilter, setProductFilter] = React.useState(initialProductFilter);
  const [languageFilter, setLanguageFilter] = React.useState("all");
  const [modeFilter, setModeFilter] = React.useState("all");
  const [statusFilter, setStatusFilter] = React.useState("all");

  React.useEffect(() => {
    setProductFilter(initialProductFilter);
  }, [initialProductFilter]);

  const products = React.useMemo(
    () => ["all", ...Array.from(new Set(integrations.map((r) => r.product))).sort()],
    [integrations]
  );
  const languages = React.useMemo(
    () => ["all", ...Array.from(new Set(integrations.map((r) => r.language || "N/A"))).sort()],
    [integrations]
  );
  const modes = React.useMemo(
    () => ["all", ...Array.from(new Set(integrations.map((r) => r.mode))).sort()],
    [integrations]
  );
  const statuses = React.useMemo(
    () => ["all", ...Array.from(new Set(integrations.map((r) => r.status))).sort()],
    [integrations]
  );

  const filtered = React.useMemo(() => {
    return integrations.filter((r) => {
      if (productFilter !== "all" && r.product !== productFilter) return false;
      if (languageFilter !== "all" && (r.language || "N/A") !== languageFilter) return false;
      if (modeFilter !== "all" && r.mode !== modeFilter) return false;
      if (statusFilter !== "all" && r.status !== statusFilter) return false;
      return true;
    });
  }, [integrations, productFilter, languageFilter, modeFilter, statusFilter]);

  return (
    <section id="integrations-explorer" className="space-y-5">
      <div className="flex items-end justify-between gap-4">
        <h2 className="text-xl font-semibold text-primary">
          Integration Evidence Explorer
        </h2>
        <div className="text-xs font-mono text-secondary">
          {filtered.length} / {integrations.length}
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 bg-surface border border-white/10 rounded-xl p-3.5">
        <label className="space-y-1 text-xs">
          <span className="flex items-center gap-1 text-secondary">
            <Filter className="w-3 h-3 text-accent" /> Product
          </span>
          <select
            value={productFilter}
            onChange={(e) => setProductFilter(e.target.value)}
            className="w-full rounded-lg bg-bg border border-white/10 px-2.5 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
          >
            {products.map((p) => (
              <option key={p} value={p}>
                {p === "all" ? "All products" : PRODUCT_LABELS[p] || p}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="text-secondary block">Language</span>
          <select
            value={languageFilter}
            onChange={(e) => setLanguageFilter(e.target.value)}
            className="w-full rounded-lg bg-bg border border-white/10 px-2.5 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
          >
            {languages.map((l) => (
              <option key={l} value={l}>
                {l === "all" ? "All languages" : l}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="text-secondary block">Evidence Mode</span>
          <select
            value={modeFilter}
            onChange={(e) => setModeFilter(e.target.value)}
            className="w-full rounded-lg bg-bg border border-white/10 px-2.5 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
          >
            {modes.map((m) => (
              <option key={m} value={m}>
                {m === "all" ? "All modes" : m.toUpperCase()}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1 text-xs">
          <span className="text-secondary block">Status</span>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="w-full rounded-lg bg-bg border border-white/10 px-2.5 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
          >
            {statuses.map((s) => (
              <option key={s} value={s}>
                {s === "all" ? "All statuses" : s}
              </option>
            ))}
          </select>
        </label>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-xl bg-surface border border-white/10 p-8 text-center text-sm text-secondary">
          No integration records match the selected filters.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {filtered.map((rec, idx) => {
            const { input, expected, actual, docBlocks } = extractTextFields(rec);
            const m = rec.metrics || {};
            const latency = m.latency_ms ?? rec.evidence?.latency_ms;
            const numericF1 = m.numeric_f1 ?? m.f1;
            const entityAcc = m.entity_accuracy ?? m.field_recall ?? m.decision_score ?? m.noul_score;

            return (
              <article
                key={`${rec.source_file}-${rec.input_id}-${idx}`}
                className="rounded-xl bg-surface border border-white/10 hover:border-white/20 transition-colors p-4 flex flex-col justify-between gap-4"
              >
                <div className="space-y-3">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <div className="text-sm font-semibold text-primary">
                        {PRODUCT_LABELS[rec.product] || rec.product}
                      </div>
                      <div className="text-xs font-mono text-secondary">
                        {rec.capability} · {rec.input_id} · {rec.language || "N/A"}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <ModeBadge mode={rec.mode} />
                      <StatusBadge status={rec.status} />
                    </div>
                  </div>

                  <div className="space-y-2 text-xs">
                    {input && (
                      <div className="rounded-lg bg-bg border border-white/5 p-2.5">
                        <div className="text-[11px] font-mono text-secondary mb-1">INPUT</div>
                        <div className="text-primary break-words">{input}</div>
                      </div>
                    )}

                    {expected && (
                      <div className="rounded-lg bg-bg border border-white/5 p-2.5">
                        <div className="text-[11px] font-mono text-secondary mb-1">EXPECTED / REFERENCE</div>
                        <div className="text-secondary break-words">{expected}</div>
                      </div>
                    )}

                    {actual && (
                      <div className="rounded-lg bg-bg border border-white/5 p-2.5">
                        <div className="text-[11px] font-mono text-secondary mb-1">ACTUAL OUTPUT</div>
                        <div className="text-primary break-words">{actual}</div>
                      </div>
                    )}

                    {docBlocks.length > 0 && (
                      <div className="rounded-lg bg-elevated/70 border border-white/10 p-2.5 space-y-1">
                        <div className="flex items-center gap-1.5 text-[11px] font-mono text-accent">
                          <FileText className="w-3 h-3" />
                          <span>EXTRACTED DOCUMENT CONTENT</span>
                        </div>
                        <ul className="space-y-1 text-secondary list-disc list-inside">
                          {docBlocks.map((block, bIdx) => (
                            <li key={bIdx} className="truncate" title={block}>
                              {block}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </div>

                {(latency != null || numericF1 != null || entityAcc != null) && (
                  <div className="grid grid-cols-3 gap-2 pt-3 border-t border-white/10 text-xs">
                    {latency != null && !Number.isNaN(latency) && (
                      <div>
                        <div className="text-[11px] text-secondary">Latency</div>
                        <div className="font-mono text-primary">{Math.round(latency)} ms</div>
                      </div>
                    )}
                    {numericF1 != null && !Number.isNaN(numericF1) && (
                      <div>
                        <div className="text-[11px] text-secondary">Numeric F1</div>
                        <div className="font-mono text-primary">{formatMetric(numericF1)}</div>
                      </div>
                    )}
                    {entityAcc != null && !Number.isNaN(entityAcc) && (
                      <div>
                        <div className="text-[11px] text-secondary">Entity / Score</div>
                        <div className="font-mono text-primary">{formatMetric(entityAcc)}</div>
                      </div>
                    )}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
