import React from "react";
import { CheckCircle2, Download, FileCode2, Filter, Plus, ShieldAlert, Trash2 } from "lucide-react";
import { ModeBadge, StatusBadge } from "./Badges";
import {
  SUPPORTED_CAPABILITIES,
  SUPPORTED_LANGUAGES,
  SUPPORTED_PRODUCTS,
  createEmptyDraft,
  sanitizeExportData,
  validateDraftRecord,
  validateJsonText,
} from "../utils/contentStudio";

const DRAFTS_STORAGE_KEY = "bhashabench-content-drafts";

function loadSavedDrafts() {
  try {
    const raw = window.localStorage.getItem(DRAFTS_STORAGE_KEY);
    if (!raw) return [createEmptyDraft(1)];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) && parsed.length > 0 ? parsed : [createEmptyDraft(1)];
  } catch {
    return [createEmptyDraft(1)];
  }
}

export default function ContentStudio({ integrations = [] }) {
  const [section, setSection] = React.useState("drafts");

  // Evidence browser filters
  const [evLangFilter, setEvLangFilter] = React.useState("all");
  const [evCapFilter, setEvCapFilter] = React.useState("all");
  const [selectedEvidenceIdx, setSelectedEvidenceIdx] = React.useState(0);

  // Local drafts state
  const [drafts, setDrafts] = React.useState(loadSavedDrafts);
  const [activeDraftIdx, setActiveDraftIdx] = React.useState(0);
  const [jsonMode, setJsonMode] = React.useState(false);
  const [rawJson, setRawJson] = React.useState("");
  const [jsonError, setJsonError] = React.useState(null);

  React.useEffect(() => {
    try {
      window.localStorage.setItem(DRAFTS_STORAGE_KEY, JSON.stringify(drafts));
    } catch {
      // Ignore storage errors
    }
  }, [drafts]);

  const activeDraft = drafts[activeDraftIdx] || drafts[0] || createEmptyDraft(1);

  React.useEffect(() => {
    if (!jsonMode) {
      setRawJson(JSON.stringify(activeDraft, null, 2));
      setJsonError(null);
    }
  }, [activeDraft, jsonMode]);

  const evidenceLanguages = React.useMemo(
    () => ["all", ...Array.from(new Set(integrations.map((r) => r.language || "N/A"))).sort()],
    [integrations]
  );
  const evidenceCapabilities = React.useMemo(
    () => ["all", ...Array.from(new Set(integrations.map((r) => r.capability))).sort()],
    [integrations]
  );

  const filteredEvidence = React.useMemo(() => {
    return integrations.filter((r) => {
      if (evLangFilter !== "all" && (r.language || "N/A") !== evLangFilter) return false;
      if (evCapFilter !== "all" && r.capability !== evCapFilter) return false;
      return true;
    });
  }, [integrations, evLangFilter, evCapFilter]);

  const selectedEvidence = filteredEvidence[selectedEvidenceIdx] || filteredEvidence[0] || null;

  const updateActiveDraft = (patch) => {
    setDrafts((prev) =>
      prev.map((d, idx) =>
        idx === activeDraftIdx
          ? {
              ...d,
              ...patch,
              prompt_status: "draft",
              native_reviewer_verified: false,
              status: "draft",
              metrics: {},
            }
          : d
      )
    );
  };

  const handleAddDraft = () => {
    const next = createEmptyDraft(drafts.length + 1);
    setDrafts((prev) => [...prev, next]);
    setActiveDraftIdx(drafts.length);
    setJsonMode(false);
  };

  const handleDeleteDraft = (idx) => {
    if (drafts.length <= 1) return;
    setDrafts((prev) => prev.filter((_, i) => i !== idx));
    setActiveDraftIdx((prevIdx) => (prevIdx >= idx && prevIdx > 0 ? prevIdx - 1 : 0));
  };

  const handleRawJsonChange = (text) => {
    setRawJson(text);
    const res = validateJsonText(text);
    if (!res.ok) {
      setJsonError(res.error);
      return;
    }
    setJsonError(null);
    setDrafts((prev) => prev.map((d, idx) => (idx === activeDraftIdx ? res.value : d)));
  };

  const validationErrors = React.useMemo(() => {
    if (jsonMode && jsonError) return [`Invalid JSON: ${jsonError}`];
    return validateDraftRecord(activeDraft);
  }, [activeDraft, jsonMode, jsonError]);

  const sanitizedExport = React.useMemo(() => sanitizeExportData(activeDraft), [activeDraft]);
  const isValid = validationErrors.length === 0;

  const handleDownloadDraft = () => {
    if (!isValid) return;
    const blob = new Blob([JSON.stringify(sanitizedExport.data, null, 2) + "\n"], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${sanitizedExport.data.input_id || "draft"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8">
      {/* Header + Sub-switcher */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold text-primary">Content Studio</h2>
          <p className="text-sm text-secondary mt-0.5">
            Prepare, validate, and sanitize unreviewed local drafts separately from read-only evaluation evidence.
          </p>
        </div>

        <div className="inline-flex rounded-lg bg-surface border border-white/10 p-1 self-start">
          <button
            type="button"
            onClick={() => setSection("drafts")}
            className={`px-3.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
              section === "drafts"
                ? "bg-elevated text-accent border border-accent/30"
                : "text-secondary hover:text-primary border border-transparent"
            }`}
          >
            Drafts (Unreviewed)
          </button>
          <button
            type="button"
            onClick={() => setSection("evidence")}
            className={`px-3.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
              section === "evidence"
                ? "bg-elevated text-accent border border-accent/30"
                : "text-secondary hover:text-primary border border-transparent"
            }`}
          >
            Evidence (Read-Only · {integrations.length})
          </button>
        </div>
      </div>

      {section === "drafts" ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Draft list + Editor */}
          <div className="lg:col-span-7 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                {drafts.map((d, idx) => (
                  <div key={`${d.input_id}-${idx}`} className="inline-flex items-center">
                    <button
                      type="button"
                      onClick={() => setActiveDraftIdx(idx)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition-colors ${
                        idx === activeDraftIdx
                          ? "bg-elevated text-accent border-accent/40"
                          : "bg-surface text-secondary border-white/10 hover:text-primary"
                      }`}
                    >
                      {d.input_id || `draft_${idx + 1}`}
                    </button>
                    {drafts.length > 1 && (
                      <button
                        type="button"
                        onClick={() => handleDeleteDraft(idx)}
                        aria-label={`Delete ${d.input_id}`}
                        className="ml-1 p-1 text-secondary hover:text-danger"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                ))}
                <button
                  type="button"
                  onClick={handleAddDraft}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-surface hover:bg-elevated border border-white/10 text-primary"
                >
                  <Plus className="w-3.5 h-3.5 text-accent" />
                  New Draft
                </button>
              </div>

              <button
                type="button"
                onClick={() => setJsonMode((v) => !v)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-mono bg-surface border border-white/10 text-secondary hover:text-primary"
              >
                <FileCode2 className="w-3.5 h-3.5 text-accent" />
                {jsonMode ? "Form Editor" : "Raw JSON"}
              </button>
            </div>

            <div className="rounded-xl bg-surface border border-white/10 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-white/10 text-xs">
                <div className="flex items-center gap-2">
                  <span className="px-2 py-0.5 rounded font-mono bg-warning/15 text-warning border border-warning/30">
                    DRAFT · UNREVIEWED
                  </span>
                  <span className="font-mono text-secondary">
                    Stored in browser localStorage only
                  </span>
                </div>
                <span className="font-mono text-[11px] text-secondary">
                  mode: {activeDraft.mode}
                </span>
              </div>

              {jsonMode ? (
                <div className="space-y-2">
                  <textarea
                    value={rawJson}
                    onChange={(e) => handleRawJsonChange(e.target.value)}
                    rows={16}
                    spellCheck={false}
                    className="w-full rounded-lg bg-bg border border-white/10 p-3 text-xs font-mono text-primary focus:outline-none focus:border-accent"
                  />
                </div>
              ) : (
                <div className="space-y-3 text-xs">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <label className="space-y-1">
                      <span className="text-secondary block">Input ID</span>
                      <input
                        type="text"
                        value={activeDraft.input_id || ""}
                        onChange={(e) => updateActiveDraft({ input_id: e.target.value })}
                        className="w-full rounded-lg bg-bg border border-white/10 px-3 py-1.5 text-sm font-mono text-primary focus:outline-none focus:border-accent"
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-secondary block">Language</span>
                      <select
                        value={activeDraft.language || ""}
                        onChange={(e) => updateActiveDraft({ language: e.target.value })}
                        className="w-full rounded-lg bg-bg border border-white/10 px-3 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
                      >
                        {SUPPORTED_LANGUAGES.map((l) => (
                          <option key={l} value={l}>
                            {l}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-secondary block">Product</span>
                      <select
                        value={activeDraft.product || ""}
                        onChange={(e) => updateActiveDraft({ product: e.target.value })}
                        className="w-full rounded-lg bg-bg border border-white/10 px-3 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
                      >
                        {SUPPORTED_PRODUCTS.map((p) => (
                          <option key={p} value={p}>
                            {p}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="space-y-1">
                      <span className="text-secondary block">Capability</span>
                      <select
                        value={activeDraft.capability || ""}
                        onChange={(e) => updateActiveDraft({ capability: e.target.value })}
                        className="w-full rounded-lg bg-bg border border-white/10 px-3 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
                      >
                        {SUPPORTED_CAPABILITIES.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>

                  <label className="space-y-1 block">
                    <span className="text-secondary block">Input Text / Prompt</span>
                    <textarea
                      rows={3}
                      value={activeDraft.input || ""}
                      onChange={(e) => updateActiveDraft({ input: e.target.value })}
                      placeholder="Enter multilingual input text..."
                      className="w-full rounded-lg bg-bg border border-white/10 px-3 py-2 text-sm text-primary focus:outline-none focus:border-accent"
                    />
                  </label>

                  <label className="space-y-1 block">
                    <span className="text-secondary block">Expected Output / Reference</span>
                    <textarea
                      rows={3}
                      value={activeDraft.expected_output || ""}
                      onChange={(e) => updateActiveDraft({ expected_output: e.target.value })}
                      placeholder="Enter expected reference output..."
                      className="w-full rounded-lg bg-bg border border-white/10 px-3 py-2 text-sm text-primary focus:outline-none focus:border-accent"
                    />
                  </label>
                </div>
              )}
            </div>
          </div>

          {/* Validation & Sanitized Export Preview */}
          <div className="lg:col-span-5 space-y-4">
            <div className="rounded-xl bg-surface border border-white/10 p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-primary">Schema Validation &amp; Export</h3>
                {isValid ? (
                  <span className="inline-flex items-center gap-1 text-xs font-mono text-success">
                    <CheckCircle2 className="w-4 h-4" /> Valid Draft
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-xs font-mono text-danger">
                    <ShieldAlert className="w-4 h-4" /> {validationErrors.length} issue(s)
                  </span>
                )}
              </div>

              {!isValid && (
                <ul className="rounded-lg bg-danger/10 border border-danger/25 p-3 space-y-1 text-xs text-danger list-disc list-inside">
                  {validationErrors.map((err, i) => (
                    <li key={i}>{err}</li>
                  ))}
                </ul>
              )}

              {sanitizedExport.sanitized && (
                <div className="rounded-lg bg-warning/10 border border-warning/25 p-3 text-xs text-warning space-y-1">
                  <div className="font-medium">
                    Export sanitized ({sanitizedExport.redactionCount} redaction(s))
                  </div>
                  <div className="font-mono text-[11px]">
                    Stripped: {sanitizedExport.reasons.join(", ")}
                  </div>
                </div>
              )}

              <div className="space-y-1.5">
                <div className="text-[11px] font-mono text-secondary">SANITIZED EXPORT PREVIEW</div>
                <pre className="rounded-lg bg-bg border border-white/5 p-3 text-[11px] font-mono text-primary overflow-x-auto max-h-72">
                  {JSON.stringify(sanitizedExport.data, null, 2)}
                </pre>
              </div>

              <button
                type="button"
                disabled={!isValid}
                onClick={handleDownloadDraft}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg text-xs font-medium bg-accent text-bg hover:bg-accent/90 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                <Download className="w-4 h-4" />
                Download Validated JSON
              </button>
            </div>
          </div>
        </div>
      ) : (
        /* Read-Only Evidence Browser */
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 bg-surface border border-white/10 rounded-xl p-3.5">
            <label className="space-y-1 text-xs">
              <span className="flex items-center gap-1 text-secondary">
                <Filter className="w-3 h-3 text-accent" /> Language
              </span>
              <select
                value={evLangFilter}
                onChange={(e) => {
                  setEvLangFilter(e.target.value);
                  setSelectedEvidenceIdx(0);
                }}
                className="w-full rounded-lg bg-bg border border-white/10 px-2.5 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
              >
                {evidenceLanguages.map((l) => (
                  <option key={l} value={l}>
                    {l === "all" ? "All languages" : l}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1 text-xs">
              <span className="text-secondary block">Capability</span>
              <select
                value={evCapFilter}
                onChange={(e) => {
                  setEvCapFilter(e.target.value);
                  setSelectedEvidenceIdx(0);
                }}
                className="w-full rounded-lg bg-bg border border-white/10 px-2.5 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
              >
                {evidenceCapabilities.map((c) => (
                  <option key={c} value={c}>
                    {c === "all" ? "All capabilities" : c}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-5 space-y-2 max-h-[540px] overflow-y-auto pr-1">
              {filteredEvidence.map((rec, idx) => (
                <button
                  key={`${rec.source_file}-${rec.input_id}-${idx}`}
                  type="button"
                  onClick={() => setSelectedEvidenceIdx(idx)}
                  className={`w-full text-left rounded-xl p-3.5 border transition-colors ${
                    idx === selectedEvidenceIdx
                      ? "bg-elevated border-accent/50"
                      : "bg-surface border-white/10 hover:border-white/20"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-primary">
                      {rec.product} · {rec.capability}
                    </span>
                    <ModeBadge mode={rec.mode} />
                  </div>
                  <div className="text-xs font-mono text-secondary mt-1">
                    {rec.input_id} · {rec.language || "N/A"} · {rec.status}
                  </div>
                </button>
              ))}
            </div>

            <div className="lg:col-span-7">
              {selectedEvidence ? (
                <div className="rounded-xl bg-surface border border-white/10 p-5 space-y-4">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <h3 className="text-base font-semibold text-primary">
                        {selectedEvidence.product} · {selectedEvidence.input_id}
                      </h3>
                      <div className="text-xs font-mono text-secondary">
                        Read-only evidence · {selectedEvidence.evaluation_type}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <ModeBadge mode={selectedEvidence.mode} />
                      <StatusBadge status={selectedEvidence.status} />
                    </div>
                  </div>

                  <div className="space-y-2 text-xs">
                    {(selectedEvidence.evidence?.reference ||
                      selectedEvidence.evidence?.expected_text ||
                      selectedEvidence.evidence?.source_text) && (
                      <div className="rounded-lg bg-bg border border-white/5 p-3">
                        <div className="text-[11px] font-mono text-secondary mb-1">
                          EXPECTED / SOURCE OUTPUT
                        </div>
                        <div className="text-primary break-words">
                          {selectedEvidence.evidence?.expected_text ||
                            selectedEvidence.evidence?.reference ||
                            selectedEvidence.evidence?.source_text}
                        </div>
                      </div>
                    )}

                    <div className="rounded-lg bg-bg border border-white/5 p-3">
                      <div className="text-[11px] font-mono text-secondary mb-1">
                        EVALUATION METADATA &amp; METRICS
                      </div>
                      <pre className="text-[11px] font-mono text-primary overflow-x-auto max-h-64">
                        {JSON.stringify(
                          {
                            mode: selectedEvidence.mode,
                            status: selectedEvidence.status,
                            language: selectedEvidence.language,
                            capability: selectedEvidence.capability,
                            metrics: selectedEvidence.metrics,
                          },
                          null,
                          2
                        )}
                      </pre>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="rounded-xl bg-surface border border-white/10 p-8 text-center text-sm text-secondary">
                  No matching evidence records.
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
