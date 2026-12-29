import React from "react";
import {
  ArrowRightLeft,
  CheckCircle2,
  Clock,
  Filter,
  Volume2,
} from "lucide-react";
import { ModeBadge, StatusBadge, formatMetric } from "./Badges";

const MODEL_DISPLAY = {
  "bulbul:v3": "Bulbul v3",
  "bulbul:v4-flash": "Bulbul v4-flash",
  "sarvam-latest-tts": "Sarvam's latest early-access TTS model",
};

const LANGUAGE_NAMES = {
  "hi-IN": "Hindi",
  "bn-IN": "Bengali",
  "ta-IN": "Tamil",
  "te-IN": "Telugu",
  "mr-IN": "Marathi",
  "gu-IN": "Gujarati",
  "kn-IN": "Kannada",
  "ml-IN": "Malayalam",
  "pa-IN": "Punjabi",
  "od-IN": "Odia",
};

function pilotRowStatus(row) {
  if (!row.speaker_verified) return "skipped";
  return row.tts_ok && row.stt_ok ? "passed" : "failed";
}

export default function VoiceLab({ shootoutData, pilotData, voiceAgentsData, focusSection }) {
  const prompts = shootoutData?.prompts || [];
  const [selectedPromptId, setSelectedPromptId] = React.useState(prompts[0]?.id || "");
  const [langFilter, setLangFilter] = React.useState("all");
  const [modelFilter, setModelFilter] = React.useState("all");
  const [pilotExpanded, setPilotExpanded] = React.useState(false);
  const [normMode, setNormMode] = React.useState("normalized");

  React.useEffect(() => {
    if (!selectedPromptId && prompts.length > 0) {
      setSelectedPromptId(prompts[0].id);
    }
  }, [prompts, selectedPromptId]);

  React.useEffect(() => {
    if (focusSection) {
      const el = document.getElementById(focusSection);
      if (el) el.scrollIntoView({ behavior: "smooth" });
    }
  }, [focusSection]);

  const byModel = shootoutData?.summary?.by_model || [];
  const runs = shootoutData?.runs || [];
  const activePrompt = prompts.find((p) => p.id === selectedPromptId) || prompts[0];

  const pilotLanguages = React.useMemo(
    () => ["all", ...Array.from(new Set((pilotData || []).map((r) => r.language)))],
    [pilotData]
  );
  const pilotModels = React.useMemo(
    () => ["all", ...Array.from(new Set((pilotData || []).map((r) => r.model)))],
    [pilotData]
  );

  React.useEffect(() => {
    setPilotExpanded(false);
  }, [langFilter, modelFilter]);

  const pilotTotal = (pilotData || []).length;
  const pilotPassed = React.useMemo(
    () => (pilotData || []).filter((r) => pilotRowStatus(r) === "passed").length,
    [pilotData]
  );

  const filteredPilot = React.useMemo(() => {
    return (pilotData || []).filter((r) => {
      if (langFilter !== "all" && r.language !== langFilter) return false;
      if (modelFilter !== "all" && r.model !== modelFilter) return false;
      return true;
    });
  }, [pilotData, langFilter, modelFilter]);

  const visiblePilot = pilotExpanded ? filteredPilot : filteredPilot.slice(0, 6);

  const vaRecord = voiceAgentsData?.record || {};
  const vaEvidence = voiceAgentsData?.evidence || {};
  const vaMeta = vaEvidence.metadata || {};
  const hasVaError = Boolean(vaEvidence.error && String(vaEvidence.error).trim());
  const vaEvents = vaMeta.events || [];
  const keyEvents = vaEvents.filter((e) =>
    ["call_audio.started", "call_audio.speech_started", "call_audio.completed", "disconnected"].includes(e.type)
  );

  return (
    <div className="space-y-14">
      {/* A. Three-Way TTS Shootout */}
      <section id="tts-shootout" className="space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <h2 className="text-2xl font-semibold text-primary">Three-Way TTS Shootout</h2>
            <p className="text-sm text-secondary mt-0.5">
              Bulbul v3, v4-flash, and early-access TTS with Saaras STT scoring.
            </p>
          </div>
          <ModeBadge mode="live" />
        </div>

        {/* Prompt selector */}
        {prompts.length > 0 && (
          <div className="rounded-xl bg-surface border border-white/10 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="text-[11px] font-mono uppercase text-secondary">Active Prompt ({activePrompt?.category})</div>
              <div className="text-sm text-primary font-medium">{activePrompt?.text}</div>
            </div>
            <select
              value={selectedPromptId}
              onChange={(e) => setSelectedPromptId(e.target.value)}
              className="rounded-lg bg-bg border border-white/15 px-3 py-2 text-xs font-mono text-primary focus:outline-none focus:border-accent shrink-0"
              aria-label="Select TTS prompt"
            >
              {prompts.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.id} ({p.category})
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Three studio cards */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          {byModel.map((agg) => {
            const run =
              runs.find(
                (r) => r.model === agg.model && r.prompt_id === selectedPromptId && r.repeat_index === 1
              ) || runs.find((r) => r.model === agg.model && r.repeat_index === 1);

            const displayName = MODEL_DISPLAY[agg.model] || agg.model;
            const isEarlyAccess = agg.model === "sarvam-latest-tts";

            return (
              <article
                key={agg.model}
                className={`rounded-2xl bg-surface border p-5 flex flex-col justify-between gap-5 ${
                  isEarlyAccess ? "border-accent/40 bg-gradient-to-b from-surface to-elevated/50" : "border-white/10"
                }`}
              >
                <div className="space-y-4">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-base font-semibold text-primary">{displayName}</div>
                      <div className="text-xs font-mono text-secondary mt-0.5">
                        {agg.model} · hi-IN
                      </div>
                    </div>
                    <span className="px-2 py-0.5 rounded bg-elevated border border-white/10 text-[11px] font-mono text-success">
                      {agg.success_count}/{agg.count} ok
                    </span>
                  </div>

                  {/* Audio player */}
                  <div className="rounded-xl bg-bg border border-white/10 p-3 space-y-2">
                    <div className="flex items-center justify-between text-[11px] font-mono text-secondary">
                      <span className="inline-flex items-center gap-1.5 text-accent">
                        <Volume2 className="w-3.5 h-3.5" />
                        <span>Repeat #1 WAV ({run?.speaker || "speaker"})</span>
                      </span>
                      <span>{run?.latency_ms ? `${Math.round(run.latency_ms)} ms` : "Not evaluated"}</span>
                    </div>
                    {run?.audio_url ? (
                      <audio controls preload="none" src={run.audio_url} className="w-full h-9" />
                    ) : (
                      <div className="text-xs text-secondary italic">Audio clip not exported</div>
                    )}
                  </div>

                  {/* Prompt & Transcript */}
                  <div className="space-y-1.5 text-xs">
                    <div className="text-[11px] font-mono text-secondary">STT ROUND-TRIP TRANSCRIPT</div>
                    <div className="rounded-lg bg-bg/70 border border-white/5 p-2.5 text-primary min-h-[3.25rem]">
                      {run?.transcript || "Not evaluated"}
                    </div>
                  </div>
                </div>

                {/* Latency & Accuracy metrics */}
                <div className="grid grid-cols-3 gap-2.5 pt-4 border-t border-white/10 text-xs">
                  <div>
                    <div className="text-[11px] text-secondary">Mean</div>
                    <div className="font-mono text-primary font-medium">
                      {agg.mean_latency_ms != null ? `${Math.round(agg.mean_latency_ms)} ms` : "Not evaluated"}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-secondary">Median</div>
                    <div className="font-mono text-accent font-medium">
                      {agg.median_latency_ms != null ? `${Math.round(agg.median_latency_ms)} ms` : "Not evaluated"}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-secondary">P95</div>
                    <div className="font-mono text-primary font-medium">
                      {agg.p95_latency_ms != null ? `${Math.round(agg.p95_latency_ms)} ms` : "Not evaluated"}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-secondary">Mean CER</div>
                    <div className="font-mono text-primary">{formatMetric(agg.mean_cer)}</div>
                  </div>
                  <div>
                    <div className="text-[11px] text-secondary">Mean WER</div>
                    <div className="font-mono text-primary">{formatMetric(agg.mean_wer)}</div>
                  </div>
                  <div>
                    <div className="text-[11px] text-secondary">Run CER/WER</div>
                    <div className="font-mono text-primary">
                      {run?.cer != null ? `${run.cer.toFixed(2)}/${run.wer.toFixed(2)}` : "Not evaluated"}
                    </div>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {/* B. Multilingual Audio Explorer */}
      <section id="multilingual-explorer" className="space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h2 className="text-xl font-semibold text-primary">Multilingual Audio Explorer</h2>
              {pilotTotal > 0 && (
                <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono border bg-success/10 text-success border-success/25">
                  {pilotPassed}/{pilotTotal} passed
                </span>
              )}
              <ModeBadge mode="live" />
            </div>
            <p className="text-sm text-secondary mt-0.5">
              Bulbul v3 vs v4-flash across 9 Indian languages (Hindi in Shootout &amp; CALL trace).
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 bg-surface border border-white/10 rounded-xl p-3.5">
          <label className="space-y-1 text-xs">
            <span className="flex items-center gap-1 text-secondary">
              <Filter className="w-3 h-3 text-accent" /> Language
            </span>
            <select
              value={langFilter}
              onChange={(e) => setLangFilter(e.target.value)}
              className="w-full rounded-lg bg-bg border border-white/10 px-2.5 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
            >
              {pilotLanguages.map((l) => (
                <option key={l} value={l}>
                  {l === "all" ? "All pilot languages (9)" : `${LANGUAGE_NAMES[l] || l} (${l})`}
                </option>
              ))}
            </select>
          </label>
          <label className="space-y-1 text-xs">
            <span className="text-secondary block">Model</span>
            <select
              value={modelFilter}
              onChange={(e) => setModelFilter(e.target.value)}
              className="w-full rounded-lg bg-bg border border-white/10 px-2.5 py-1.5 text-sm text-primary focus:outline-none focus:border-accent"
            >
              {pilotModels.map((m) => (
                <option key={m} value={m}>
                  {m === "all" ? "All models" : MODEL_DISPLAY[m] || m}
                </option>
              ))}
            </select>
          </label>
        </div>

        {filteredPilot.length === 0 ? (
          <div className="rounded-xl bg-surface border border-white/10 p-8 text-center text-sm text-secondary">
            No audio clips match the selected filters.
          </div>
        ) : (
          <>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {visiblePilot.map((row) => (
                <article
                  key={`${row.id}-${row.model}`}
                  className="rounded-xl bg-surface border border-white/10 p-4 flex flex-col justify-between gap-3"
                >
                  <div className="space-y-2.5">
                    <div>
                      <div className="text-sm font-semibold text-primary">
                        {LANGUAGE_NAMES[row.language] || row.language} · {MODEL_DISPLAY[row.model] || row.model}
                      </div>
                      <div className="text-[11px] font-mono text-secondary">
                        {row.language} · speaker: {row.speaker}
                      </div>
                    </div>

                    {row.audio_url ? (
                      <audio controls preload="none" src={row.audio_url} className="w-full h-8" />
                    ) : (
                      <div className="text-xs text-secondary italic">No audio file</div>
                    )}

                    <div className="text-xs space-y-1">
                      <div className="text-secondary line-clamp-2" title={row.prompt}>
                        <span className="font-mono text-[10px] text-primary">PROMPT:</span> {row.prompt}
                      </div>
                      <div className="text-primary line-clamp-2" title={row.transcript}>
                        <span className="font-mono text-[10px] text-accent">STT:</span>{" "}
                        {row.transcript || "Not evaluated"}
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-4 gap-1.5 pt-2.5 border-t border-white/10 text-[11px]">
                    <div>
                      <div className="text-secondary">TTS</div>
                      <div className="font-mono text-primary">
                        {row.tts_latency_ms != null ? `${Math.round(row.tts_latency_ms)}ms` : "Not evaluated"}
                      </div>
                    </div>
                    <div>
                      <div className="text-secondary">CER</div>
                      <div className="font-mono text-primary">{formatMetric(row.cer, 2)}</div>
                    </div>
                    <div>
                      <div className="text-secondary">WER</div>
                      <div className="font-mono text-primary">{formatMetric(row.wer, 2)}</div>
                    </div>
                    <div>
                      <div className="text-secondary">Num F1</div>
                      <div className="font-mono text-accent">{formatMetric(row.numeric?.f1, 2)}</div>
                    </div>
                  </div>
                </article>
              ))}
            </div>

            {filteredPilot.length > 6 && (
              <div className="flex justify-center pt-1">
                <button
                  type="button"
                  onClick={() => setPilotExpanded((v) => !v)}
                  className="px-4 py-2 rounded-lg text-xs font-medium bg-surface hover:bg-elevated border border-white/15 text-primary hover:border-accent/50 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
                >
                  {pilotExpanded ? "Show fewer" : `Show all ${filteredPilot.length} clips`}
                </button>
              </div>
            )}
          </>
        )}
      </section>

      {/* C. Voice Agents CALL Trace */}
      <section id="call-trace" className="space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <h2 className="text-xl font-semibold text-primary">Voice Agents CALL Trace</h2>
            <p className="text-sm text-secondary mt-0.5">
              16 kHz PCM16 streaming session trace and transcript.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <ModeBadge mode={vaRecord.mode || "live"} />
            <StatusBadge status={vaRecord.status || "completed"} />
          </div>
        </div>

        <div className="rounded-2xl bg-surface border border-white/10 p-5 space-y-6">
          {/* Metadata row */}
          <div className={`grid grid-cols-2 sm:grid-cols-3 ${hasVaError ? "lg:grid-cols-6" : "lg:grid-cols-5"} gap-3 text-xs`}>
            <div className="rounded-lg bg-bg border border-white/5 p-2.5">
              <div className="text-[11px] text-secondary">Interaction ID</div>
              <div className="font-mono text-primary truncate mt-0.5" title={vaEvidence.interaction_id}>
                {vaEvidence.interaction_id || "—"}
              </div>
            </div>
            <div className="rounded-lg bg-bg border border-white/5 p-2.5">
              <div className="text-[11px] text-secondary">Interaction Type</div>
              <div className="font-mono text-accent mt-0.5">CALL (16 kHz PCM16)</div>
            </div>
            <div className="rounded-lg bg-bg border border-white/5 p-2.5">
              <div className="text-[11px] text-secondary">Completion</div>
              <div className="font-mono text-primary mt-0.5">{vaEvidence.completion || "—"}</div>
            </div>
            <div className="rounded-lg bg-bg border border-white/5 p-2.5">
              <div className="text-[11px] text-secondary">Close Code</div>
              <div className="font-mono text-success mt-0.5">{vaMeta.close_code ?? "—"}</div>
            </div>
            {hasVaError && (
              <div className="rounded-lg bg-bg border border-danger/25 p-2.5">
                <div className="text-[11px] text-secondary">Error</div>
                <div className="font-mono text-danger mt-0.5">{String(vaEvidence.error)}</div>
              </div>
            )}
            <div className="rounded-lg bg-bg border border-white/5 p-2.5">
              <div className="text-[11px] text-secondary">Session / Latency</div>
              <div className="font-mono text-primary mt-0.5">
                {vaEvidence.session_ms ? `${(vaEvidence.session_ms / 1000).toFixed(1)}s` : "—"} /{" "}
                {vaEvidence.latency_ms ? `${(vaEvidence.latency_ms / 1000).toFixed(1)}s` : "—"}
              </div>
            </div>
          </div>

          {/* Horizontal visual timeline */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-mono text-secondary uppercase">Outgoing Audio &amp; Readiness Timeline</span>
              <span className="text-secondary">
                4.5 s leading silence introduced for server readiness &amp; initial greeting behavior
              </span>
            </div>
            <div className="overflow-x-auto pb-2">
              <div className="min-w-[680px] grid grid-cols-4 gap-2">
                <div className="rounded-lg bg-bg border border-white/10 p-3 space-y-1">
                  <div className="text-[11px] font-mono text-secondary">1. CONNECT</div>
                  <div className="text-xs font-medium text-primary">WebSocket Open</div>
                  <div className="text-[11px] font-mono text-accent">wait_for_connect()</div>
                </div>
                <div className="rounded-lg bg-bg border border-warning/30 p-3 space-y-1">
                  <div className="text-[11px] font-mono text-warning">2. LEADING SILENCE</div>
                  <div className="text-xs font-medium text-primary">4.5 s Zero PCM16</div>
                  <div className="text-[11px] font-mono text-secondary">
                    {vaMeta.leading_silence_chunks_sent ?? 225} silence chunks
                  </div>
                </div>
                <div className="rounded-lg bg-bg border border-accent/40 p-3 space-y-1">
                  <div className="text-[11px] font-mono text-accent">3. USER SPEECH</div>
                  <div className="text-xs font-medium text-primary">4.69 s Synthetic Speech</div>
                  <div className="text-[11px] font-mono text-secondary">
                    {vaMeta.speech_chunks_sent ?? 235} speech chunks
                  </div>
                </div>
                <div className="rounded-lg bg-bg border border-success/30 p-3 space-y-1">
                  <div className="text-[11px] font-mono text-success">4. TRAILING SILENCE</div>
                  <div className="text-xs font-medium text-primary">0.5 s Server VAD</div>
                  <div className="text-[11px] font-mono text-secondary">
                    {vaMeta.trailing_silence_chunks_sent ?? 25} silence chunks
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Key SDK/Adapter Events */}
          <div className="flex flex-wrap items-center gap-2">
            {keyEvents.map((ev, i) => (
              <span
                key={`${ev.type}-${i}`}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-bg border border-white/10 text-xs font-mono text-primary"
              >
                <Clock className="w-3 h-3 text-accent" />
                <span>{ev.type}</span>
                <span className="text-secondary">{ev.at_ms} ms</span>
              </span>
            ))}
          </div>

          {/* Source audio + Transcripts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="rounded-xl bg-bg border border-white/10 p-4 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-secondary">USER TRANSCRIPT (ASR)</span>
                <span className="font-mono text-success">DATE + INR captured</span>
              </div>
              <p className="text-sm text-primary leading-relaxed">{vaEvidence.user_transcript}</p>
              {voiceAgentsData?.audio_url && (
                <div className="pt-2">
                  <audio controls preload="none" src={voiceAgentsData.audio_url} className="w-full h-8" />
                </div>
              )}
            </div>
            <div className="rounded-xl bg-bg border border-accent/25 p-4 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-accent">AGENT TRANSCRIPT (SAMVAAD)</span>
                <span className="font-mono text-secondary">Hindi number words</span>
              </div>
              <p className="text-sm text-primary leading-relaxed">{vaEvidence.agent_transcript}</p>
            </div>
          </div>
        </div>
      </section>

      {/* D. Interactive Hindi Numeric Normalization */}
      <section id="hindi-normalization" className="space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <h2 className="text-xl font-semibold text-primary">
            Hindi Number-Word Normalization
          </h2>

          <div className="inline-flex rounded-lg bg-surface border border-white/10 p-1 self-start">
            <button
              type="button"
              onClick={() => setNormMode("raw")}
              className={`px-3.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
                normMode === "raw"
                  ? "bg-danger/20 text-danger border border-danger/30"
                  : "text-secondary hover:text-primary border border-transparent"
              }`}
            >
              Raw Match (Before)
            </button>
            <button
              type="button"
              onClick={() => setNormMode("normalized")}
              className={`px-3.5 py-1.5 rounded-md text-xs font-medium transition-colors ${
                normMode === "normalized"
                  ? "bg-success/20 text-success border border-success/30"
                  : "text-secondary hover:text-primary border border-transparent"
              }`}
            >
              Normalized Match (After)
            </button>
          </div>
        </div>

        <div className="rounded-2xl bg-surface border border-white/10 p-5 space-y-5">
          {/* Scores */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="rounded-xl bg-bg border border-white/10 p-3">
              <div className="text-[11px] font-mono text-secondary">PRECISION</div>
              <div
                className={`text-2xl font-mono font-semibold mt-1 ${
                  normMode === "normalized" ? "text-success" : "text-danger"
                }`}
              >
                {normMode === "normalized" ? "1.0" : "0.0"}
              </div>
            </div>
            <div className="rounded-xl bg-bg border border-white/10 p-3">
              <div className="text-[11px] font-mono text-secondary">RECALL</div>
              <div
                className={`text-2xl font-mono font-semibold mt-1 ${
                  normMode === "normalized" ? "text-success" : "text-danger"
                }`}
              >
                {normMode === "normalized" ? "1.0" : "0.0"}
              </div>
            </div>
            <div className="rounded-xl bg-bg border border-white/10 p-3">
              <div className="text-[11px] font-mono text-secondary">F1 SCORE</div>
              <div
                className={`text-2xl font-mono font-semibold mt-1 ${
                  normMode === "normalized" ? "text-success" : "text-danger"
                }`}
              >
                {normMode === "normalized" ? "1.0" : "0.0"}
              </div>
            </div>
            <div className="rounded-xl bg-bg border border-white/10 p-3">
              <div className="text-[11px] font-mono text-secondary">EXACT MATCH</div>
              <div
                className={`text-2xl font-mono font-semibold mt-1 ${
                  normMode === "normalized" ? "text-success" : "text-danger"
                }`}
              >
                {normMode === "normalized" ? "True" : "False"}
              </div>
            </div>
          </div>

          {/* Equivalent phrases side by side */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="rounded-xl bg-bg border border-white/10 p-4 flex items-center justify-between gap-3">
              <div>
                <div className="text-[11px] font-mono text-secondary">DATE:12-25</div>
                <div className="mt-1 flex flex-wrap items-center gap-2 text-sm">
                  <span className="px-2 py-0.5 rounded bg-elevated text-primary font-medium">25 दिसंबर</span>
                  <ArrowRightLeft className="w-3.5 h-3.5 text-accent" />
                  <span
                    className={`px-2 py-0.5 rounded font-medium ${
                      normMode === "normalized"
                        ? "bg-success/15 text-success border border-success/30"
                        : "bg-danger/15 text-danger border border-danger/30"
                    }`}
                  >
                    पच्चीस दिसंबर
                  </span>
                </div>
              </div>
              {normMode === "normalized" && <CheckCircle2 className="w-5 h-5 text-success shrink-0" />}
            </div>

            <div className="rounded-xl bg-bg border border-white/10 p-4 flex items-center justify-between gap-3">
              <div>
                <div className="text-[11px] font-mono text-secondary">INR:1499</div>
                <div className="mt-1 flex flex-wrap items-center gap-2 text-sm">
                  <span className="px-2 py-0.5 rounded bg-elevated text-primary font-medium">1499 रुपये</span>
                  <ArrowRightLeft className="w-3.5 h-3.5 text-accent" />
                  <span
                    className={`px-2 py-0.5 rounded font-medium ${
                      normMode === "normalized"
                        ? "bg-success/15 text-success border border-success/30"
                        : "bg-danger/15 text-danger border border-danger/30"
                    }`}
                  >
                    एक हज़ार चार सौ निन्यानवे रुपये
                  </span>
                </div>
              </div>
              {normMode === "normalized" && <CheckCircle2 className="w-5 h-5 text-success shrink-0" />}
            </div>
          </div>

          <p className="text-xs text-secondary leading-relaxed border-t border-white/10 pt-3">
            The original synthetic live CALL session completed once. The 1.0 score was obtained by
            locally re-scoring the saved transcript pair after Hindi number-word normalization was
            implemented. This was not a second live API call, and one synthetic clip does not measure
            production-grade conversational accuracy.
          </p>
        </div>
      </section>
    </div>
  );
}
