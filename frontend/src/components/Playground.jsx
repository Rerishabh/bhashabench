import React from "react";
import { ArrowRight } from "lucide-react";
import { ModeBadge } from "./Badges";
import IntegrationsExplorer from "./IntegrationsExplorer";

export default function Playground({
  summary,
  integrations,
  voiceAgentsData,
  shootoutData,
  onNavigateVoiceLab,
}) {
  const [selectedProduct, setSelectedProduct] = React.useState("all");

  const openTranslationDocs = () => {
    setSelectedProduct("mayura");
    const el = document.getElementById("integrations-explorer");
    if (el) el.scrollIntoView({ behavior: "smooth" });
  };

  const vaEvidence = voiceAgentsData?.evidence || {};
  const shootoutAggs = shootoutData?.aggregates || [];

  return (
    <div className="space-y-6">
      {/* Hero */}
      <section className="text-center mx-auto max-w-4xl py-6 sm:py-8 space-y-4">
        <h1 className="font-display text-5xl sm:text-6xl font-normal tracking-tight text-[#F5F3EE] leading-[1.08]">
          <span className="block">Benchmark Indic AI</span>
          <span className="block italic text-[#E6B85C]">before you ship it.</span>
        </h1>
        <p className="text-base sm:text-lg text-[#A4A9B3] max-w-2xl mx-auto leading-relaxed">
          Evaluate Indian-language speech, translation, and numeric reliability.
        </p>
      </section>

      {/* Three prominent interactive sample cards */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-semibold text-primary">Featured Evidence Scenarios</h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {/* Card 1: Hindi Voice Agent */}
          <button
            type="button"
            onClick={() => onNavigateVoiceLab("call-trace")}
            className="w-full text-left rounded-xl p-5 flex flex-col justify-between gap-4 group cursor-pointer transition-all duration-200 border border-white/15 bg-[#151921] hover:border-[#E6B85C]/60 hover:bg-[#1A1F2A] hover:-translate-y-0.5 hover:shadow-lg hover:shadow-black/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#E6B85C] focus-visible:ring-offset-2 focus-visible:ring-offset-[#0D1017]"
          >
            <div className="space-y-3">
              <div className="flex items-start justify-between gap-3">
                <h3 className="text-base font-semibold text-primary group-hover:text-[#E6B85C] transition-colors">
                  Hindi Voice Agent
                </h3>
                <ModeBadge mode="live" />
              </div>
              <p className="text-xs text-secondary leading-relaxed">
                Synthetic CALL-mode session with 4.5 s leading silence, captured transcripts, event
                trace, and Hindi number-word normalization.
              </p>
              <div className="rounded-lg bg-bg border border-white/5 p-2.5 text-xs space-y-1">
                <div className="text-secondary truncate">
                  <span className="font-mono text-[11px] text-primary">User:</span>{" "}
                  {vaEvidence.user_transcript || "—"}
                </div>
                <div className="text-secondary truncate">
                  <span className="font-mono text-[11px] text-accent">Agent:</span>{" "}
                  {vaEvidence.agent_transcript || "—"}
                </div>
              </div>
            </div>
            <div className="flex items-center justify-between text-xs font-medium bg-[#E6B85C]/10 border border-[#E6B85C]/25 text-[#E6B85C] group-hover:bg-[#E6B85C]/20 group-hover:border-[#E6B85C]/50 rounded-lg px-3.5 py-2 transition-colors">
              <span>Inspect CALL trace &amp; normalization</span>
              <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
            </div>
          </button>

          {/* Card 2: Three-Way TTS Shootout */}
          <button
            type="button"
            onClick={() => onNavigateVoiceLab("tts-shootout")}
            className="w-full text-left rounded-xl p-5 flex flex-col justify-between gap-4 group cursor-pointer transition-all duration-200 border border-white/15 bg-[#151921] hover:border-[#E6B85C]/60 hover:bg-[#1A1F2A] hover:-translate-y-0.5 hover:shadow-lg hover:shadow-black/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#E6B85C] focus-visible:ring-offset-2 focus-visible:ring-offset-[#0D1017]"
          >
            <div className="space-y-3">
              <div className="flex items-start justify-between gap-3">
                <h3 className="text-base font-semibold text-primary group-hover:text-[#E6B85C] transition-colors">
                  Three-Way TTS Shootout
                </h3>
                <ModeBadge mode="live" />
              </div>
              <p className="text-xs text-secondary leading-relaxed">
                Side-by-side latency, CER, WER, and playable WAV outputs across Bulbul v3, Bulbul
                v4-flash, and Sarvam&apos;s latest early-access TTS model.
              </p>
              <div className="grid grid-cols-3 gap-1.5 text-[11px] font-mono">
                {shootoutAggs.map((a) => (
                  <div key={a.model} className="rounded bg-bg border border-white/5 p-1.5 text-center">
                    <div className="text-secondary truncate">
                      {a.model === "sarvam-latest-tts" ? "latest-tts" : a.model}
                    </div>
                    <div className="text-primary font-medium">{Math.round(a.median_latency_ms)} ms</div>
                  </div>
                ))}
              </div>
            </div>
            <div className="flex items-center justify-between text-xs font-medium bg-[#E6B85C]/10 border border-[#E6B85C]/25 text-[#E6B85C] group-hover:bg-[#E6B85C]/20 group-hover:border-[#E6B85C]/50 rounded-lg px-3.5 py-2 transition-colors">
              <span>Open Voice Lab audio studio</span>
              <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
            </div>
          </button>

          {/* Card 3: Translation & Document Evaluation */}
          <button
            type="button"
            onClick={openTranslationDocs}
            className="w-full text-left rounded-xl p-5 flex flex-col justify-between gap-4 group cursor-pointer transition-all duration-200 border border-white/15 bg-[#151921] hover:border-[#E6B85C]/60 hover:bg-[#1A1F2A] hover:-translate-y-0.5 hover:shadow-lg hover:shadow-black/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#E6B85C] focus-visible:ring-offset-2 focus-visible:ring-offset-[#0D1017]"
          >
            <div className="space-y-3">
              <div className="flex items-start justify-between gap-3">
                <h3 className="text-base font-semibold text-primary group-hover:text-[#E6B85C] transition-colors">
                  Translation &amp; Document Evaluation
                </h3>
                <div className="flex items-center gap-1 shrink-0">
                  <ModeBadge mode="live" />
                  <ModeBadge mode="offline_fixture" />
                </div>
              </div>
              <p className="text-xs text-secondary leading-relaxed">
                Inspect Mayura translation numeric preservation, Document AI OCR/extraction blocks,
                and Sarvam Prism structured decisions.
              </p>
              <div className="flex flex-wrap gap-1.5 text-[11px] font-mono">
                <span className="px-2 py-0.5 rounded bg-bg border border-white/5 text-secondary">Mayura</span>
                <span className="px-2 py-0.5 rounded bg-bg border border-white/5 text-secondary">Document AI</span>
                <span className="px-2 py-0.5 rounded bg-bg border border-white/5 text-secondary">Prism</span>
                <span className="px-2 py-0.5 rounded bg-bg border border-white/5 text-secondary">105B</span>
              </div>
            </div>
            <div className="flex items-center justify-between text-xs font-medium bg-[#E6B85C]/10 border border-[#E6B85C]/25 text-[#E6B85C] group-hover:bg-[#E6B85C]/20 group-hover:border-[#E6B85C]/50 rounded-lg px-3.5 py-2 transition-colors">
              <span>Browse integration evidence</span>
              <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
            </div>
          </button>
        </div>
      </section>

      {/* Section 8: Text, Translation & Document Evaluation */}
      <IntegrationsExplorer
        integrations={integrations}
        initialProductFilter={selectedProduct}
      />
    </div>
  );
}
