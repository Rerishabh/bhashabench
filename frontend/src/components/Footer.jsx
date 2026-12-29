import React from "react";

const EXPLORE_LINKS = [
  { id: "playground", label: "Playground" },
  { id: "voice_lab", label: "Voice Lab" },
  { id: "content_studio", label: "Content Studio" },
  { id: "beta_findings", label: "Beta Findings" },
];

export default function Footer({ onSelectTab }) {
  return (
    <footer className="border-t border-white/10 bg-surface/60 mt-16">
      <div className="w-full max-w-[1440px] mx-auto px-6 lg:px-10 py-10">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8 pb-8">
          {/* Left column: brand lockup + tagline */}
          <div className="space-y-3">
            <div className="flex items-center">
              <svg
                width="22"
                height="22"
                viewBox="0 0 22 22"
                fill="none"
                xmlns="http://www.w3.org/2000/svg"
                className="mr-2.5 shrink-0 text-[#E6B85C]"
                aria-hidden="true"
              >
                <rect x="2" y="11" width="3" height="8" rx="1" fill="currentColor" />
                <rect x="7" y="6" width="3" height="13" rx="1" fill="currentColor" />
                <rect x="12" y="3" width="3" height="16" rx="1" fill="currentColor" />
                <rect x="17" y="8" width="3" height="11" rx="1" fill="currentColor" />
              </svg>
              <span className="text-xl font-semibold tracking-tight text-[#F5F3EE]">
                BhashaBench
              </span>
              <span className="h-5 w-px bg-white/15 mx-2.5" aria-hidden="true" />
              <span className="text-lg font-normal text-[#A4A9B3] leading-none">
                भाषा
              </span>
            </div>
            <p className="text-xs text-secondary leading-relaxed">
              Deterministic evaluation for Indian-language AI.
            </p>
          </div>

          {/* Middle column: Explore */}
          <div className="space-y-2.5">
            <div className="text-xs font-mono uppercase tracking-wider text-secondary">
              Explore
            </div>
            <ul className="space-y-1.5 text-sm">
              {EXPLORE_LINKS.map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => onSelectTab?.(item.id)}
                    className="text-primary hover:text-accent transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent rounded"
                  >
                    {item.label}
                  </button>
                </li>
              ))}
            </ul>
          </div>

          {/* Right column: Project */}
          <div className="space-y-2.5">
            <div className="text-xs font-mono uppercase tracking-wider text-secondary">
              Project
            </div>
            <ul className="space-y-1.5 text-sm">
              <li>
                <a
                  href="https://github.com/Rerishabh/bhashabench"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-primary hover:text-accent transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent rounded"
                >
                  GitHub ↗
                </a>
              </li>
              <li>
                <a
                  href="https://github.com/Rerishabh/bhashabench#readme"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-primary hover:text-accent transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent rounded"
                >
                  Documentation ↗
                </a>
              </li>
            </ul>
          </div>
        </div>

        <div className="border-t border-white/10 pt-6 text-xs text-secondary">
          © 2026 BhashaBench · Made in India · Built with Sarvam AI
        </div>
      </div>
    </footer>
  );
}
