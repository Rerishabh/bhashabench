import React from "react";
import { createPortal } from "react-dom";
import { Languages, Menu, Moon, Sun, X } from "lucide-react";

const TABS = [
  { id: "playground", label: "Playground" },
  { id: "voice_lab", label: "Voice Lab" },
  { id: "content_studio", label: "Content Studio" },
  { id: "beta_findings", label: "Beta Findings" },
];

export default function Navbar({ activeTab, onSelectTab, theme = "dark", onToggleTheme }) {
  const [mobileOpen, setMobileOpen] = React.useState(false);
  const [languagesOpen, setLanguagesOpen] = React.useState(false);
  const closeButtonRef = React.useRef(null);

  React.useEffect(() => {
    if (!languagesOpen) return undefined;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeButtonRef.current?.focus();

    const handleKeyDown = (e) => {
      if (e.key === "Escape") {
        setLanguagesOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [languagesOpen]);

  return (
    <header className="sticky top-0 z-40 border-b border-white/10 bg-bg/90 backdrop-blur-md">
      <div className="w-full max-w-[1440px] mx-auto px-6 lg:px-10 h-16 flex items-center justify-between gap-4">
        <button
          type="button"
          onClick={() => onSelectTab("playground")}
          className="flex items-center text-left focus:outline-none group"
        >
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
          <span className="text-xl font-semibold tracking-tight text-[#F5F3EE] group-hover:text-[#E6B85C] transition-colors">
            BhashaBench
          </span>
          <span className="h-5 w-px bg-white/15 mx-2.5" aria-hidden="true" />
          <span className="text-lg font-normal text-[#A4A9B3] leading-none">
            भाषा
          </span>
        </button>

        <nav className="hidden md:flex items-center gap-1 bg-surface border border-white/10 rounded-lg p-1">
          {TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onSelectTab(tab.id)}
                className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${
                  active
                    ? "bg-elevated text-accent border border-accent/30 shadow-sm"
                    : "text-secondary hover:text-primary border border-transparent"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>

        <div className="hidden md:flex items-center gap-2">
          <button
            type="button"
            onClick={() => setLanguagesOpen(true)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-surface border border-white/10 text-secondary cursor-pointer hover:border-[#E6B85C]/50 hover:text-[#F5F3EE] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#E6B85C]"
          >
            <Languages className="w-3.5 h-3.5 text-accent" />
            10 Languages
          </button>
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label="Toggle color theme"
            className="w-8 h-8 inline-flex items-center justify-center rounded-full bg-surface border border-white/10 text-secondary cursor-pointer hover:border-[#E6B85C]/50 hover:text-[#F5F3EE] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#E6B85C]"
          >
            {theme === "dark" ? (
              <Sun className="w-4 h-4 text-accent" />
            ) : (
              <Moon className="w-4 h-4 text-accent" />
            )}
          </button>
        </div>

        <button
          type="button"
          onClick={() => setMobileOpen((v) => !v)}
          className="md:hidden p-2 rounded-md bg-surface border border-white/10 text-secondary hover:text-primary"
          aria-label="Toggle navigation"
        >
          {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>
      </div>

      {mobileOpen && (
        <div className="md:hidden border-t border-white/10 bg-surface px-4 py-3 space-y-3">
          <div className="flex flex-col gap-1">
            {TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  onSelectTab(tab.id);
                  setMobileOpen(false);
                }}
                className={`w-full text-left px-3 py-2 rounded-md text-sm font-medium ${
                  activeTab === tab.id ? "bg-elevated text-accent" : "text-secondary hover:text-primary"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-white/10">
            <button
              type="button"
              onClick={() => {
                setMobileOpen(false);
                setLanguagesOpen(true);
              }}
              className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs bg-elevated border border-white/10 text-secondary cursor-pointer hover:border-[#E6B85C]/50 hover:text-[#F5F3EE] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#E6B85C]"
            >
              <Languages className="w-3.5 h-3.5 text-accent" /> 10 Languages
            </button>
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label="Toggle color theme"
              className="w-7 h-7 inline-flex items-center justify-center rounded-full bg-elevated border border-white/10 text-secondary cursor-pointer hover:border-[#E6B85C]/50 hover:text-[#F5F3EE] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#E6B85C]"
            >
              {theme === "dark" ? (
                <Sun className="w-3.5 h-3.5 text-accent" />
              ) : (
                <Moon className="w-3.5 h-3.5 text-accent" />
              )}
            </button>
          </div>
        </div>
      )}

      {languagesOpen &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4"
            onClick={() => setLanguagesOpen(false)}
          >
            <div
              role="dialog"
              aria-modal="true"
              aria-labelledby="languages-modal-title"
              className="w-full max-w-md rounded-2xl bg-[#151921] border border-white/15 p-6 shadow-2xl space-y-4"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between gap-4">
                <h2 id="languages-modal-title" className="text-lg font-semibold text-[#F5F3EE]">
                  Languages
                </h2>
                <button
                  ref={closeButtonRef}
                  type="button"
                  aria-label="Close languages modal"
                  onClick={() => setLanguagesOpen(false)}
                  className="w-7 h-7 inline-flex items-center justify-center rounded-md text-lg leading-none text-[#A4A9B3] hover:text-[#F5F3EE] hover:bg-white/5 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#E6B85C]"
                >
                  ×
                </button>
              </div>
              <p className="text-sm leading-relaxed text-[#A4A9B3]">
                Hindi · Bengali · Tamil · Telugu · Marathi · Gujarati · Kannada · Malayalam · Punjabi · Odia
              </p>
            </div>
          </div>,
          document.body
        )}
    </header>
  );
}
