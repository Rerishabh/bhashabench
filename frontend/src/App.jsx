import React from "react";
import Navbar from "./components/Navbar";
import Playground from "./components/Playground";
import VoiceLab from "./components/VoiceLab";
import BetaFindings from "./components/BetaFindings";
import ContentStudio from "./components/ContentStudio";
import Footer from "./components/Footer";
import WaveformBackground from "./components/WaveformBackground";

const THEME_STORAGE_KEY = "bhashabench-theme";

function getInitialTheme() {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    return saved === "light" || saved === "dark" ? saved : "dark";
  } catch {
    return "dark";
  }
}

export default function App() {
  const [activeTab, setActiveTab] = React.useState("playground");
  const [voiceLabSection, setVoiceLabSection] = React.useState(null);
  const [theme, setTheme] = React.useState(getInitialTheme);

  React.useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage errors in restricted environments
    }
  }, [theme]);

  const handleToggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    const apply = () => {
      document.documentElement.setAttribute("data-theme", next);
      setTheme(next);
    };
    if (typeof document.startViewTransition === "function") {
      document.startViewTransition(apply);
    } else {
      apply();
    }
  };

  const [data, setData] = React.useState({
    summary: null,
    shootout: null,
    pilot: [],
    voiceAgents: null,
    integrations: [],
  });
  const [loading, setLoading] = React.useState(true);
  const [loadError, setLoadError] = React.useState(null);

  React.useEffect(() => {
    let cancelled = false;
    async function loadAll() {
      try {
        const files = [
          "/data/summary.json",
          "/data/tts_shootout.json",
          "/data/multilingual_pilot.json",
          "/data/voice_agents_call.json",
          "/data/integrations.json",
        ];
        const responses = await Promise.all(files.map((url) => fetch(url)));
        for (const res of responses) {
          if (!res.ok) throw new Error(`Failed to load ${res.url} (${res.status})`);
        }
        const [summary, shootout, pilot, voiceAgents, integrations] = await Promise.all(
          responses.map((r) => r.json())
        );
        if (!cancelled) {
          setData({ summary, shootout, pilot, voiceAgents, integrations });
          setLoading(false);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : "Failed to load evaluation data.");
          setLoading(false);
        }
      }
    }
    loadAll();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleNavigateVoiceLab = (sectionId) => {
    setActiveTab("voice_lab");
    setVoiceLabSection(sectionId);
  };

  const handleSelectTab = (tabId) => {
    setActiveTab(tabId);
    setVoiceLabSection(null);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <div className="min-h-screen bg-bg text-primary relative">
      <WaveformBackground theme={theme} />
      <div className="relative z-10 min-h-screen flex flex-col">
        <Navbar
          activeTab={activeTab}
          onSelectTab={handleSelectTab}
          theme={theme}
          onToggleTheme={handleToggleTheme}
        />

        <main className="flex-1 w-full max-w-[1440px] mx-auto px-6 lg:px-10 py-6">
          {loading ? (
            <div className="rounded-2xl bg-surface border border-white/10 p-12 text-center text-sm text-secondary">
              Loading static evaluation evidence...
            </div>
          ) : loadError ? (
            <div className="rounded-2xl bg-surface border border-danger/30 p-8 text-center space-y-2">
              <div className="text-sm font-semibold text-danger">Unable to load evaluation data</div>
              <div className="text-xs text-secondary">{loadError}</div>
            </div>
          ) : (
            <>
              {activeTab === "playground" && (
                <Playground
                  summary={data.summary}
                  integrations={data.integrations}
                  voiceAgentsData={data.voiceAgents}
                  shootoutData={data.shootout}
                  onNavigateVoiceLab={handleNavigateVoiceLab}
                />
              )}
              {activeTab === "voice_lab" && (
                <VoiceLab
                  shootoutData={data.shootout}
                  pilotData={data.pilot}
                  voiceAgentsData={data.voiceAgents}
                  focusSection={voiceLabSection}
                />
              )}
              {activeTab === "beta_findings" && <BetaFindings />}
              {activeTab === "content_studio" && (
                <ContentStudio integrations={data.integrations} />
              )}
            </>
          )}
        </main>

        <Footer onSelectTab={handleSelectTab} />
      </div>
    </div>
  );
}
