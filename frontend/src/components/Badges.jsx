import React from "react";

export function ModeBadge({ mode }) {
  const styles = {
    live: "bg-success/15 text-success border-success/30",
    offline_fixture: "bg-warning/15 text-warning border-warning/30",
    imported: "bg-accent/15 text-accent border-accent/30",
  };
  const labels = {
    live: "LIVE",
    offline_fixture: "OFFLINE FIXTURE",
    imported: "IMPORTED",
  };
  const key = mode || "offline_fixture";
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono font-medium tracking-wide border ${
        styles[key] || "bg-elevated text-secondary border-white/10"
      }`}
    >
      {labels[key] || String(key).toUpperCase()}
    </span>
  );
}

export function StatusBadge({ status }) {
  const norm = String(status || "").toLowerCase();
  const ok = norm === "completed" || norm === "passed" || norm === "true";
  const fail = norm === "failed" || norm === "false";
  const cls = ok
    ? "bg-success/10 text-success border-success/25"
    : fail
    ? "bg-danger/10 text-danger border-danger/25"
    : "bg-elevated text-secondary border-white/10";
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono border ${cls}`}>
      {status || "unknown"}
    </span>
  );
}

export function formatMetric(value, decimals = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "Not evaluated";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toFixed(decimals);
  }
  return String(value);
}
