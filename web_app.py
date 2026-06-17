#!/usr/bin/env python3
"""Small local web UI for the BPR audio bleed detector."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from bpr_bleed_detector import BprConfig, analyze_bleed_bpr


app = FastAPI(title="BPR Audio Bleed Detector")


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>BPR Audio Bleed Detector</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f6f7;
      --surface: #ffffff;
      --surface-soft: #eef3f5;
      --ink: #172024;
      --muted: #667277;
      --line: #d8e0e3;
      --accent: #176b74;
      --accent-dark: #0f535a;
      --danger: #b53636;
      --warn: #9b6416;
      --shadow: 0 16px 36px rgba(23, 32, 36, 0.10);
      --radius: 8px;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-width: 320px;
      color: var(--ink);
      background: linear-gradient(180deg, #e7eef0 0, #f5f6f7 260px), var(--bg);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }

    button, input, select { font: inherit; }

    button {
      min-height: 38px;
      border: 1px solid transparent;
      border-radius: 7px;
      padding: 0 14px;
      cursor: pointer;
      font-weight: 700;
    }

    button:disabled {
      cursor: not-allowed;
      opacity: 0.6;
    }

    .shell {
      width: min(1200px, calc(100% - 32px));
      margin: 0 auto;
      padding: 26px 0 44px;
    }

    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 18px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }

    .mark {
      width: 40px;
      height: 40px;
      border-radius: 8px;
      background: conic-gradient(from 140deg, #176b74, #7f9b4e, #c68d35, #176b74);
      box-shadow: 0 8px 22px rgba(23, 107, 116, 0.22);
    }

    h1 {
      margin: 0;
      font-size: 23px;
      line-height: 1.15;
    }

    .subtle {
      color: var(--muted);
      font-size: 13px;
    }

    .layout {
      display: grid;
      grid-template-columns: minmax(340px, 450px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
    }

    .panel-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 15px 17px;
      border-bottom: 1px solid var(--line);
    }

    .panel-header h2 {
      margin: 0;
      font-size: 16px;
    }

    .panel-body { padding: 17px; }

    .track-list {
      display: grid;
      gap: 9px;
    }

    .track-row {
      display: grid;
      grid-template-columns: minmax(120px, 0.8fr) minmax(170px, 1.2fr) 38px;
      gap: 8px;
      align-items: center;
      min-height: 46px;
    }

    input[type="text"], input[type="file"], input[type="number"], select {
      width: 100%;
      min-height: 38px;
      border: 1px solid var(--line);
      border-radius: 7px;
      color: var(--ink);
      background: #fbfcfc;
      padding: 8px 10px;
    }

    input[type="file"] {
      padding: 6px;
      font-size: 13px;
    }

    label {
      display: grid;
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
    }

    .config-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-top: 16px;
      padding-top: 16px;
      border-top: 1px solid var(--line);
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 15px;
    }

    .primary {
      color: #fff;
      background: var(--accent);
      border-color: var(--accent);
    }

    .primary:hover:not(:disabled) {
      background: var(--accent-dark);
      border-color: var(--accent-dark);
    }

    .secondary {
      color: var(--ink);
      background: #f5f8f9;
      border-color: var(--line);
    }

    .remove {
      width: 38px;
      padding: 0;
      color: var(--danger);
      background: #fff4f4;
      border-color: #efc9c9;
    }

    .status {
      min-height: 20px;
      margin-top: 13px;
      color: var(--muted);
      font-size: 13px;
    }

    .error { color: var(--danger); }

    .summary-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(116px, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }

    .metric {
      min-height: 82px;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      background: var(--surface-soft);
    }

    .metric-value {
      display: block;
      margin-top: 8px;
      font-size: 21px;
      line-height: 1.1;
      font-weight: 800;
    }

    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: var(--radius);
      margin-bottom: 16px;
    }

    table {
      width: 100%;
      min-width: 760px;
      border-collapse: collapse;
      background: #fff;
    }

    th, td {
      padding: 10px 11px;
      text-align: left;
      border-bottom: 1px solid var(--line);
      font-size: 13px;
      white-space: nowrap;
    }

    th {
      color: var(--muted);
      background: #f8fafb;
      font-size: 12px;
      font-weight: 800;
    }

    tr:last-child td { border-bottom: 0; }

    .pill {
      display: inline-flex;
      align-items: center;
      min-width: 72px;
      justify-content: center;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 800;
    }

    .very_faint { color: #285c64; background: #dff0f2; }
    .moderate { color: #6d470d; background: #ffe7bf; }
    .strong, .ambiguous { color: #7c1d1d; background: #ffd9d9; }

    .empty {
      min-height: 280px;
      display: grid;
      align-content: center;
      justify-items: center;
      gap: 8px;
      color: var(--muted);
      text-align: center;
      border: 1px dashed var(--line);
      border-radius: var(--radius);
      background: #fbfcfc;
    }

    .json-link {
      color: var(--accent);
      font-weight: 750;
      text-decoration: none;
    }

    @media (max-width: 920px) {
      .layout { grid-template-columns: 1fr; }
      .summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 560px) {
      .shell {
        width: min(100% - 20px, 1200px);
        padding-top: 16px;
      }
      .topbar { align-items: flex-start; flex-direction: column; }
      .track-row { grid-template-columns: 1fr 38px; }
      .track-row input[type="file"] { grid-column: 1 / -1; }
      .config-grid, .summary-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="mark" aria-hidden="true"></div>
        <div>
          <h1>BPR Audio Bleed Detector</h1>
          <div class="subtle">Local analysis</div>
        </div>
      </div>
      <a class="json-link" id="downloadLink" hidden download="bpr_bleed_report.json">Download JSON</a>
    </header>

    <div class="layout">
      <section class="panel" aria-labelledby="tracksTitle">
        <div class="panel-header">
          <h2 id="tracksTitle">Speaker Tracks</h2>
          <span class="subtle" id="trackCount">2 / 8</span>
        </div>
        <div class="panel-body">
          <form id="analysisForm">
            <div class="track-list" id="trackList"></div>
            <div class="actions">
              <button class="secondary" type="button" id="addTrack">Add Track</button>
              <button class="primary" type="submit" id="runAnalysis">Analyze</button>
            </div>

            <div class="config-grid">
              <div class="metric" style="grid-column: 1 / -1; min-height: auto;">
                <span class="subtle">Mode</span>
                <span class="metric-value" style="font-size: 18px;">Strict</span>
              </div>
            </div>
            <div class="status" id="statusLine"></div>
          </form>
        </div>
      </section>

      <section class="panel" aria-labelledby="resultsTitle">
        <div class="panel-header">
          <h2 id="resultsTitle">Results</h2>
          <span class="subtle" id="resultStamp">Idle</span>
        </div>
        <div class="panel-body" id="results">
          <div class="empty">
            <strong>Ready</strong>
            <span>Waiting for input.</span>
          </div>
        </div>
      </section>
    </div>
  </main>

  <script>
    const maxTracks = 8;
    const minTracks = 2;
    const trackList = document.getElementById("trackList");
    const trackCount = document.getElementById("trackCount");
    const addTrackButton = document.getElementById("addTrack");
    const runButton = document.getElementById("runAnalysis");
    const form = document.getElementById("analysisForm");
    const statusLine = document.getElementById("statusLine");
    const results = document.getElementById("results");
    const resultStamp = document.getElementById("resultStamp");
    const downloadLink = document.getElementById("downloadLink");

    function formatNumber(value, digits = 2) {
      if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
      return Number(value).toFixed(digits);
    }

    function formatDb(value) {
      if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
      return `${Number(value).toFixed(1)} dB`;
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
    }

    function addTrack(name = "") {
      const row = document.createElement("div");
      row.className = "track-row";
      row.innerHTML = `
        <input type="text" name="speaker_name" value="${escapeHtml(name)}" placeholder="Speaker name" required>
        <input type="file" name="track_file" accept=".wav,audio/wav,audio/x-wav" required>
        <button class="remove" type="button" title="Remove track" aria-label="Remove track">x</button>
      `;
      row.querySelector(".remove").addEventListener("click", () => {
        row.remove();
        updateTrackControls();
      });
      trackList.appendChild(row);
      updateTrackControls();
    }

    function updateTrackControls() {
      const rows = [...trackList.querySelectorAll(".track-row")];
      trackCount.textContent = `${rows.length} / ${maxTracks}`;
      addTrackButton.disabled = rows.length >= maxTracks;
      rows.forEach((row) => {
        row.querySelector(".remove").disabled = rows.length <= minTracks;
      });
    }

    function validateRows() {
      const rows = [...trackList.querySelectorAll(".track-row")];
      if (rows.length < minTracks || rows.length > maxTracks) return `Use ${minTracks} to ${maxTracks} tracks.`;
      const names = rows.map((row) => row.querySelector("input[name='speaker_name']").value.trim());
      if (names.some((name) => !name)) return "Every speaker needs a name.";
      if (new Set(names).size !== names.length) return "Speaker names must be unique.";
      if (rows.some((row) => row.querySelector("input[name='track_file']").files.length !== 1)) {
        return "Every speaker needs one WAV file.";
      }
      return "";
    }

    function renderSummary(report) {
      const overall = report.overall || {};
      return `
        <div class="summary-grid">
          <div class="metric"><span class="subtle">Events</span><span class="metric-value">${overall.event_count ?? 0}</span></div>
          <div class="metric"><span class="subtle">Duration</span><span class="metric-value">${formatNumber(overall.recording_duration_sec, 1)}s</span></div>
          <div class="metric"><span class="subtle">Bleed Time</span><span class="metric-value">${formatNumber(overall.total_bleed_duration_sec, 1)}s</span></div>
          <div class="metric"><span class="subtle">Coverage</span><span class="metric-value">${formatNumber(overall.bleed_percent_of_recording, 2)}%</span></div>
        </div>
      `;
    }

    function renderTargetRanking(report) {
      const rows = Object.entries(report.overall?.by_contaminated_track || {})
        .sort((a, b) => (b[1].total_duration_sec || 0) - (a[1].total_duration_sec || 0))
        .map(([name, item], index) => `
          <tr>
            <td>${index + 1}</td>
            <td>${escapeHtml(name)}</td>
            <td>${formatNumber(item.total_duration_sec, 1)}s</td>
            <td>${item.events ?? 0}</td>
            <td>${formatNumber(item.max_confidence, 3)}</td>
            <td>${formatDb(item.median_bpr_db)}</td>
            <td>${formatDb(item.median_source_gap_db)}</td>
            <td>${formatNumber(item.median_correlation, 3)}</td>
          </tr>
        `).join("");
      if (!rows) return "";
      return `
        <h3>All Suspicious Tracks</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Rank</th>
                <th>Contaminated Track</th>
                <th>Duration</th>
                <th>Events</th>
                <th>Max Conf</th>
                <th>Median BPR</th>
                <th>Source Gap</th>
                <th>Corr</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    }

    function renderLikelyCalls(report) {
      const rows = Object.entries(report.overall?.likely_contaminated_tracks || {})
        .sort((a, b) => (b[1].total_duration_sec || 0) - (a[1].total_duration_sec || 0))
        .map(([name, item], index) => `
          <tr>
            <td>${index + 1}</td>
            <td>${escapeHtml(name)}</td>
            <td>${formatNumber(item.total_duration_sec, 1)}s</td>
            <td>${item.events ?? 0}</td>
            <td>${formatNumber(item.max_confidence, 3)}</td>
            <td>${formatDb(item.median_bpr_db)}</td>
            <td>${formatDb(item.median_source_gap_db)}</td>
            <td>${formatNumber(item.median_correlation, 3)}</td>
          </tr>
        `).join("");
      if (!rows) {
        return `
          <div class="empty" style="min-height: 120px; margin-bottom: 16px;">
            <strong>No likely contaminated tracks</strong>
            <span>Only scattered suspicious fragments, below the final-call threshold.</span>
          </div>
        `;
      }
      return `
        <h3>Likely Contaminated Tracks</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Rank</th>
                <th>Track</th>
                <th>Duration</th>
                <th>Events</th>
                <th>Max Conf</th>
                <th>Median BPR</th>
                <th>Source Gap</th>
                <th>Corr</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    }

    function renderPairs(report) {
      const rows = Object.entries(report.overall?.by_pair || {})
        .sort((a, b) => (b[1].total_duration_sec || 0) - (a[1].total_duration_sec || 0))
        .map(([pair, item]) => `
          <tr>
            <td>${escapeHtml(pair)}</td>
            <td>${formatNumber(item.total_duration_sec, 1)}s</td>
            <td>${item.events ?? 0}</td>
            <td>${formatNumber(item.max_confidence, 3)}</td>
            <td>${formatDb(item.median_bpr_db)}</td>
            <td>${formatDb(item.median_source_gap_db)}</td>
          </tr>
        `).join("");
      if (!rows) return "";
      return `
        <h3>Source Pairs</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Leak Pair</th>
                <th>Duration</th>
                <th>Events</th>
                <th>Max Conf</th>
                <th>Median BPR</th>
                <th>Source Gap</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    }

    function renderEvents(report) {
      const events = [...(report.events || [])]
        .sort((a, b) => (b.confidence || 0) - (a.confidence || 0))
        .slice(0, 80);
      if (!events.length) {
        return `
          <div class="empty">
            <strong>No bleed events detected</strong>
            <span>Detection complete.</span>
          </div>
        `;
      }
      const rows = events.map((event) => `
        <tr>
          <td>${formatNumber(event.start, 2)}</td>
          <td>${formatNumber(event.end, 2)}</td>
          <td>${escapeHtml(event.contaminated_track)}</td>
          <td>${escapeHtml(event.leaked_speaker)}</td>
          <td><span class="pill ${escapeHtml(event.severity)}">${escapeHtml(event.severity)}</span></td>
          <td>${formatNumber(event.confidence, 3)}</td>
          <td>${formatDb(event.median_bpr_db)}</td>
          <td>${formatDb(event.median_source_gap_db)}</td>
          <td>${formatNumber(event.median_correlation, 3)}</td>
        </tr>
      `).join("");
      return `
        <h3>Top Events</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Start</th>
                <th>End</th>
                <th>Track</th>
                <th>Leak</th>
                <th>Severity</th>
                <th>Conf</th>
                <th>BPR</th>
                <th>Source Gap</th>
                <th>Corr</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    }

    function renderReport(report) {
      results.innerHTML = renderSummary(report) + renderLikelyCalls(report) + renderTargetRanking(report) + renderPairs(report) + renderEvents(report);
      resultStamp.textContent = `${report.events.length} events`;
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
      if (downloadLink.href) URL.revokeObjectURL(downloadLink.href);
      downloadLink.href = URL.createObjectURL(blob);
      downloadLink.hidden = false;
    }

    addTrack("Speaker A");
    addTrack("Speaker B");

    addTrackButton.addEventListener("click", () => {
      const next = trackList.querySelectorAll(".track-row").length + 1;
      addTrack(`Speaker ${String.fromCharCode(64 + next)}`);
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      statusLine.className = "status";
      const error = validateRows();
      if (error) {
        statusLine.textContent = error;
        statusLine.classList.add("error");
        return;
      }

      const body = new FormData();
      const rows = [...trackList.querySelectorAll(".track-row")];
      rows.forEach((row) => {
        body.append("speaker_names", row.querySelector("input[name='speaker_name']").value.trim());
        body.append("files", row.querySelector("input[name='track_file']").files[0]);
      });
      runButton.disabled = true;
      addTrackButton.disabled = true;
      statusLine.textContent = "Analyzing...";
      resultStamp.textContent = "Running";
      results.innerHTML = `
        <div class="empty">
          <strong>Analyzing...</strong>
          <span>Processing uploaded tracks.</span>
        </div>
      `;

      try {
        const response = await fetch("/api/analyze", { method: "POST", body });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || "Analysis failed.");
        renderReport(payload);
        statusLine.textContent = "Analysis complete.";
      } catch (err) {
        statusLine.textContent = err.message || "Analysis failed.";
        statusLine.classList.add("error");
        resultStamp.textContent = "Error";
      } finally {
        runButton.disabled = false;
        updateTrackControls();
      }
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return INDEX_HTML


@app.post("/api/analyze")
async def analyze(
    speaker_names: Annotated[list[str], Form()],
    files: Annotated[list[UploadFile], File()],
) -> JSONResponse:
    if not 2 <= len(files) <= 8:
        raise HTTPException(status_code=400, detail="Upload 2 to 8 WAV files.")
    if len(files) != len(speaker_names):
        raise HTTPException(status_code=400, detail="Speaker names and files do not match.")

    names = [name.strip() for name in speaker_names]
    if any(not name for name in names):
        raise HTTPException(status_code=400, detail="Every speaker needs a name.")
    if len(set(names)) != len(names):
        raise HTTPException(status_code=400, detail="Speaker names must be unique.")

    config = BprConfig()

    with tempfile.TemporaryDirectory(prefix="bpr-bleed-ui-") as temp_dir:
        temp_path = Path(temp_dir)
        track_specs: list[str] = []
        for index, (name, upload) in enumerate(zip(names, files), start=1):
            suffix = Path(upload.filename or "").suffix.lower() or ".wav"
            if suffix != ".wav":
                raise HTTPException(status_code=400, detail=f"{name} must be a WAV file.")
            destination = temp_path / f"speaker_{index}.wav"
            destination.write_bytes(await upload.read())
            track_specs.append(f"{name}={destination}")

        try:
            report = await run_in_threadpool(analyze_bleed_bpr, track_specs, config)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(json.loads(json.dumps(report)))
