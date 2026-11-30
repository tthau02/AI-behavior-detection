"""Simple offline web dashboard (FastAPI + inline HTML/SVG) to monitor model training progress."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from core.device import collect_device_info
from utils.io import load_json
from utils.privacy import redact_text_credentials


def _safe_load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return load_json(path)
    except Exception:
        return default


def _read_log_tail(log_path: Path, max_lines: int = 40) -> list[str]:
    if not log_path.exists():
        return []
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()[-max(1, max_lines) :]
        return [redact_text_credentials(line) for line in lines]
    except Exception:
        return []


def _checkpoint_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path), "size_mb": 0.0, "modified_at": None}
    stat = path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    return {
        "exists": True,
        "path": str(path),
        "size_mb": round(stat.st_size / (1024.0 * 1024.0), 2),
        "modified_at": mtime,
    }


def collect_training_state(
    logs_dir: str | Path,
    checkpoints_dir: str | Path,
    log_filename: str = "behavior_detection.log",
    max_log_lines: int = 40,
) -> dict[str, Any]:
    """Read live status, epoch history, checkpoints, GPU info, and recent logs safely."""
    logs_path = Path(logs_dir)
    ckpts_path = Path(checkpoints_dir)

    raw_status = _safe_load_json(logs_path / "training_status.json", default=None)
    history = _safe_load_json(logs_path / "training_metrics.json", default=[])
    if not isinstance(history, list):
        history = []

    gpu_info = collect_device_info("auto").to_dict()

    if isinstance(raw_status, dict):
        status = dict(raw_status)
    elif history:
        last = history[-1]
        best = max(history, key=lambda r: float(r.get("val_macro_f1", 0.0)))
        status = {
            "status": "completed",
            "phase": "done",
            "current_epoch": int(last.get("epoch", len(history))),
            "epochs_completed": len(history),
            "total_epochs": int(last.get("epoch", len(history))),
            "current_batch": 0,
            "total_batches": 0,
            "best_epoch": int(best.get("epoch", 0)),
            "best_metric_name": "macro_f1",
            "best_metric_value": float(best.get("val_macro_f1", 0.0)),
            "live_train_loss": float(last.get("train_loss", 0.0)),
            "live_train_accuracy": float(last.get("train_accuracy", 0.0)),
            "last_val_loss": float(last.get("val_loss", 0.0)),
            "last_val_accuracy": float(last.get("val_accuracy", 0.0)),
            "last_val_macro_f1": float(last.get("val_macro_f1", 0.0)),
            "learning_rate": float(last.get("learning_rate", 0.0)),
            "gpu_peak_allocated_mb": max(
                (float(r.get("gpu_peak_allocated_mb", 0.0)) for r in history),
                default=0.0,
            ),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    else:
        status = {
            "status": "idle",
            "phase": "waiting",
            "current_epoch": 0,
            "epochs_completed": 0,
            "total_epochs": 0,
            "current_batch": 0,
            "total_batches": 0,
            "best_epoch": 0,
            "best_metric_name": "macro_f1",
            "best_metric_value": None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    return {
        "server_time": datetime.now(timezone.utc).isoformat(),
        "logs_dir": str(logs_path),
        "status": status,
        "history": history,
        "gpu": {
            "cuda_available": gpu_info["cuda_available"],
            "gpu_name": gpu_info["gpu_name"],
            "total_vram_mb": gpu_info["total_vram_mb"],
            "torch_version": gpu_info["torch_version"],
            "cuda_version": gpu_info["cuda_version"],
        },
        "checkpoints": {
            "best": _checkpoint_info(ckpts_path / "best" / "best_model.pth"),
            "latest": _checkpoint_info(ckpts_path / "latest" / "latest_model.pth"),
        },
        "recent_logs": _read_log_tail(logs_path / log_filename, max_lines=max_log_lines),
    }


def create_training_dashboard_app(
    logs_dir: str | Path = "outputs/logs",
    checkpoints_dir: str | Path = "checkpoints",
    log_filename: str = "behavior_detection.log",
) -> FastAPI:
    """Create a minimal FastAPI app serving the local Training Progress Dashboard."""
    app = FastAPI(title="AI Behavior Detection - Training Monitor", version="1.0.0")
    logs_path = Path(logs_dir)
    ckpts_path = Path(checkpoints_dir)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML)

    @app.get("/api/training/state")
    def training_state(log_lines: int = 40) -> dict[str, Any]:
        return collect_training_state(
            logs_dir=logs_path,
            checkpoints_dir=ckpts_path,
            log_filename=log_filename,
            max_log_lines=max(5, min(200, int(log_lines))),
        )

    return app


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Theo dõi Huấn luyện — AI Behavior Detection</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --blue: #38bdf8;
      --green: #4ade80;
      --amber: #fbbf24;
      --red: #f87171;
      --purple: #c084fc;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .container { max-width: 1180px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 20px; font-weight: 600; }
    .subtitle { font-size: 13px; color: var(--muted); margin-top: 2px; }
    .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .badge {
      display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
      border-radius: 999px; font-size: 12px; font-weight: 600; letter-spacing: 0.3px;
      background: #334155; color: var(--text);
    }
    .badge.running { background: rgba(56,189,248,0.18); color: var(--blue); border: 1px solid rgba(56,189,248,0.4); }
    .badge.completed { background: rgba(74,222,128,0.16); color: var(--green); border: 1px solid rgba(74,222,128,0.4); }
    .badge.early_stopped, .badge.interrupted { background: rgba(251,191,36,0.16); color: var(--amber); border: 1px solid rgba(251,191,36,0.4); }
    .badge.failed { background: rgba(248,113,113,0.16); color: var(--red); border: 1px solid rgba(248,113,113,0.4); }
    button {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      padding: 6px 12px; border-radius: 8px; font-size: 13px; cursor: pointer;
    }
    button:hover { border-color: var(--blue); }
    .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 14px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; margin-bottom: 14px; }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px 16px;
    }
    .card-label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
    .card-value { font-size: 24px; font-weight: 700; margin: 6px 0 4px; }
    .card-sub { font-size: 12px; color: var(--muted); }
    .progress-wrap { margin-bottom: 14px; }
    .progress-row { margin-top: 10px; }
    .progress-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; }
    .bar-bg { width: 100%; height: 10px; background: #0f172a; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
    .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #0284c7, #38bdf8); transition: width 0.35s ease; }
    .bar-fill.batch { background: linear-gradient(90deg, #16a34a, #4ade80); }
    .chart-title { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 14px; font-weight: 600; }
    .legend { display: flex; gap: 12px; font-size: 12px; color: var(--muted); font-weight: 400; }
    .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
    svg.chart { width: 100%; height: 220px; display: block; background: #0f172a; border-radius: 8px; border: 1px solid #263449; }
    .idle-banner {
      background: rgba(56,189,248,0.08); border: 1px dashed rgba(56,189,248,0.4);
      border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; font-size: 13px;
    }
    .error-banner {
      background: rgba(248,113,113,0.12); border: 1px solid rgba(248,113,113,0.45);
      border-radius: 10px; padding: 12px 16px; margin-bottom: 14px; font-size: 13px; color: #fecaca;
    }
    code { background: #0f172a; padding: 2px 6px; border-radius: 5px; font-family: Consolas, monospace; font-size: 12px; color: #bae6fd; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 12px; background: rgba(15,23,42,0.45); }
    th:first-child, td:first-child { text-align: left; }
    .table-wrap { overflow-x: auto; max-height: 310px; overflow-y: auto; }
    .tag-best { background: rgba(74,222,128,0.18); color: var(--green); padding: 2px 6px; border-radius: 6px; font-size: 11px; font-weight: 600; margin-left: 4px; }
    pre.logs {
      margin: 8px 0 0; padding: 10px 12px; background: #0b1220; border: 1px solid var(--border);
      border-radius: 8px; font-family: Consolas, monospace; font-size: 12px; color: #cbd5e1;
      max-height: 220px; overflow: auto; white-space: pre-wrap; word-break: break-word;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Theo dõi Huấn luyện Model</h1>
        <div class="subtitle" id="metaLine">AI Behavior Detection System • Local Monitor</div>
      </div>
      <div class="controls">
        <span id="statusBadge" class="badge">CHỜ TRAIN</span>
        <button id="toggleAutoBtn" onclick="toggleAutoRefresh()">Tự cập nhật: BẬT (2s)</button>
        <button onclick="fetchState()">Làm mới</button>
        <span class="subtitle" id="lastSync"></span>
      </div>
    </header>

    <div id="idleBanner" class="idle-banner hidden">
      <strong>Chưa có phiên huấn luyện nào đang chạy.</strong> Mở PowerShell tại thư mục dự án và chạy:
      <div style="margin-top:6px;"><code>.\.venv\Scripts\python.exe scripts/train.py --config configs/rtx3070.yaml</code></div>
      Trang này sẽ tự động hiển thị tiến trình ngay khi training bắt đầu.
    </div>

    <div id="errorBanner" class="error-banner hidden"></div>

    <div class="grid-4">
      <div class="card">
        <div class="card-label">Epoch hiện tại</div>
        <div class="card-value" id="kpiEpoch">0 / 0</div>
        <div class="card-sub" id="kpiPhase">Trạng thái: chờ</div>
      </div>
      <div class="card">
        <div class="card-label">Best Val Macro F1</div>
        <div class="card-value" id="kpiBestF1">—</div>
        <div class="card-sub" id="kpiBestEpoch">Best epoch: —</div>
      </div>
      <div class="card">
        <div class="card-label">Loss / Acc gần nhất</div>
        <div class="card-value" id="kpiLossAcc">—</div>
        <div class="card-sub" id="kpiValSummary">Val: —</div>
      </div>
      <div class="card">
        <div class="card-label">GPU &amp; VRAM</div>
        <div class="card-value" id="kpiVram">—</div>
        <div class="card-sub" id="kpiGpuName">Đang đọc thông tin GPU...</div>
      </div>
    </div>

    <div class="card progress-wrap">
      <div class="card-label">Tiến trình thực thi</div>
      <div class="progress-row">
        <div class="progress-head">
          <span>Tổng tiến độ Epoch</span>
          <span id="epochPctText">0%</span>
        </div>
        <div class="bar-bg"><div id="epochBar" class="bar-fill"></div></div>
      </div>
      <div class="progress-row">
        <div class="progress-head">
          <span id="batchLabel">Batch trong Epoch hiện tại</span>
          <span id="batchPctText">0 / 0</span>
        </div>
        <div class="bar-bg"><div id="batchBar" class="bar-fill batch"></div></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="chart-title">
          <span>Biểu đồ Loss</span>
          <span class="legend">
            <span><i class="dot" style="background:#38bdf8"></i>Train</span>
            <span><i class="dot" style="background:#f87171"></i>Val</span>
          </span>
        </div>
        <svg id="lossChart" class="chart" viewBox="0 0 520 220"></svg>
      </div>
      <div class="card">
        <div class="chart-title">
          <span>Accuracy &amp; Val Macro F1</span>
          <span class="legend">
            <span><i class="dot" style="background:#4ade80"></i>Train Acc</span>
            <span><i class="dot" style="background:#fbbf24"></i>Val Acc</span>
            <span><i class="dot" style="background:#c084fc"></i>Val F1</span>
          </span>
        </div>
        <svg id="scoreChart" class="chart" viewBox="0 0 520 220"></svg>
      </div>
    </div>

    <div class="card" style="margin-bottom: 14px;">
      <div class="chart-title">
        <span>Lịch sử theo Epoch</span>
        <span class="subtitle" id="ckptInfo"></span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Epoch</th>
              <th>Train Loss</th>
              <th>Train Acc</th>
              <th>Val Loss</th>
              <th>Val Acc</th>
              <th>Val Macro F1</th>
              <th>LR</th>
              <th>Peak VRAM</th>
              <th>Thời gian</th>
            </tr>
          </thead>
          <tbody id="historyBody">
            <tr><td colspan="9" style="text-align:center;color:var(--muted);">Chưa có dữ liệu epoch.</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="chart-title">
        <span>Log huấn luyện gần nhất</span>
        <span class="subtitle" id="logPathHint"></span>
      </div>
      <pre id="logsBox" class="logs">Chưa có log huấn luyện.</pre>
    </div>
  </div>

  <script>
    let autoRefresh = true;
    let timerId = null;

    const STATUS_MAP = {
      idle: ["CHỜ TRAIN", ""],
      running: ["ĐANG TRAIN", "running"],
      completed: ["HOÀN THÀNH", "completed"],
      early_stopped: ["DỪNG SỚM (EARLY STOP)", "early_stopped"],
      interrupted: ["ĐÃ TẠM DỪNG (CTRL+C)", "interrupted"],
      failed: ["LỖI", "failed"]
    };

    function fmtNum(v, digits = 4) {
      return (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(digits);
    }

    function fmtPct(v) {
      return (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : (Number(v) * 100).toFixed(1) + "%";
    }

    function fmtTime(sec) {
      if (!sec && sec !== 0) return "—";
      const s = Math.round(Number(sec));
      const m = Math.floor(s / 60);
      const r = s % 60;
      return m > 0 ? `${m}m ${r}s` : `${r}s`;
    }

    function renderLineChart(svgId, history, series, fixedMinMax = null) {
      const svg = document.getElementById(svgId);
      const W = 520, H = 220, padL = 44, padR = 16, padT = 14, padB = 26;
      const plotW = W - padL - padR, plotH = H - padT - padB;

      if (!history || history.length === 0) {
        svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="13">Chưa có dữ liệu biểu đồ</text>`;
        return;
      }

      const epochs = history.map(r => Number(r.epoch));
      const minX = Math.min(...epochs), maxX = Math.max(...epochs);
      let minY = Infinity, maxY = -Infinity;
      if (fixedMinMax) {
        [minY, maxY] = fixedMinMax;
      } else {
        for (const s of series) {
          for (const r of history) {
            const val = Number(r[s.key]);
            if (Number.isFinite(val)) {
              minY = Math.min(minY, val);
              maxY = Math.max(maxY, val);
            }
          }
        }
        if (!Number.isFinite(minY)) { minY = 0; maxY = 1; }
        const span = Math.max(0.05, maxY - minY);
        minY = Math.max(0, minY - span * 0.1);
        maxY = maxY + span * 0.1;
      }

      const sx = x => maxX === minX ? padL + plotW / 2 : padL + ((x - minX) / (maxX - minX)) * plotW;
      const sy = y => padT + plotH - ((y - minY) / Math.max(1e-6, maxY - minY)) * plotH;

      let out = "";
      for (let i = 0; i <= 4; i++) {
        const yVal = minY + ((maxY - minY) * i) / 4;
        const yPos = sy(yVal);
        out += `<line x1="${padL}" y1="${yPos}" x2="${W - padR}" y2="${yPos}" stroke="#1e293b" stroke-width="1"/>`;
        out += `<text x="${padL - 6}" y="${yPos + 4}" text-anchor="end" fill="#94a3b8" font-size="10">${yVal.toFixed(2)}</text>`;
      }

      for (const s of series) {
        const pts = history
          .filter(r => Number.isFinite(Number(r[s.key])))
          .map(r => `${sx(Number(r.epoch)).toFixed(1)},${sy(Number(r[s.key])).toFixed(1)}`);
        if (pts.length > 1) {
          out += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${pts.join(" ")}" />`;
        }
        for (const r of history) {
          const val = Number(r[s.key]);
          if (Number.isFinite(val)) {
            out += `<circle cx="${sx(Number(r.epoch)).toFixed(1)}" cy="${sy(val).toFixed(1)}" r="3.2" fill="${s.color}" />`;
          }
        }
      }

      out += `<text x="${padL}" y="${H - 7}" fill="#94a3b8" font-size="10">Epoch ${minX}</text>`;
      if (maxX !== minX) {
        out += `<text x="${W - padR}" y="${H - 7}" text-anchor="end" fill="#94a3b8" font-size="10">Epoch ${maxX}</text>`;
      }
      svg.innerHTML = out;
    }

    function updateUI(data) {
      const st = data.status || {};
      const history = data.history || [];
      const gpu = data.gpu || {};
      const ckpts = data.checkpoints || {};

      const [label, cls] = STATUS_MAP[st.status] || [String(st.status || "IDLE").toUpperCase(), ""];
      const badge = document.getElementById("statusBadge");
      badge.textContent = label;
      badge.className = "badge " + cls;

      const arch = st.architecture ? `Model: ${st.architecture}` : "Model: —";
      const classes = Array.isArray(st.classes) ? `Classes: ${st.classes.join(", ")}` : "";
      const bsInfo = st.batch_size ? `Batch: ${st.batch_size} × Accum ${st.grad_accum_steps || 1}` : "";
      document.getElementById("metaLine").textContent =
        [arch, classes, bsInfo, st.amp_enabled ? "AMP FP16" : ""].filter(Boolean).join(" • ") || "AI Behavior Detection System • Local Monitor";

      document.getElementById("idleBanner").classList.toggle("hidden", !(st.status === "idle" && history.length === 0));
      const errBanner = document.getElementById("errorBanner");
      if (st.error_message) {
        errBanner.textContent = "Lỗi huấn luyện: " + st.error_message;
        errBanner.classList.remove("hidden");
      } else {
        errBanner.classList.add("hidden");
      }

      const curEp = Number(st.current_epoch || 0);
      const doneEp = Number(st.epochs_completed || history.length || 0);
      const totEp = Number(st.total_epochs || doneEp || 0);
      document.getElementById("kpiEpoch").textContent = `${st.status === "running" ? curEp : doneEp} / ${totEp}`;
      document.getElementById("kpiPhase").textContent =
        `Pha: ${st.phase || "—"} • Thời gian: ${fmtTime(st.elapsed_sec)}`;

      document.getElementById("kpiBestF1").textContent = fmtNum(st.best_metric_value, 4);
      document.getElementById("kpiBestEpoch").textContent =
        st.best_epoch ? `Best epoch #${st.best_epoch} (${st.best_metric_name || "macro_f1"})` : "Chưa có checkpoint tốt nhất";

      const trLoss = st.live_train_loss ?? (history.length ? history[history.length - 1].train_loss : null);
      const trAcc = st.live_train_accuracy ?? (history.length ? history[history.length - 1].train_accuracy : null);
      const valLoss = st.last_val_loss ?? (history.length ? history[history.length - 1].val_loss : null);
      const valAcc = st.last_val_accuracy ?? (history.length ? history[history.length - 1].val_accuracy : null);
      document.getElementById("kpiLossAcc").textContent =
        trLoss !== null ? `${fmtNum(trLoss, 3)} / ${fmtPct(trAcc)}` : "—";
      document.getElementById("kpiValSummary").textContent =
        valLoss !== null ? `Val Loss: ${fmtNum(valLoss, 3)} • Val Acc: ${fmtPct(valAcc)}` : "Val: chưa có";

      const peakVram = Number(st.gpu_peak_allocated_mb || 0);
      const totalVram = Number(st.total_vram_mb || gpu.total_vram_mb || 0);
      document.getElementById("kpiVram").textContent =
        totalVram > 0 ? `${peakVram.toFixed(0)} / ${totalVram.toFixed(0)} MB` : "CPU";
      document.getElementById("kpiGpuName").textContent =
        gpu.gpu_name ? `${gpu.gpu_name} (CUDA ${gpu.cuda_version || ""})` : "Không có CUDA GPU";

      const epochPct = totEp > 0 ? Math.min(100, Math.round((doneEp / totEp) * 100)) : 0;
      document.getElementById("epochBar").style.width = epochPct + "%";
      document.getElementById("epochPctText").textContent = `${doneEp}/${totEp} epoch (${epochPct}%)`;

      const curB = Number(st.current_batch || 0);
      const totB = Number(st.total_batches || 0);
      const batchPct = totB > 0 ? Math.min(100, Math.round((curB / totB) * 100)) : (st.status === "completed" ? 100 : 0);
      document.getElementById("batchBar").style.width = batchPct + "%";
      document.getElementById("batchLabel").textContent =
        st.phase === "val" ? "Batch Validation hiện tại" : "Batch Training hiện tại";
      document.getElementById("batchPctText").textContent = `${curB} / ${totB} (${batchPct}%)`;

      renderLineChart("lossChart", history, [
        { key: "train_loss", color: "#38bdf8" },
        { key: "val_loss", color: "#f87171" }
      ]);
      renderLineChart("scoreChart", history, [
        { key: "train_accuracy", color: "#4ade80" },
        { key: "val_accuracy", color: "#fbbf24" },
        { key: "val_macro_f1", color: "#c084fc" }
      ], [0, 1]);

      const bestC = ckpts.best && ckpts.best.exists ? `best_model.pth (${ckpts.best.size_mb} MB)` : "best: chưa có";
      const latC = ckpts.latest && ckpts.latest.exists ? `latest_model.pth (${ckpts.latest.size_mb} MB)` : "latest: chưa có";
      document.getElementById("ckptInfo").textContent = `${bestC} • ${latC}`;

      const tbody = document.getElementById("historyBody");
      if (history.length === 0) {
        tbody.innerHTML = '<tr><td colspan="9" style="text-align:center;color:var(--muted);">Chưa có dữ liệu epoch.</td></tr>';
      } else {
        const rows = [...history].reverse().map(r => `
          <tr>
            <td>#${r.epoch}${r.is_best ? '<span class="tag-best">BEST</span>' : ''}</td>
            <td>${fmtNum(r.train_loss, 4)}</td>
            <td>${fmtPct(r.train_accuracy)}</td>
            <td>${fmtNum(r.val_loss, 4)}</td>
            <td>${fmtPct(r.val_accuracy)}</td>
            <td><strong>${fmtNum(r.val_macro_f1, 4)}</strong></td>
            <td>${r.learning_rate !== undefined ? Number(r.learning_rate).toExponential(1) : "—"}</td>
            <td>${r.gpu_peak_allocated_mb !== undefined ? Number(r.gpu_peak_allocated_mb).toFixed(0) + " MB" : "—"}</td>
            <td>${fmtTime(r.epoch_time_sec)}</td>
          </tr>
        `).join("");
        tbody.innerHTML = rows;
      }

      const logs = data.recent_logs || [];
      document.getElementById("logPathHint").textContent = data.logs_dir || "";
      const logBox = document.getElementById("logsBox");
      logBox.textContent = logs.length ? logs.join("\n") : "Chưa có log huấn luyện.";
      logBox.scrollTop = logBox.scrollHeight;

      document.getElementById("lastSync").textContent = "Cập nhật: " + new Date().toLocaleTimeString();
    }

    async function fetchState() {
      try {
        const resp = await fetch("/api/training/state", { cache: "no-store" });
        if (!resp.ok) return;
        const data = await resp.json();
        updateUI(data);
      } catch (e) {
        document.getElementById("lastSync").textContent = "Mất kết nối tới server cục bộ";
      }
    }

    function toggleAutoRefresh() {
      autoRefresh = !autoRefresh;
      document.getElementById("toggleAutoBtn").textContent =
        autoRefresh ? "Tự cập nhật: BẬT (2s)" : "Tự cập nhật: TẮT";
      if (autoRefresh) {
        fetchState();
        timerId = setInterval(fetchState, 2000);
      } else if (timerId) {
        clearInterval(timerId);
        timerId = null;
      }
    }

    fetchState();
    timerId = setInterval(fetchState, 2000);
  </script>
</body>
</html>
"""
