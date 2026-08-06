const $ = (selector) => document.querySelector(selector);

const elements = {
  systemState: $("#systemState"),
  systemStateText: $("#systemStateText"),
  deviceLabel: $("#deviceLabel"),
  dropzone: $("#dropzone"),
  videoInput: $("#videoInput"),
  dropTitle: $("#dropTitle"),
  dropSubtitle: $("#dropSubtitle"),
  threshold: $("#threshold"),
  thresholdValue: $("#thresholdValue"),
  renderVideo: $("#renderVideo"),
  submitButton: $("#submitButton"),
  progressCard: $("#progressCard"),
  progressTitle: $("#progressTitle"),
  progressPercent: $("#progressPercent"),
  progressBar: $("#progressBar"),
  pipelineSteps: $("#pipelineSteps"),
  results: $("#results"),
  riskCard: $("#riskCard"),
  riskStatus: $("#riskStatus"),
  maxScore: $("#maxScore"),
  riskMeter: $("#riskMeter"),
  thresholdMarker: $("#thresholdMarker"),
  peakSegment: $("#peakSegment"),
  meanScore: $("#meanScore"),
  abnormalRatio: $("#abnormalRatio"),
  totalTime: $("#totalTime"),
  segmentCount: $("#segmentCount"),
  scoreChart: $("#scoreChart"),
  downloadButton: $("#downloadButton"),
  videoCard: $("#videoCard"),
  resultVideo: $("#resultVideo"),
  errorCard: $("#errorCard"),
  errorMessage: $("#errorMessage"),
  retryButton: $("#retryButton"),
};

let selectedFile = null;
let pollingTimer = null;

const stageOrder = ["initializing", "extracting", "scoring", "rendering", "finalizing"];
const stageLabels = {
  queued: "任务已进入队列",
  initializing: "正在加载检测引擎",
  extracting: "正在提取 I3D 特征",
  scoring: "正在计算时序风险",
  rendering: "正在渲染标注视频",
  finalizing: "正在生成检测报告",
  completed: "检测完成",
};

function formatBytes(bytes) {
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

function setFile(file) {
  if (!file) return;
  selectedFile = file;
  elements.dropTitle.textContent = file.name;
  elements.dropSubtitle.textContent = `${formatBytes(file.size)} · 已准备上传`;
  elements.submitButton.disabled = false;
}

function updateProgress(stage, percent) {
  elements.progressTitle.textContent = stageLabels[stage] || stage;
  elements.progressPercent.textContent = `${percent}%`;
  elements.progressBar.style.width = `${percent}%`;
  const current = stageOrder.indexOf(stage);
  elements.pipelineSteps.querySelectorAll("span").forEach((node) => {
    const index = stageOrder.indexOf(node.dataset.stage);
    node.classList.toggle("active", index === current);
    node.classList.toggle("done", current > index || stage === "completed");
  });
}

function showError(message) {
  clearTimeout(pollingTimer);
  elements.progressCard.classList.add("hidden");
  elements.results.classList.add("hidden");
  elements.errorMessage.textContent = message;
  elements.errorCard.classList.remove("hidden");
  elements.submitButton.disabled = false;
}

function drawTimeline(scores, threshold) {
  const canvas = elements.scoreChart;
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);

  const width = rect.width;
  const height = rect.height;
  const pad = { left: 5, right: 5, top: 14, bottom: 15 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const x = (index) => pad.left + (index / Math.max(scores.length - 1, 1)) * innerW;
  const y = (score) => pad.top + (1 - score) * innerH;

  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(255,255,255,.06)";
  ctx.lineWidth = 1;
  [0, 0.25, 0.5, 0.75, 1].forEach((tick) => {
    ctx.beginPath(); ctx.moveTo(pad.left, y(tick)); ctx.lineTo(width - pad.right, y(tick)); ctx.stroke();
  });

  ctx.setLineDash([5, 6]);
  ctx.strokeStyle = "rgba(255,255,255,.58)";
  ctx.beginPath(); ctx.moveTo(pad.left, y(threshold)); ctx.lineTo(width - pad.right, y(threshold)); ctx.stroke();
  ctx.setLineDash([]);

  const gradient = ctx.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, "rgba(255,103,77,.30)");
  gradient.addColorStop(1, "rgba(255,103,77,0)");
  ctx.beginPath();
  scores.forEach((score, index) => index ? ctx.lineTo(x(index), y(score)) : ctx.moveTo(x(index), y(score)));
  ctx.lineTo(x(scores.length - 1), height - pad.bottom);
  ctx.lineTo(pad.left, height - pad.bottom);
  ctx.closePath();
  ctx.fillStyle = gradient;
  ctx.fill();

  ctx.beginPath();
  scores.forEach((score, index) => index ? ctx.lineTo(x(index), y(score)) : ctx.moveTo(x(index), y(score)));
  ctx.strokeStyle = "#ff674d";
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.stroke();
}

function showResults(result) {
  const summary = result.summary;
  const threshold = Number(elements.threshold.value);
  const abnormal = summary.is_abnormal;
  elements.progressCard.classList.add("hidden");
  elements.errorCard.classList.add("hidden");
  elements.results.classList.remove("hidden");
  elements.riskCard.classList.toggle("normal", !abnormal);
  elements.riskStatus.textContent = abnormal ? "ANOMALY" : "NORMAL";
  elements.maxScore.textContent = summary.maximum.toFixed(3);
  elements.riskMeter.style.width = `${Math.min(summary.maximum * 100, 100)}%`;
  elements.thresholdMarker.style.left = `${threshold * 100}%`;
  elements.peakSegment.textContent = summary.peak_segment + 1;
  elements.meanScore.textContent = summary.mean.toFixed(3);
  elements.abnormalRatio.textContent = `${(summary.abnormal_ratio * 100).toFixed(1)}%`;
  elements.totalTime.textContent = `${result.timings.total_s.toFixed(1)}s`;
  elements.segmentCount.textContent = `${result.num_segments} 个时间片`;
  drawTimeline(result.scores, threshold);

  if (result.result_video) {
    const videoUrl = `${result.result_video}?t=${Date.now()}`;
    elements.videoCard.classList.remove("hidden");
    elements.downloadButton.classList.remove("hidden");
    elements.downloadButton.href = videoUrl;
    elements.resultVideo.src = videoUrl;
  } else {
    elements.videoCard.classList.add("hidden");
    elements.downloadButton.classList.add("hidden");
  }
  elements.submitButton.disabled = false;
  elements.results.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function pollJob(url) {
  try {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error(`任务状态请求失败 (${response.status})`);
    const job = await response.json();
    updateProgress(job.stage, job.progress);
    if (job.status === "completed") return showResults(job.result);
    if (job.status === "failed") return showError(job.error || "检测任务失败");
    pollingTimer = setTimeout(() => pollJob(url), 900);
  } catch (error) {
    showError(error.message);
  }
}

async function submit() {
  if (!selectedFile) return;
  clearTimeout(pollingTimer);
  elements.submitButton.disabled = true;
  elements.results.classList.add("hidden");
  elements.errorCard.classList.add("hidden");
  elements.progressCard.classList.remove("hidden");
  updateProgress("queued", 1);
  elements.progressCard.scrollIntoView({ behavior: "smooth", block: "center" });

  const form = new FormData();
  form.append("file", selectedFile);
  const params = new URLSearchParams({
    threshold: elements.threshold.value,
    render_video: elements.renderVideo.checked,
  });
  try {
    const response = await fetch(`/api/jobs?${params}`, { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || `上传失败 (${response.status})`);
    pollJob(payload.status_url);
  } catch (error) {
    showError(error.message);
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) throw new Error("health check failed");
    const health = await response.json();
    elements.systemState.classList.add(health.status === "ready" ? "ready" : "failed");
    elements.systemStateText.textContent = health.status === "ready" ? "服务已就绪" : "模型配置不完整";
    elements.deviceLabel.textContent = String(health.device || "auto").toUpperCase();
  } catch {
    elements.systemState.classList.add("failed");
    elements.systemStateText.textContent = "无法连接服务";
  }
}

elements.videoInput.addEventListener("change", (event) => setFile(event.target.files[0]));
elements.threshold.addEventListener("input", () => {
  elements.thresholdValue.value = Number(elements.threshold.value).toFixed(2);
});
elements.dropzone.addEventListener("dragover", (event) => {
  event.preventDefault(); elements.dropzone.classList.add("dragging");
});
elements.dropzone.addEventListener("dragleave", () => elements.dropzone.classList.remove("dragging"));
elements.dropzone.addEventListener("drop", (event) => {
  event.preventDefault(); elements.dropzone.classList.remove("dragging"); setFile(event.dataTransfer.files[0]);
});
elements.submitButton.addEventListener("click", submit);
elements.retryButton.addEventListener("click", () => {
  elements.errorCard.classList.add("hidden");
  elements.submitButton.disabled = !selectedFile;
  window.scrollTo({ top: 0, behavior: "smooth" });
});
window.addEventListener("resize", () => {
  if (!elements.results.classList.contains("hidden") && elements.scoreChart.dataset.scores) {
    drawTimeline(JSON.parse(elements.scoreChart.dataset.scores), Number(elements.threshold.value));
  }
});

const originalShowResults = showResults;
showResults = (result) => {
  elements.scoreChart.dataset.scores = JSON.stringify(result.scores);
  originalShowResults(result);
};

checkHealth();
