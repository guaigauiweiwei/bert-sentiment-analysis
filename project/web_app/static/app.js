const nav = document.getElementById("nav");
const views = document.querySelectorAll(".view");
const navItems = document.querySelectorAll(".nav-item");

const input = document.getElementById("textInput");
const charCount = document.getElementById("charCount");
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");
const resultCard = document.getElementById("resultCard");
const analysisElapsed = document.getElementById("analysisElapsed");
const historyList = document.getElementById("historyList");
const totalCount = document.getElementById("totalCount");
const statusBox = document.getElementById("statusBox");

const overviewModel = document.getElementById("overviewModel");
const overviewDevice = document.getElementById("overviewDevice");
const overviewPad = document.getElementById("overviewPad");
const overviewTotal = document.getElementById("overviewTotal");
const overviewAvgConfidence = document.getElementById("overviewAvgConfidence");

const sentimentChart = document.getElementById("sentimentChart");
const confidenceChart = document.getElementById("confidenceChart");
const domainChart = document.getElementById("domainChart");

const comparisonTableBody = document.querySelector("#comparisonTable tbody");
const robustnessTableBody = document.querySelector("#robustnessTable tbody");
const domainTableBody = document.querySelector("#domainTable tbody");

let appState = {
  status: null,
  experiments: null,
  domains: null,
};

function percent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function updateCount() {
  charCount.textContent = `${input.value.length} / 500`;
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[char]));
}

function sentimentClass(label) {
  return label === 1 ? "positive" : "negative";
}

function setActiveView(viewName) {
  navItems.forEach((item) => {
    item.classList.toggle("active", item.dataset.view === viewName);
  });
  views.forEach((view) => {
    view.classList.toggle("active", view.dataset.view === viewName);
  });
}

function renderResult(result) {
  const cls = sentimentClass(result.label);
  analysisElapsed.textContent = `${result.elapsed_ms} ms`;
  resultCard.innerHTML = `
    <div class="result-main">
      <div>
        <div class="meta-label">情感分类结果</div>
        <div class="sentiment ${cls}">${result.sentiment}</div>
      </div>
      <div>
        <div class="meta-label">置信度</div>
        <div class="confidence">${percent(result.confidence)}</div>
      </div>
    </div>
    <div class="prob-row">
      <span>正面</span>
      <div class="bar"><span class="pos" style="width:${percent(result.probabilities.positive)}"></span></div>
      <strong>${percent(result.probabilities.positive)}</strong>
    </div>
    <div class="prob-row">
      <span>负面</span>
      <div class="bar"><span class="neg" style="width:${percent(result.probabilities.negative)}"></span></div>
      <strong>${percent(result.probabilities.negative)}</strong>
    </div>
  `;
}

function renderHistory(history) {
  if (!history.length) {
    historyList.innerHTML = `<div class="empty">暂无分析记录</div>`;
    return;
  }
  historyList.innerHTML = history.map((item) => {
    const cls = sentimentClass(item.label);
    return `
      <div class="history-item">
        <div class="tag ${cls}">${item.sentiment}</div>
        <div class="history-text" title="${escapeHtml(item.text)}">${escapeHtml(item.text)}</div>
        <div class="history-conf">置信度 ${percent(item.confidence)}</div>
        <div class="history-time">${item.created_at}</div>
      </div>
    `;
  }).join("");
}

function roundRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
  ctx.fill();
}

function drawSentimentChart(stats) {
  const ctx = sentimentChart.getContext("2d");
  const w = sentimentChart.width;
  const h = sentimentChart.height;
  ctx.clearRect(0, 0, w, h);
  const total = Math.max(stats.total, 1);
  const data = [
    { label: "正面", value: stats.positive, color: "#16a34a" },
    { label: "负面", value: stats.negative, color: "#dc2626" },
  ];
  const maxBar = 220;
  data.forEach((item, index) => {
    const y = 70 + index * 88;
    const barWidth = Math.round((item.value / total) * maxBar);
    ctx.fillStyle = "#e7edf6";
    roundRect(ctx, 96, y, maxBar, 18, 9);
    ctx.fillStyle = item.color;
    roundRect(ctx, 96, y, barWidth, 18, 9);
    ctx.fillStyle = "#172033";
    ctx.font = "15px Microsoft YaHei";
    ctx.fillText(item.label, 40, y + 14);
    ctx.fillStyle = "#697386";
    ctx.fillText(`${item.value} 条`, 336, y + 14);
  });
}

function drawConfidenceChart(history) {
  const ctx = confidenceChart.getContext("2d");
  const w = confidenceChart.width;
  const h = confidenceChart.height;
  ctx.clearRect(0, 0, w, h);
  const points = history.slice().reverse().map((item) => item.confidence);

  ctx.strokeStyle = "#dfe6f0";
  ctx.lineWidth = 1;
  for (let i = 0; i < 4; i++) {
    const y = 36 + i * 52;
    ctx.beginPath();
    ctx.moveTo(48, y);
    ctx.lineTo(w - 20, y);
    ctx.stroke();
  }
  if (!points.length) {
    ctx.fillStyle = "#697386";
    ctx.font = "14px Microsoft YaHei";
    ctx.fillText("暂无置信度数据", 136, 140);
    return;
  }
  const left = 52;
  const right = w - 28;
  const top = 28;
  const bottom = h - 36;
  const step = points.length > 1 ? (right - left) / (points.length - 1) : 0;

  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  points.forEach((value, index) => {
    const x = left + index * step;
    const y = bottom - value * (bottom - top);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  points.forEach((value, index) => {
    const x = left + index * step;
    const y = bottom - value * (bottom - top);
    ctx.fillStyle = "#2563eb";
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  });
}

function drawDomainChart(rows) {
  const ctx = domainChart.getContext("2d");
  const w = domainChart.width;
  const h = domainChart.height;
  ctx.clearRect(0, 0, w, h);

  const values = rows.map((row) => Number(row.f1));
  const labels = rows.map((row) => row.domain_name);
  const colors = ["#4C78A8", "#54A24B", "#F58518"];
  const left = 64;
  const right = w - 24;
  const top = 28;
  const bottom = h - 56;
  const chartHeight = bottom - top;
  const chartWidth = right - left;
  const max = 0.98;
  const min = 0.88;
  const barWidth = 120;
  const gap = (chartWidth - barWidth * values.length) / (values.length + 1);

  ctx.strokeStyle = "#dfe6f0";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const y = top + (chartHeight / 5) * i;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    const val = (max - ((max - min) / 5) * i).toFixed(2);
    ctx.fillStyle = "#697386";
    ctx.font = "13px Microsoft YaHei";
    ctx.fillText(val, 18, y + 4);
  }

  values.forEach((value, index) => {
    const x = left + gap * (index + 1) + barWidth * index;
    const barHeight = ((value - min) / (max - min)) * chartHeight;
    const y = bottom - barHeight;
    ctx.fillStyle = colors[index];
    roundRect(ctx, x, y, barWidth, barHeight, 8);
    ctx.fillStyle = "#172033";
    ctx.font = "14px Microsoft YaHei";
    ctx.fillText(value.toFixed(4), x + 24, y - 8);
    ctx.fillText(labels[index], x + 18, bottom + 24);
  });
}

function renderSnapshot(data) {
  appState.status = data;
  const stats = data.stats || { total: 0, positive: 0, negative: 0, avg_confidence: 0 };
  totalCount.textContent = `共 ${stats.total} 条`;
  statusBox.textContent = `${data.model} | ${data.device} | max_len=${data.pad_size}`;
  overviewModel.textContent = data.model;
  overviewDevice.textContent = data.device;
  overviewPad.textContent = data.pad_size;
  overviewTotal.textContent = stats.total;
  overviewAvgConfidence.textContent = percent(stats.avg_confidence || 0);
  renderHistory(data.history || []);
  drawSentimentChart(stats);
  drawConfidenceChart(data.history || []);
}

function renderComparisonTable(rows) {
  comparisonTableBody.innerHTML = rows.map((row) => `
    <tr>
      <td>${row.model}</td>
      <td>${row.dataset_label}</td>
      <td>${row.accuracy.toFixed(4)}</td>
      <td>${row.precision.toFixed(4)}</td>
      <td>${row.recall.toFixed(4)}</td>
      <td>${row.f1.toFixed(4)}</td>
    </tr>
  `).join("");
}

function renderRobustnessTable(rows) {
  robustnessTableBody.innerHTML = rows.map((row) => `
    <tr>
      <td>${row.label}</td>
      <td>${row.SVM.toFixed(4)}</td>
      <td>${row.CNN.toFixed(4)}</td>
      <td>${row.BiLSTM.toFixed(4)}</td>
      <td>${row.BERT.toFixed(4)}</td>
      <td>${row.ImprovedBert.toFixed(4)}</td>
    </tr>
  `).join("");
}

function renderDomainTable(rows) {
  domainTableBody.innerHTML = rows.map((row) => `
    <tr>
      <td>${row.domain_name}</td>
      <td>${row.test_samples}</td>
      <td>${row.avg_text_length.toFixed(2)}</td>
      <td>${percent(row.positive_ratio)}</td>
      <td>${row.accuracy.toFixed(4)}</td>
      <td>${row.precision.toFixed(4)}</td>
      <td>${row.recall.toFixed(4)}</td>
      <td>${row.f1.toFixed(4)}</td>
    </tr>
  `).join("");
  drawDomainChart(rows);
}

async function analyze() {
  const text = input.value.trim();
  if (!text) {
    resultCard.innerHTML = `<div class="muted">请输入需要分析的中文文本。</div>`;
    return;
  }
  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "分析中...";
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json();
    if (!data.ok) throw new Error(data.error || "分析失败");
    renderResult(data.result);
    renderSnapshot(data);
    setActiveView("analysis");
  } catch (error) {
    resultCard.innerHTML = `<div class="muted">${escapeHtml(error.message)}</div>`;
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "开始分析";
  }
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    if (!data.ok) throw new Error("状态加载失败");
    renderSnapshot(data);
  } catch {
    statusBox.textContent = "服务未连接";
  }
}

async function loadExperiments() {
  try {
    const response = await fetch("/api/experiments");
    const data = await response.json();
    if (!data.ok) throw new Error("实验结果加载失败");
    appState.experiments = data;
    renderComparisonTable(data.comparison || []);
    renderRobustnessTable(data.robustness || []);
  } catch {
    comparisonTableBody.innerHTML = `<tr><td colspan="6">实验结果加载失败</td></tr>`;
    robustnessTableBody.innerHTML = `<tr><td colspan="6">鲁棒性结果加载失败</td></tr>`;
  }
}

async function loadDomainResults() {
  try {
    const response = await fetch("/api/domain-results");
    const data = await response.json();
    if (!data.ok) throw new Error("分领域结果加载失败");
    appState.domains = data;
    renderDomainTable(data.rows || []);
  } catch {
    domainTableBody.innerHTML = `<tr><td colspan="8">分领域结果加载失败</td></tr>`;
  }
}

nav.addEventListener("click", (event) => {
  const button = event.target.closest(".nav-item");
  if (!button) return;
  setActiveView(button.dataset.view);
});

input.addEventListener("input", updateCount);
analyzeBtn.addEventListener("click", analyze);
clearBtn.addEventListener("click", () => {
  input.value = "";
  updateCount();
  analysisElapsed.textContent = "等待分析";
  resultCard.innerHTML = `<div class="muted">分析结果会显示在这里</div>`;
});
input.addEventListener("keydown", (event) => {
  if (event.ctrlKey && event.key === "Enter") analyze();
});

updateCount();
loadStatus();
loadExperiments();
loadDomainResults();
