const imageInput = document.getElementById("imageInput");
const inputPreview = document.getElementById("inputPreview");
const runButton = document.getElementById("runButton");
const clearButton = document.getElementById("clearButton");
const tamperPercent = document.getElementById("tamperPercent");
const tamperPercentValue = document.getElementById("tamperPercentValue");
const attackType = document.getElementById("attackType");
const tamperMode = document.getElementById("tamperMode");
const gammaInput = document.getElementById("gammaInput");

const tamperModeOptions = {
  mean: [
    { value: "mean_64", label: "Mean Attack (64x64)" },
    { value: "mean_48", label: "Mean Attack (48x48)" },
    { value: "mean_32", label: "Mean Attack (32x32)" },
  ],
  collage: [
    { value: "collage_mask", label: "Collage Attack (paper mask ~13%)" },
  ],
};

function fmt(value, digits = 2) {
  if (value === null || value === undefined) return "—";
  if (!Number.isFinite(value)) return "∞";
  return Number(value).toFixed(digits);
}

function updateSliderLabel() {
  tamperPercentValue.textContent = `${tamperPercent.value}%`;
}

function rebuildTamperModes() {
  const options = tamperModeOptions[attackType.value] || tamperModeOptions.mean;
  const previous = tamperMode.value;
  tamperMode.innerHTML = options
    .map((option) => `<option value="${option.value}">${option.label}</option>`)
    .join("");
  tamperMode.value = options.some((option) => option.value === previous) ? previous : options[0].value;
}

function metricRow(source, psnrW, psnrA, psnrR, tpr, tnr, nc) {
  return `
    <tr>
      <td class="metric-source">${source}</td>
      <td>${psnrW}</td>
      <td>${psnrA}</td>
      <td>${psnrR}</td>
      <td>${tpr}</td>
      <td>${tnr}</td>
      <td>${nc}</td>
    </tr>
  `;
}

function activePaperCase(data) {
  return data.paper_benchmarks[data.paper_key || "mean_attack_figure16"];
}

function renderMetrics(data) {
  const body = document.getElementById("metricsBody");
  const current = data.current_metrics;
  const paperCase = activePaperCase(data);
  const currentLabel = data.mode === "paper" ? "Paper Default View" : "Current Run";

  body.innerHTML = [
    metricRow(
      currentLabel,
      fmt(current.psnr_watermarked),
      fmt(current.psnr_attacked),
      fmt(current.psnr_restored),
      fmt(current.tpr, 1),
      fmt(current.tnr, 1),
      fmt(current.nc, 4),
    ),
    metricRow(
      `Paper: This Algorithm (${data.attack_family === "collage" ? "Fig. 17" : "Fig. 16"})`,
      fmt(paperCase.paper_watermarked_psnr),
      "—",
      fmt(paperCase.this_algorithm_restored_psnr),
      paperCase.paper_tpr_note,
      paperCase.paper_tnr_note,
      "1.0000",
    ),
    metricRow(
      "Paper: Literature [3]",
      fmt(data.paper_benchmarks.table2_psnr[0].literature_3),
      "—",
      fmt(paperCase.literature_3_restored_psnr),
      paperCase.literature_3_tpr_note,
      "—",
      "—",
    ),
    metricRow(
      "Paper: Literature [25]",
      "—",
      "—",
      fmt(paperCase.literature_25_restored_psnr),
      paperCase.literature_25_tpr_note,
      "—",
      "—",
    ),
  ].join("");

  if (data.captions?.metrics_note) {
    document.getElementById("metricsNote").textContent = data.captions.metrics_note;
  }
}

function renderChart(data) {
  const chartHost = document.getElementById("chartHost");
  const paperCase = activePaperCase(data);
  const bars = [
    { label: "This Algorithm", value: paperCase.this_algorithm_restored_psnr, color: "#2a9d74" },
    { label: "Literature [3]", value: paperCase.literature_3_restored_psnr || 0, color: "#c7bfb0", note: paperCase.literature_3_restored_psnr ? null : "N/A" },
    { label: "Literature [25]", value: paperCase.literature_25_restored_psnr, color: "#4388cf" },
  ];
  const chartHeight = 320;
  const chartWidth = 860;
  const margin = { top: 20, right: 26, bottom: 72, left: 54 };
  const innerHeight = chartHeight - margin.top - margin.bottom;
  const innerWidth = chartWidth - margin.left - margin.right;
  const maxValue = 80;
  const thresholdValue = 30;
  const barWidth = 110;
  const gap = (innerWidth - barWidth * bars.length) / (bars.length + 1);

  const barsSvg = bars.map((bar, index) => {
    const x = margin.left + gap + index * (barWidth + gap);
    const barHeight = (bar.value / maxValue) * innerHeight;
    const y = margin.top + innerHeight - barHeight;
    const topLabel = bar.value ? fmt(bar.value) : (bar.note || "N/A");
    return `
      <g>
        <rect x="${x}" y="${y}" width="${barWidth}" height="${barHeight}" rx="6" fill="${bar.color}"></rect>
        <text x="${x + barWidth / 2}" y="${y - 8}" text-anchor="middle" font-size="16" font-family="Courier New">${topLabel}</text>
        <text x="${x + barWidth / 2}" y="${chartHeight - 28}" text-anchor="middle" font-size="15" font-family="Courier New">${bar.label}</text>
      </g>
    `;
  }).join("");

  const gridLines = [0, 20, 40, 60, 80].map((value) => {
    const y = margin.top + innerHeight - (value / maxValue) * innerHeight;
    return `
      <g>
        <line x1="${margin.left}" y1="${y}" x2="${chartWidth - margin.right}" y2="${y}" stroke="#dfe5f0" stroke-width="1"></line>
        <text x="${margin.left - 12}" y="${y + 5}" text-anchor="end" font-size="13" fill="#5e6e86" font-family="Courier New">${value}</text>
      </g>
    `;
  }).join("");

  const thresholdY = margin.top + innerHeight - (thresholdValue / maxValue) * innerHeight;
  const thresholdLabelX = margin.left + 12;
  const thresholdLabelY = Math.max(margin.top + 16, thresholdY - 10);
  chartHost.innerHTML = `
    <svg viewBox="0 0 ${chartWidth} ${chartHeight}" role="img" aria-label="Paper attack comparison chart">
      ${gridLines}
      <line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${margin.top + innerHeight}" stroke="#475872" stroke-width="1.5"></line>
      <line x1="${margin.left}" y1="${margin.top + innerHeight}" x2="${chartWidth - margin.right}" y2="${margin.top + innerHeight}" stroke="#475872" stroke-width="1.5"></line>
      <line x1="${margin.left}" y1="${thresholdY}" x2="${chartWidth - margin.right}" y2="${thresholdY}" stroke="#d2473f" stroke-width="1.5" stroke-dasharray="7 5"></line>
      <rect x="${thresholdLabelX - 6}" y="${thresholdLabelY - 14}" width="126" height="20" rx="4" fill="rgba(255, 254, 250, 0.92)"></rect>
      <text x="${thresholdLabelX}" y="${thresholdLabelY}" text-anchor="start" font-size="14" fill="#d2473f" font-family="Courier New">30 dB threshold</text>
      ${barsSvg}
    </svg>
  `;

  if (data.captions?.chart_note) {
    document.getElementById("chartNote").textContent = data.captions.chart_note;
  }
}

function updateImages(data) {
  const images = data.images;
  const mapping = {
    "img-original": images.original,
    "img-watermarked": images.watermarked,
    "img-tampered": images.tampered,
    "img-detection-self": images.detection_self,
    "img-detection-lit3": images.detection_lit3,
    "img-detection-lit25": images.detection_lit25,
    "img-restored-self": images.restored_self,
    "img-restored-lit3": images.restored_lit3,
    "img-restored-lit25": images.restored_lit25,
    "img-decomposition": images.decomposition_map,
  };
  Object.entries(mapping).forEach(([id, src]) => {
    document.getElementById(id).src = src;
  });
  inputPreview.src = images.original;

  document.getElementById("cap-watermarked").textContent = data.captions?.watermarked || "";
  document.getElementById("cap-tampered").textContent = data.captions?.tampered || "";
  document.getElementById("cap-detection-self").textContent = data.captions?.detection_self || "";
  document.getElementById("cap-detection-lit3").textContent = data.captions?.detection_lit3 || "";
  document.getElementById("cap-detection-lit25").textContent = data.captions?.detection_lit25 || "";
  document.getElementById("cap-restored-self").textContent = data.captions?.restored_self || "";
  document.getElementById("cap-restored-lit3").textContent = data.captions?.restored_lit3 || "";
  document.getElementById("cap-restored-lit25").textContent = data.captions?.restored_lit25 || "";

  document.getElementById("downloadWatermarked").href = images.watermarked;
  document.getElementById("downloadTampered").href = images.tampered;
  document.getElementById("downloadRestored").href = images.restored_self;

  const counts = data.counts;
  document.getElementById("decompositionNote").textContent =
    `Threshold entropy selected automatically at ${fmt(data.entropy_threshold, 3)}. Total blocks: ${counts.total_blocks}; homogeneous: ${counts.homogeneous_blocks}; non-homogeneous: ${counts.nonhomogeneous_blocks}; smooth 4x4 blocks: ${counts.smooth_blocks}; texture 4x4 blocks: ${counts.texture_blocks}.`;
}

async function runDemo() {
  runButton.classList.add("loading");
  runButton.disabled = true;
  try {
    const form = new FormData();
    if (imageInput.files[0]) {
      form.append("image", imageInput.files[0]);
    }
    form.append("attack_type", attackType.value);
    form.append("tamper_mode", tamperMode.value);
    form.append("tamper_percent", tamperPercent.value);
    form.append("gamma", gammaInput.value);

    const response = await fetch("/api/run", {
      method: "POST",
      body: form,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "The server returned an unknown error.");
    }
    updateImages(data);
    renderMetrics(data);
    renderChart(data);
  } catch (error) {
    window.alert(error.message);
  } finally {
    runButton.classList.remove("loading");
    runButton.disabled = false;
  }
}

imageInput.addEventListener("change", () => {
  if (imageInput.files[0]) {
    inputPreview.src = URL.createObjectURL(imageInput.files[0]);
  }
});

attackType.addEventListener("change", () => {
  rebuildTamperModes();
  runDemo();
});

tamperPercent.addEventListener("input", updateSliderLabel);
runButton.addEventListener("click", runDemo);

clearButton.addEventListener("click", () => {
  imageInput.value = "";
  attackType.value = "mean";
  rebuildTamperModes();
  tamperMode.value = "mean_64";
  tamperPercent.value = "15";
  gammaInput.value = "0.3";
  updateSliderLabel();
  runDemo();
});

rebuildTamperModes();
updateSliderLabel();
runDemo();
