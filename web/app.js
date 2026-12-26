const FIELDS = [
  "temp_max_c",
  "temp_min_c",
  "humidity_min",
  "wind_speed",
  "rain_today_mm",
  "rain_5d_mm",
  "temp_5d_c",
  "humidity_5d_min",
  "wind_5d_mean",
  "elevation_m",
  "slope_deg",
  "population",
  "fire_stations_10km",
  "land_cover_code",
];

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 50;

let presetsById = {};
let lastRequestId = null;

const tabPredict = document.getElementById("tab-predict");
const tabMonitor = document.getElementById("tab-monitor");
const viewPredict = document.getElementById("view-predict");
const viewMonitor = document.getElementById("view-monitor");
const degradedBanner = document.getElementById("degradedBanner");
const errorBanner = document.getElementById("errorBanner");
const submitBtn = document.getElementById("submitBtn");
const form = document.getElementById("fireForm");
const resultPanel = document.getElementById("resultPanel");
const placeholder = document.getElementById("placeholder");
const resultBox = document.getElementById("resultBox");
const presetMeta = document.getElementById("presetMeta");
const feedbackSaved = document.getElementById("feedbackSaved");
const historyDetails = document.getElementById("historyDetails");
const historySummary = document.getElementById("historySummary");

/* Подсветка заполненной части ползунков (мягкий зелёный -> оранжевый/красный) */
function paintRange(rangeEl) {
  const min = parseFloat(rangeEl.min);
  const max = parseFloat(rangeEl.max);
  const val = Math.min(max, Math.max(min, parseFloat(rangeEl.value) || min));
  const pct = ((val - min) / (max - min)) * 100;
  const tone = rangeEl.closest(".slider-field")?.dataset.tone || "neutral";

  if (tone === "warm") {
    const color = pct > 70 ? "#c94e3f" : pct > 42 ? "#d47b2c" : "#5da17f";
    rangeEl.style.background = `linear-gradient(90deg, #74b191 0%, ${color} ${pct}%, #dce5df ${pct}%)`;
  } else if (tone === "cool-inv") {
    // Чем ниже влажность / меньше осадков — тем теплее (опаснее)
    const color = pct < 25 ? "#c94e3f" : pct < 50 ? "#d47b2c" : "#2f7d5d";
    rangeEl.style.background = `linear-gradient(90deg, ${color} ${pct}%, #dce5df ${pct}%)`;
  } else {
    rangeEl.style.background = `linear-gradient(90deg, #2f7d5d ${pct}%, #dce5df ${pct}%)`;
  }
}

/* Нелинейная шкала для населённости: реальная медиана пожаров ~0.08 ч/км²,
   поэтому главная разница приходится на отрезок 0..1, а не 10..1000. */
const POP_ANCHORS = [
  [0, 0],
  [20, 0.08],
  [40, 0.3],
  [60, 1.0],
  [80, 6.0],
  [100, 50.0],
];

function sliderToPop(pos) {
  const x = Math.min(100, Math.max(0, pos));
  for (let i = 1; i < POP_ANCHORS.length; i++) {
    const [x0, y0] = POP_ANCHORS[i - 1];
    const [x1, y1] = POP_ANCHORS[i];
    if (x <= x1) {
      const t = (x - x0) / (x1 - x0);
      const val = y0 + t * (y1 - y0);
      return val < 1 ? Math.round(val * 100) / 100 : val < 10 ? Math.round(val * 10) / 10 : Math.round(val);
    }
  }
  return 50;
}

function popToSlider(pop) {
  const y = Math.max(0, pop);
  if (y >= 50) return 100;
  for (let i = 1; i < POP_ANCHORS.length; i++) {
    const [x0, y0] = POP_ANCHORS[i - 1];
    const [x1, y1] = POP_ANCHORS[i];
    if (y <= y1) {
      const t = (y - y0) / (y1 - y0);
      return Math.round(x0 + t * (x1 - x0));
    }
  }
  return 0;
}

function popZoneLabel(pop) {
  if (pop <= 0.01) return "Глухая местность (никого рядом)";
  if (pop <= 0.15) return "Единичные дома / кордон";
  if (pop <= 0.8) return "Редкие дома / дачи";
  if (pop <= 5) return "Деревня / окраина";
  if (pop <= 20) return "Посёлок / пригород";
  return "Город / плотный район";
}

function updatePopZone(pop) {
  const el = document.getElementById("popZone");
  if (el) el.textContent = popZoneLabel(pop);
}

function syncAllRangesFromInputs() {
  document.querySelectorAll(".range[data-for]").forEach((rangeEl) => {
    const inputEl = document.getElementById(rangeEl.dataset.for);
    if (!inputEl) return;
    const min = parseFloat(rangeEl.min);
    const max = parseFloat(rangeEl.max);
    const num = parseFloat(inputEl.value);
    if (!Number.isNaN(num)) {
      rangeEl.value = String(Math.min(max, Math.max(min, num)));
    }
    paintRange(rangeEl);
  });

  const popRange = document.getElementById("popRange");
  if (popRange) {
    const popVal = parseFloat(document.getElementById("population").value);
    const safePop = Number.isNaN(popVal) ? 0 : Math.max(0, popVal);
    popRange.value = String(popToSlider(safePop));
    paintRange(popRange);
    updatePopZone(safePop);
  }
}

const popRangeEl = document.getElementById("popRange");
const popInputEl = document.getElementById("population");
if (popRangeEl && popInputEl) {
  popRangeEl.addEventListener("input", () => {
    const val = sliderToPop(parseFloat(popRangeEl.value));
    popInputEl.value = String(val);
    paintRange(popRangeEl);
    updatePopZone(val);
  });
  popInputEl.addEventListener("input", () => {
    const num = parseFloat(popInputEl.value);
    if (!Number.isNaN(num)) {
      const safe = Math.max(0, num);
      popRangeEl.value = String(popToSlider(safe));
      paintRange(popRangeEl);
      updatePopZone(safe);
    }
  });
}

// Двусторонняя синхронизация ползунков и числовых полей
document.querySelectorAll(".range[data-for]").forEach((rangeEl) => {
  const inputEl = document.getElementById(rangeEl.dataset.for);
  if (!inputEl) return;

  rangeEl.addEventListener("input", () => {
    inputEl.value = rangeEl.value;
    paintRange(rangeEl);
  });

  inputEl.addEventListener("input", () => {
    const min = parseFloat(rangeEl.min);
    const max = parseFloat(rangeEl.max);
    const num = parseFloat(inputEl.value);
    if (!Number.isNaN(num)) {
      rangeEl.value = String(Math.min(max, Math.max(min, num)));
      paintRange(rangeEl);
    }
  });
});

function updateHistorySummary() {
  const r5 = document.getElementById("rain_5d_mm").value || "0";
  const t5 = document.getElementById("temp_5d_c").value || "—";
  const h5 = document.getElementById("humidity_5d_min").value || "—";
  const w5 = document.getElementById("wind_5d_mean").value || "—";
  historySummary.textContent = `осадки ${r5} мм · ${t5} °C · ${h5}% · ${w5} м/с`;
}

["rain_5d_mm", "temp_5d_c", "humidity_5d_min", "wind_5d_mean"].forEach((id) => {
  document.getElementById(id).addEventListener("input", updateHistorySummary);
});
document.querySelectorAll(".history-fields .range").forEach((rangeEl) => {
  rangeEl.addEventListener("input", updateHistorySummary);
});

function switchTab(name) {
  const isPredict = name === "predict";
  tabPredict.classList.toggle("active", isPredict);
  tabMonitor.classList.toggle("active", !isPredict);
  viewPredict.hidden = !isPredict;
  viewMonitor.hidden = isPredict;
  if (!isPredict) {
    loadMonitoring();
  }
}

tabPredict.addEventListener("click", () => switchTab("predict"));
tabMonitor.addEventListener("click", () => switchTab("monitor"));
document.getElementById("refreshMonitorBtn").addEventListener("click", loadMonitoring);

function clearErrors() {
  errorBanner.hidden = true;
  document.querySelectorAll(".slider-field.is-invalid").forEach((el) => el.classList.remove("is-invalid"));
  FIELDS.forEach((id) => {
    const el = document.getElementById(id);
    const err = document.getElementById("err-" + id);
    if (el) el.classList.remove("invalid");
    if (err) {
      err.textContent = "";
      err.classList.remove("show");
    }
  });
}

function showFieldErrors(fields) {
  errorBanner.hidden = false;
  const historyKeys = ["rain_5d_mm", "temp_5d_c", "humidity_5d_min", "wind_5d_mean"];
  let openHistory = false;

  Object.entries(fields || {}).forEach(([key, message]) => {
    const el = document.getElementById(key);
    const err = document.getElementById("err-" + key);
    if (el) {
      el.classList.add("invalid");
      el.closest(".slider-field")?.classList.add("is-invalid");
    }
    if (err) {
      err.textContent = message;
      err.classList.add("show");
    }
    if (historyKeys.includes(key)) {
      openHistory = true;
    }
  });

  if (openHistory) {
    historyDetails.open = true;
  }
}

function readPayload() {
  const data = {};
  FIELDS.forEach((id) => {
    const val = document.getElementById(id).value;
    data[id] = id === "fire_stations_10km" && String(val).trim() === "" ? null : val;
  });
  return data;
}

function fillForm(payload) {
  Object.entries(payload).forEach(([key, val]) => {
    const el = document.getElementById(key);
    if (el) el.value = val === null || val === undefined ? "" : val;
  });
  syncAllRangesFromInputs();
  updateHistorySummary();
}

const FACTORS_SHOW_THRESHOLD_PCT = 10;

function buildFactorGroup(title, items, dir, maxAbs) {
  const wrap = document.createElement("div");
  wrap.className = "factor-group";

  const head = document.createElement("div");
  head.className = `factor-group-title ${dir}`;
  head.textContent = `${title} (${items.length})`;
  wrap.appendChild(head);

  const list = document.createElement("ul");
  list.className = "factor-list";

  items.forEach((item) => {
    const absW = Math.abs(item.weight || 0);
    const widthPct = Math.max(6, Math.round((absW / maxAbs) * 100));
    const sign = dir === "down" ? "−" : "+";
    const li = document.createElement("li");
    li.className = "factor-item";
    li.innerHTML = `
      <div class="factor-head">
        <span class="factor-name">${item.label}</span>
        <span class="factor-val ${dir}">${sign}${absW.toFixed(2)}</span>
      </div>
      <div class="factor-track">
        <div class="factor-bar ${dir}" style="width:${widthPct}%"></div>
      </div>
    `;
    list.appendChild(li);
  });

  wrap.appendChild(list);
  return wrap;
}

function renderFactors(container, factors, pct) {
  container.innerHTML = "";
  if (!factors.length) {
    const empty = document.createElement("p");
    empty.className = "factors-note";
    empty.textContent = "Явно выраженных факторов нет — значения близки к среднему по выборке.";
    container.appendChild(empty);
    return;
  }

  const maxAbs = Math.max(...factors.map((f) => Math.abs(f.weight || 0)), 0.1);
  const up = factors.filter((f) => f.direction === "up");
  const down = factors.filter((f) => f.direction === "down");

  const body = document.createElement("div");
  body.className = "factors-groups";
  if (up.length) body.appendChild(buildFactorGroup("Повышают риск", up, "up", maxAbs));
  if (down.length) body.appendChild(buildFactorGroup("Снижают риск", down, "down", maxAbs));

  if (pct < FACTORS_SHOW_THRESHOLD_PCT) {
    const note = document.createElement("p");
    note.className = "factors-note";
    note.textContent = `Общий риск ниже ${FACTORS_SHOW_THRESHOLD_PCT}% (${Math.round(pct)}%) — существенной угрозы нет, факторы скрыты.`;
    container.appendChild(note);

    const details = document.createElement("details");
    details.className = "factors-details";
    const summary = document.createElement("summary");
    summary.textContent = `Показать разбор всех признаков (${factors.length})`;
    details.appendChild(summary);
    details.appendChild(body);
    container.appendChild(details);
  } else {
    container.appendChild(body);
  }
}

function renderResult(res, metaText = "") {
  lastRequestId = res.request_id || null;
  placeholder.hidden = true;
  resultBox.hidden = false;
  feedbackSaved.hidden = true;

  resultPanel.className = `panel result-panel risk-${res.risk_level}`;

  const isBypass = res.probability_pct === null || res.probability_pct === undefined;
  const pct = isBypass ? 100 : Math.max(0, Math.min(100, res.probability_pct));
  document.getElementById("scoreNumber").textContent = isBypass ? "!" : Math.round(pct) + "%";
  document.querySelector(".gauge-label").textContent = isBypass ? "в обход модели" : "риск крупного";

  const badge = document.getElementById("riskBadge");
  badge.className = "status-pill " + res.risk_level;
  badge.textContent = res.risk_label;

  const arc = document.getElementById("gaugeArc");
  arc.className.baseVal = "gauge-arc " + res.risk_level;
  arc.style.strokeDashoffset = String(GAUGE_CIRCUMFERENCE * (1 - pct / 100));

  document.getElementById("adviceText").textContent = res.recommendation;
  document.getElementById("overridePill").hidden = !res.safety_override;

  if (metaText) {
    presetMeta.textContent = metaText;
    presetMeta.hidden = false;
  } else {
    presetMeta.hidden = true;
  }

  const factorsSection = document.getElementById("factorsSection");
  if (isBypass) {
    factorsSection.hidden = true;
  } else {
    factorsSection.hidden = false;
    renderFactors(document.getElementById("factorsArea"), res.factors || [], pct);
  }
}

async function submitPrediction(metaText = "") {
  clearErrors();
  submitBtn.disabled = true;

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readPayload()),
    });
    const data = await resp.json();

    if (resp.status === 400 && data.fields) {
      showFieldErrors(data.fields);
      return;
    }
    if (resp.status === 503) {
      degradedBanner.hidden = false;
      return;
    }
    if (!resp.ok) {
      errorBanner.textContent = data.message || "Не удалось выполнить оценку.";
      errorBanner.hidden = false;
      return;
    }

    errorBanner.textContent = "Проверьте выделенные поля — часть значений некорректна.";
    renderResult(data, metaText);
  } catch (err) {
    errorBanner.textContent = "Нет связи с сервером. Проверьте, что main.py запущен.";
    errorBanner.hidden = false;
  } finally {
    submitBtn.disabled = false;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  submitPrediction("");
});

document.getElementById("resetBtn").addEventListener("click", () => {
  clearErrors();
  form.reset();
  syncAllRangesFromInputs();
  updateHistorySummary();
  resultPanel.className = "panel result-panel";
  placeholder.hidden = false;
  resultBox.hidden = true;
  presetMeta.hidden = true;
  lastRequestId = null;
});

document.querySelectorAll(".chip[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const presetId = btn.dataset.preset;
    clearErrors();

    if (presetId === "bad") {
      fillForm({
        temp_max_c: 15,
        temp_min_c: 25,
        humidity_min: 140,
        wind_speed: -5,
        rain_today_mm: 20,
        rain_5d_mm: 5,
      });
      submitPrediction("");
      return;
    }

    const preset = presetsById[presetId];
    if (!preset) return;
    fillForm(preset.payload);
    const meta = preset.meta;
    const outcomeText = meta.actual_large ? "стал крупным" : "потушили малым";
    submitPrediction(`Реальный пожар 2020 (${meta.date}): ${meta.actual_size_acres} акров — ${outcomeText}.`);
  });
});

document.querySelectorAll(".fb-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (!lastRequestId) return;
    const actual = Number(btn.dataset.feedback);
    try {
      const resp = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: lastRequestId, actual }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        feedbackSaved.textContent = data.message || "Не удалось сохранить исход.";
        feedbackSaved.hidden = false;
        return;
      }
      const label = actual === 1 ? "Стал крупным" : "Потушили малым";
      feedbackSaved.textContent = `Сохранено: «${label}». Метрики обновлены.`;
      feedbackSaved.hidden = false;
    } catch (err) {
      feedbackSaved.textContent = "Ошибка сети при сохранении.";
      feedbackSaved.hidden = false;
    }
  });
});

async function loadMonitoring() {
  try {
    const resp = await fetch("/api/monitoring/summary");
    if (!resp.ok) return;
    const s = await resp.json();

    const dot = document.getElementById("monStatusDot");
    const statusText = document.getElementById("monStatusText");
    const headline = document.getElementById("monHeadline");
    const overrideBadge = document.getElementById("monOverrideBadge");

    if (s.total_requests === 0) {
      dot.className = "mon-dot idle";
      statusText.textContent = "Ожидает данных";
      headline.textContent = "Журнал пуст — сделай первую оценку на главной вкладке.";
    } else if (s.calibration_gap_pp !== null && Math.abs(s.calibration_gap_pp) >= 10) {
      dot.className = "mon-dot warn";
      statusText.textContent = "Есть расхождение";
      headline.textContent = `Оценок: ${s.total_requests} · с исходом: ${s.feedback_count} · ср. прогноз: ${s.mean_pred_pct ?? "—"}%`;
    } else {
      dot.className = "mon-dot ok";
      statusText.textContent = "Модель работает";
      headline.textContent = `Оценок: ${s.total_requests} · с исходом: ${s.feedback_count} · ср. прогноз: ${s.mean_pred_pct ?? "—"}%`;
    }

    if (s.override_count > 0) {
      overrideBadge.textContent = `обходов Wind+Dry: ${s.override_count}`;
      overrideBadge.hidden = false;
    } else {
      overrideBadge.hidden = true;
    }

    document.getElementById("kpi-feedback").textContent = `${s.feedback_share_pct}%`;
    document.getElementById("kpi-feedback-sub").textContent = `${s.feedback_count} из ${s.total_requests} оценок`;
    document.getElementById("barFeedback").style.width = `${Math.min(100, Math.max(0, s.feedback_share_pct))}%`;

    if (s.calibration_gap_pp !== null) {
      const sign = s.calibration_gap_pp > 0 ? "+" : "";
      document.getElementById("kpi-gap").textContent = `${sign}${s.calibration_gap_pp} п.п.`;
      document.getElementById("kpi-gap-sub").textContent =
        Math.abs(s.calibration_gap_pp) >= 10 ? "заметный сдвиг — стоит проверить модель" : "разрыв в норме";
      document.getElementById("lblActual").textContent = `${s.actual_rate_pct}%`;
      document.getElementById("lblPred").textContent = `${s.labeled_mean_pred_pct}%`;
      document.getElementById("barActual").style.width = `${Math.min(100, Math.max(2, s.actual_rate_pct))}%`;
      document.getElementById("barPred").style.width = `${Math.min(100, Math.max(2, s.labeled_mean_pred_pct))}%`;
    } else {
      document.getElementById("kpi-gap").textContent = "—";
      document.getElementById("kpi-gap-sub").textContent = "нужны отметки исходов";
      document.getElementById("lblActual").textContent = "—";
      document.getElementById("lblPred").textContent = "—";
      document.getElementById("barActual").style.width = "0%";
      document.getElementById("barPred").style.width = "0%";
    }

    document.getElementById("kpi-recall").textContent = s.recall_pct !== null ? `${s.recall_pct}%` : "—";
    document.getElementById("kpi-precision").textContent = s.precision_pct !== null ? `${s.precision_pct}%` : "—";
    document.getElementById("kpi-errors").textContent = s.validation_errors;
    document.getElementById("kpi-high").textContent = `тревог: ${s.high_risk_share_pct}%`;
    document.getElementById("kpi-latency").textContent = s.latency_p95_ms !== null ? `${s.latency_p95_ms} мс` : "—";
    document.getElementById("kpi-latency-sub").textContent =
      s.latency_avg_ms !== null ? `в среднем: ${s.latency_avg_ms} мс` : "в среднем: —";

    document.getElementById("cm-tp").textContent = s.tp ?? 0;
    document.getElementById("cm-fn").textContent = s.fn ?? 0;
    document.getElementById("cm-fp").textContent = s.fp ?? 0;
    document.getElementById("cm-tn").textContent = s.tn ?? 0;

    const feed = document.getElementById("recentFeed");
    const feedCount = document.getElementById("monFeedCount");
    const rows = s.recent || [];
    feedCount.textContent = String(rows.length);
    feed.innerHTML = "";

    if (!rows.length) {
      feed.innerHTML = '<div class="mon-empty">Журнал пуст — сделай оценку на главной вкладке.</div>';
    } else {
      rows.forEach((row) => {
        const isRule = row.probability_pct === null || row.probability_pct === undefined;
        const scoreText = isRule ? "правило" : `${Math.round(row.probability_pct)}%`;
        const scoreClass = isRule ? "mon-ev-score rule" : "mon-ev-score";
        const actionHtml =
          row.actual === 1
            ? '<span class="pill high">крупный</span>'
            : row.actual === 0
            ? '<span class="pill low">малый</span>'
            : `<div class="mon-ev-actions">
                 <button class="mon-fb-btn big" type="button" data-rid="${row.request_id}" data-actual="1">Крупный</button>
                 <button class="mon-fb-btn small" type="button" data-rid="${row.request_id}" data-actual="0">Малый</button>
               </div>`;

        const card = document.createElement("div");
        card.className = `mon-event ${row.risk_level}`;
        card.innerHTML = `
          <div class="${scoreClass}">${scoreText}</div>
          <div class="mon-ev-body">
            <span class="mon-ev-title">${row.land_cover}</span>
            <span class="mon-ev-meta">${row.time} · ${row.temp_max_c} °C · влажн. ${row.humidity_min}%</span>
          </div>
          <div>${actionHtml}</div>
        `;
        feed.appendChild(card);
      });

      feed.querySelectorAll(".mon-fb-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          btn.disabled = true;
          try {
            const r = await fetch("/api/feedback", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                request_id: btn.dataset.rid,
                actual: Number(btn.dataset.actual),
              }),
            });
            if (r.ok) {
              await loadMonitoring();
            } else {
              btn.disabled = false;
            }
          } catch {
            btn.disabled = false;
          }
        });
      });
    }

  } catch (err) {
    // Keep existing UI state
  }
}

async function init() {
  syncAllRangesFromInputs();
  updateHistorySummary();

  try {
    const healthResp = await fetch("/api/health");
    if (healthResp.status === 503) {
      degradedBanner.hidden = false;
      submitBtn.disabled = true;
    }
  } catch (err) {
    degradedBanner.hidden = false;
  }

  try {
    const presetsResp = await fetch("/api/presets");
    if (presetsResp.ok) {
      const list = await presetsResp.json();
      list.forEach((p) => {
        presetsById[p.id] = p;
      });
      if (presetsById.danger) {
        fillForm(presetsById.danger.payload);
      }
    }
  } catch (err) {
    // Use defaults
  }
}

init();
