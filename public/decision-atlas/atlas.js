const navigation = [...document.querySelectorAll("nav a")];
const selectSection = () => {
    const active = location.hash || "#choice";
    for (const link of navigation) {
        if (link.hash === active) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
    }
};
window.addEventListener("hashchange", selectSection);
selectSection();

const contract = JSON.parse(document.querySelector("#atlas-data").textContent);
const byId = id => document.getElementById(id);
const names = contract.names;
const labels = contract.slices;
const panels = [...document.querySelectorAll("[data-series]")];
const modelA = byId("model-a");
const modelB = byId("model-b");
const slice = byId("rank-slice");
const quota = byId("quota");
const findQuota = byId("find-quota");
const calModel = byId("cal-model");
const calSlice = byId("cal-slice");
const calN = byId("cal-n");
const fields = [modelA, modelB, slice, quota, calModel, calSlice, calN];
const missing = "—";
let data;
let chart;

function node(tag, text) {
    const element = document.createElement(tag);
    if (text !== undefined) element.textContent = text;
    return element;
}

function table(title, headings, rows) {
    const wrap = node("div");
    wrap.className = "table";
    wrap.tabIndex = 0;
    wrap.setAttribute("role", "region");
    wrap.setAttribute("aria-label", title);
    const grid = node("table");
    grid.append(node("caption", title));
    const head = grid.createTHead().insertRow();
    for (const text of headings) {
        const th = node("th", text);
        th.scope = "col";
        head.append(th);
    }
    const body = grid.createTBody();
    for (const [label, ...values] of rows) {
        const row = body.insertRow();
        const th = node("th", label);
        th.scope = "row";
        row.append(th);
        for (const value of values) row.insertCell().textContent = value;
    }
    wrap.append(grid);
    return wrap;
}

function options(target, values, display, fallback) {
    const selected = target.value;
    target.replaceChildren(...values.map(value => new Option(display(value), value)));
    if (values.includes(selected)) target.value = selected;
    else if (values.includes(fallback)) target.value = fallback;
}

const unique = items => [...new Set(items)];
const hasNumber = value => value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value));
const fmt = (value, digits = 3, scale = 1) => hasNumber(value)
    ? (Number(value) * scale).toFixed(digits).replace(".", ",").replace("-", "−") : missing;
const pct = value => hasNumber(value) ? fmt(value, 1, 100) + " %" : missing;
const ci = (lo, hi, digits = 3, scale = 1) => hasNumber(lo) && hasNumber(hi)
    ? `[${fmt(lo, digits, scale)}; ${fmt(hi, digits, scale)}]` : missing;
const findPair = (rows, a, b) => rows.find(r => r.model === a && r.reference === b);

function comparison() {
    const scope = slice.value;
    const rankings = data.ranking.filter(r => r.slice === scope);
    const models = rankings.map(r => r.model);
    options(modelA, models, id => names[id], data.defaults[0]);
    const availableB = models.filter(id => id !== modelA.value);
    const fallbackB = data.defaults.find(id => id !== modelA.value && availableB.includes(id));
    options(modelB, availableB, id => names[id], fallbackB);
    const chosen = [modelA.value, modelB.value].filter(Boolean);
    const matchedScope = scope.startsWith("pay_nonpositive") ? "pay_nonpositive_common_valid" : "common_valid";
    const ownScope = scope.startsWith("pay_nonpositive") ? "pay_nonpositive_own_valid" : "own_valid";
    const losses = (id, group) => {
        const row = data.quality.find(r => r.model === id && r.method === "raw" && r.slice === group);
        return row && hasNumber(row.log_loss) ? `${fmt(row.log_loss)} (N=${row.n})` : missing;
    };
    const capacity = Number(quota.value);
    const utilities = data.utility.filter(r => r.slice === scope && r.quota === capacity);
    const quick = [];
    const selection = [];
    for (const [i, id] of chosen.entries()) {
        const model = rankings.find(r => r.model === id);
        const top = utilities.find(r => r.model === id);
        const label = `${i === 0 ? "A" : "B"} · ${names[id]}`;
        quick.push([label, contract.history[id] || "Без обучения", model.n, model.events, fmt(model.roc_auc),
            top?.defects ?? missing, top ? Number(model.events) - Number(top.defects) : missing,
            losses(id, ownScope), losses(id, matchedScope), pct(model.coverage), fmt(model.cost, 2)]);
        selection.push([label, top?.selected ?? missing, top?.defects ?? missing,
            top ? Number(model.events) - Number(top.defects) : missing, pct(top?.capture)]);
    }

    const deltas = node("div");
    deltas.className = "delta";
    for (const [metric, title, digits, scale, units] of [
        ["roc_auc", "Δ ROC-AUC", 4, 1, ""],
        [`capture@${capacity}`, `Δ полноты топ-${capacity} %`, 1, 100, " п.п."],
    ]) {
        const rows = data.paired.filter(row => row.slice === scope && row.metric === metric);
        const forward = findPair(rows, ...chosen);
        const backward = findPair(rows, chosen[1], chosen[0]);
        const matches = rows.filter(row => [forward, backward].some(pair => pair &&
            pair.model === row.model && pair.reference === row.reference));
        const effect = matches.find(row => row.registered || row.status) || forward || backward;
        const card = node("div");
        const reversed = effect?.model !== chosen[0];
        const signed = value => reversed && hasNumber(value) ? -Number(value) : value;
        card.append(node("span", title), node("strong", effect && hasNumber(effect.estimate)
            ? fmt(signed(effect.estimate), digits, scale) + units : "Нет оценки"));
        if (effect && hasNumber(effect.lower) && hasNumber(effect.upper)) {
            const low = signed(reversed ? effect.upper : effect.lower);
            const high = signed(reversed ? effect.lower : effect.upper);
            card.append(node("span", `95 % ДИ ${ci(low, high, digits, scale)} · N=${effect.n}`));
            if (effect.registered === "primary" || effect.status === "registered_primary") {
                card.append(node("span", " · Основное сравнение"));
            }
        }
        deltas.append(card);
    }
    byId("comparison").replaceChildren(table("Модели на выбранном срезе", ["Модель", "История", "N", "Дефолты", "ROC-AUC",
        `Найдено в топ-${capacity} %`, "Пропущено", "Raw LL · свои", "Raw LL · общие", "Покрытие", "₽ / 1000"], quick), deltas);

    const overlapRows = data.overlap.filter(r => r.slice === scope && r.quota === capacity);
    const intersection = findPair(overlapRows, ...chosen) || findPair(overlapRows, chosen[1], chosen[0]);
    const overlap = intersection ? `Общие карты: ${intersection.overlap} · Жаккар: ${pct(intersection.jaccard)}`
        + (intersection.overlapping_events === undefined ? "" : ` · Общие дефолты: ${intersection.overlapping_events}`)
        : "Пересечение для выбранных моделей отсутствует в выпущенных таблицах.";
    byId("comparison-overlap").textContent = overlap;
    byId("find-pair").replaceChildren(table(`Квота проверки ${capacity} %`, ["Модель", "Отобрано", "Найдено дефолтов",
        "Пропущено дефолтов", "Полнота"], selection), node("p", overlap));
}

function svgNode(tag, attributes = {}, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (text !== undefined) element.textContent = text;
    return element;
}

function reliability(traces, title) {
    const svg = svgNode("svg", {viewBox: "0 0 600 380", role: "img", "aria-label": title,
        "font-family": "Arial, sans-serif", "font-size": 13, fill: "#243834"});
    svg.append(svgNode("title", {}, title), svgNode("rect", {width: 600, height: 380, fill: "#fffefa"}));
    const x = p => 66 + 492 * Number(p);
    const y = p => 280 - 240 * Number(p);
    const line = (x1, y1, x2, y2, stroke, more = {}) =>
        svgNode("line", {x1, y1, x2, y2, stroke, ...more});
    svg.append(svgNode("text", {x: 66, y: 25, "font-weight": 700}, title));
    for (const tick of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
        svg.append(line(x(tick), y(0), x(tick), y(1), "#d9e2d6"), line(x(0), y(tick), x(1), y(tick), "#d9e2d6"),
            svgNode("text", {x: x(tick), y: 300, "text-anchor": "middle"}, `${tick*100} %`),
            svgNode("text", {x: 56, y: y(tick)+4, "text-anchor": "end"}, `${tick*100} %`));
    }
    svg.append(line(x(0), y(0), x(1), y(1), "#71817a", {"stroke-dasharray": "5 4", "stroke-width": 1.5}),
        svgNode("text", {x: 312, y: 324, "text-anchor": "middle"}, "Средний прогноз"),
        svgNode("text", {x: 13, y: 160, "text-anchor": "middle", transform: "rotate(-90 13 160)"}, "Частота дефолта"));
    traces.forEach((trace, index) => {
        const color = trace.color;
        const ordered = [...trace.rows].sort((a, b) => Number(a.mean_pd) - Number(b.mean_pd));
        const points = ordered.map(r => `${x(r.mean_pd)},${y(r.event_rate)}`).join(" ");
        svg.append(svgNode("polyline", {points, fill: "none", stroke: color, "stroke-width": 2}));
        for (const r of ordered) {
            const xx = x(r.mean_pd);
            if (hasNumber(r.lower) && hasNumber(r.upper)) {
                const top = y(r.upper);
                const bottom = y(r.lower);
                svg.append(line(xx, top, xx, bottom, color), line(xx-3, top, xx+3, top, color),
                    line(xx-3, bottom, xx+3, bottom, color));
            }
            const group = svgNode("g", {tabindex: 0});
            group.append(svgNode("title", {}, `${trace.label} · N=${r.n} · частота ${pct(r.event_rate)} · 95 % ДИ ${ci(r.lower, r.upper, 1, 100)} %`),
                svgNode("circle", {cx: xx, cy: y(r.event_rate), r: 4, fill: color, stroke: "#fffefa"}));
            svg.append(group);
        }
        const legendX = 70 + index * 235;
        const population = ordered.reduce((n, row) => n + Number(row.n), 0);
        svg.append(line(legendX, 352, legendX+18, 352, color, {"stroke-width": 2}),
            svgNode("text", {x: legendX+24, y: 356}, `${trace.label} · N=${population}`));
    });
    return svg;
}

function calibration() {
    const available = data.quality.filter(r => r.method === "raw");
    options(calModel, unique(available.map(r => r.model)), id => names[id],
        available.some(r => r.model === modelA.value) ? modelA.value : data.defaults[0] === "mean4" ? "probability_k4" : data.defaults[0]);
    const model = calModel.value;
    options(calSlice, unique(available.filter(r => r.model === model).map(r => r.slice)),
        s => s === "common_valid" && data === contract.multi ? "Все 16 ответов валидны" : labels[s] || s, "own_valid");
    const samples = data.quality.filter(r => r.model === model && r.slice === calSlice.value);
    const sizes = unique(samples.filter(r => r.method === "monotone").map(r => String(r.n_requested))).sort((a, b) => a-b);
    options(calN, ["0", ...sizes], n => n === "0" ? "Исходный прогноз" : `${n} меток · монотонная`,
        sizes.at(-1) || "0");
    calN.disabled = sizes.length === 0;
    const history = calN.value;
    const bins = data.bins.filter(r => r.model === model && r.slice === calSlice.value && Number(r.n) > 0);
    const raw = bins.filter(r => r.method === "raw");
    const monotone = bins.filter(r => r.method === "monotone" && String(r.n_requested) === history);
    const traces = [
        {label: "Исходный", color: "#135f62", rows: raw},
        {label: `Монотонная · ${history} меток`, color: "#ae4c2e", rows: monotone},
    ].filter(trace => trace.rows.length);
    const title = `Надёжность · ${names[model] || "нет данных"}`;
    chart = traces.length ? reliability(traces, title) : null;
    byId("reliability-chart").replaceChildren(chart || node("p", "График недоступен для выбранного среза."));
    byId("download-reliability").disabled = !chart;
    const observed = traces.flatMap(trace => trace.rows.map(r => [trace.label, `${pct(r.left)} – ${pct(r.right)}`, r.n,
        r.events, pct(r.mean_pd), pct(r.event_rate), ci(r.lower, r.upper, 1, 100)]));
    const summary = samples.filter(r => r.method === "raw" ||
        (r.method === "monotone" && String(r.n_requested) === history)).map(r => [
        r.method === "raw" ? "Исходный" : "Монотонная", r.method === "raw" ? missing : r.n_used,
        r.n, r.events, fmt(r.brier), fmt(r.log_loss)]);
    byId("calibration-data").replaceChildren(table("Качество вероятностей", ["Метод", "Метки калибровки", "N теста",
        "Дефолты", "Brier", "Log loss"], summary), table("Надёжность по интервалам вероятности", ["Метод", "Интервал",
        "N", "Дефолты", "Средний прогноз", "Частота дефолта", "95 % ДИ Уилсона, %"], observed));
}

function series(key) {
    data = contract[key];
    for (const control of fields) if (control !== quota) control.replaceChildren();
    for (const panel of panels) panel.hidden = panel.dataset.series !== key;
    options(slice, unique(data.ranking.map(r => r.slice)), s => labels[s] || s, "all");
    comparison();
    calibration();
}

for (const input of document.querySelectorAll("input[name=series]")) {
    input.addEventListener("change", () => { if (input.checked) series(input.value); });
}
for (const input of [modelA, modelB, slice, quota]) input.addEventListener("change", comparison);
quota.addEventListener("change", () => { findQuota.value = quota.value; });
findQuota.addEventListener("change", () => { quota.value = findQuota.value; comparison(); });
for (const input of [calModel, calSlice, calN]) input.addEventListener("change", calibration);
byId("download-reliability").addEventListener("click", () => {
    if (!chart) return;
    const svg = new XMLSerializer().serializeToString(chart);
    const url = URL.createObjectURL(new Blob([svg], {type: "image/svg+xml;charset=utf-8"}));
    const link = node("a");
    link.href = url;
    link.download = `reliability-${calModel.value}-${calSlice.value}-${calN.value}.svg`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
});
series(contract.decision ? "decision" : "multi");
