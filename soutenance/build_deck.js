/*
 * Livrable D10 — présentation de soutenance (binôme B05 · XLV).
 *
 * Tous les chiffres viennent de reports/d10_chiffres_cles.json, écrit par `python -m src.final_report`
 * à partir des résultats gelés : la présentation et le rapport final ne peuvent pas se contredire.
 *
 *   python -m src.final_report                 # met à jour les chiffres (après chaque séance de paper trading)
 *   npm install pptxgenjs@3                    # une fois, dans soutenance/ ou ailleurs (NODE_PATH)
 *   node soutenance/build_deck.js              # écrit soutenance/QUANT-LAB-XLV_soutenance_D10.pptx
 */
"use strict";
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const K = JSON.parse(fs.readFileSync(path.join(ROOT, "reports", "d10_chiffres_cles.json"), "utf8"));
const OUT = path.join(__dirname, "QUANT-LAB-XLV_soutenance_D10.pptx");

// Palette de l'équipe (même thème que la présentation du bilan D02-D05)
const P = {
  ink: "1B2A33", deep: "0B3C49", mist: "EAF2F3", teal: "1F7A8C", orange: "E4572E", aqua: "7FB7BE",
  sand: "F2A541", moss: "4E6E58", slate: "5C6B73", white: "FFFFFF", soft: "CFE3E6", line: "D5E1E3",
};
const HEAD = "Cambria", BODY = "Calibri";

// ----------------------------------------------------------------------------------------------
// Mise en forme des nombres (français)
// ----------------------------------------------------------------------------------------------
function fr(x, d = 2, sign = false) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  let s = Math.abs(x).toFixed(d).replace(".", ",");
  const [i, f] = s.split(",");
  s = i.replace(/\B(?=(\d{3})+(?!\d))/g, " ") + (f ? "," + f : "");
  if (x < 0) return "−" + s;
  return sign ? "+" + s : s;
}
const pct = (x, d = 1, sign = false) => fr(x, d, sign) + "\u00A0%";
const MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"];
const date = (iso) => { const [y, m, d] = iso.split("-").map(Number); return `${d === 1 ? "1er" : d}\u00A0${MOIS[m - 1]} ${y}`; };
// Espaces insécables : « 99 % », « 2 % », « 16 677 $ », « ≤ 2 » ne se coupent jamais en fin de ligne.
const nb = (s) => typeof s === "string" ? s.replace(/ (%|\$|USD\b)/g, "\u00A0$1").replace(/≤ /g, "≤\u00A0") : s;
const nbAll = (t) => Array.isArray(t) ? t.map((r) => Object.assign({}, r, { text: nb(r.text) })) : nb(t);

const fm = Object.fromEntries(K.prevision.modeles.map((m) => [m.modele, m]));
const st = Object.fromEntries(K.d06.strategies.map((s) => [s.strategie, s]));
const best = fm[K.prevision.meilleur_ml];
const principal = st[K.d06.principale], bh = st["Buy-and-hold"], ro = st["Risque seul (VaR99)"];
const var99 = K.d04.var.filter((r) => Math.abs(r.niveau - 0.99) < 1e-9);
const chosen99 = var99.find((r) => r.modele === K.d04.modele_retenu);
const arima = st["ARIMA + risque"];
const d08 = K.d08, d09 = K.d09;

// ----------------------------------------------------------------------------------------------
// Présentation, gabarits (layouts) et sections
// ----------------------------------------------------------------------------------------------
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };
pres.title = "QUANT LAB · XLV — Soutenance D10";
pres.author = "Binôme B05 : EL OTMANI Mouad, Seyid Ahmed SALEM";
pres.subject = "Trading Intelligent — Faculté des Sciences de Rabat";

const FOOT = "QUANT LAB · XLV · Binôme B05";
pres.defineSlideMaster({
  title: "QL_TITRE",
  background: { color: P.deep },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.5, fontFace: HEAD,
        fontSize: 36, bold: true, color: P.white, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.05, w: 8.8, h: 1.0, fontFace: BODY,
        fontSize: 18, color: P.soft, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "QL_CONTENU",
  background: { color: P.white },
  margin: [0.5, 0.5, 0.6, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.75, fontFace: HEAD,
        fontSize: 26, bold: true, color: P.deep, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.5, y: 5.22, w: 6, h: 0.25, fontFace: BODY, fontSize: 9, color: P.slate, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.28, fontFace: BODY, fontSize: 9, color: P.slate, align: "right" },
});
pres.defineSlideMaster({
  title: "QL_SOMBRE",
  background: { color: P.deep },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.75, fontFace: HEAD,
        fontSize: 26, bold: true, color: P.white, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.5, y: 5.22, w: 6, h: 0.25, fontFace: BODY, fontSize: 9, color: P.soft, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.28, fontFace: BODY, fontSize: 9, color: P.soft, align: "right" },
});

let section = null;
function slide(master, title, sec) {
  if (sec && sec !== section) { pres.addSection({ title: sec }); section = sec; }
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (title) s.addText(title, { placeholder: "title" });
  return s;
}

// ----------------------------------------------------------------------------------------------
// Briques visuelles (motif : pastilles rondes numérotées et cartes teintées)
// ----------------------------------------------------------------------------------------------
let nObj = 0;
const name = (p) => `${p}_${++nObj}`;

function text(s, t, o) {
  s.addText(nbAll(t), Object.assign({ isTextBox: true, fontFace: BODY, fontSize: 14, color: P.ink, margin: 0,
    valign: "top", objectName: name("texte") }, o));
}
function card(s, x, y, w, h, fill = P.mist) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: { color: fill }, objectName: name("carte") });
}
function dot(s, x, y, d, label, fill = P.teal, color = P.white, size = 12) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name("pastille") });
  s.addText(label, { isTextBox: true, x, y, w: d, h: d, align: "center", valign: "middle", fontFace: BODY,
    fontSize: size, bold: true, color, margin: 0, objectName: name("pastille_texte") });
}
function stat(s, x, y, w, big, label, color = P.teal, bigSize = 40) {
  text(s, big, { x, y, w, h: 0.75, fontFace: HEAD, fontSize: bigSize, bold: true, color, valign: "bottom" });
  text(s, label, { x, y: y + 0.8, w, h: 0.6, fontSize: 12, color: P.slate });
}
function bullets(s, items, o) {
  s.addText(items.map((t, i) => ({ text: nb(t), options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } })),
    Object.assign({ isTextBox: true, fontFace: BODY, fontSize: 14, color: P.ink, margin: 0, valign: "top",
      paraSpaceAfter: 6, objectName: name("liste") }, o));
}
const axis = {
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  catAxisLabelColor: P.ink, valAxisLabelColor: P.slate, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  dataLabelFontSize: 10, dataLabelColor: P.ink, valGridLine: { color: "E3EBEC", size: 0.75 }, catGridLine: { style: "none" },
  titleFontFace: "+mn-lt", titleFontSize: 12, titleColor: P.deep, legendFontFace: "+mn-lt", legendFontSize: 10,
  legendColor: P.ink,
};

// ================================================================================================
// 1. Titre
// ================================================================================================
{
  const s = slide("QL_TITRE", "Les modèles complexes battent-ils les références simples sur XLV ?", "Introduction");
  s.addText("Soutenance du projet QUANT LAB · Binôme B05 : EL OTMANI Mouad et Seyid Ahmed SALEM\n" +
    "Module Trading Intelligent · Faculté des Sciences de Rabat · 2026–2027", { placeholder: "body" });
  dot(s, 0.6, 0.55, 0.55, "B05", P.orange, P.white, 12);
  text(s, "QUANT LAB · XLV — secteur santé américain", { x: 1.3, y: 0.6, w: 6, h: 0.45, fontSize: 16, color: P.soft, valign: "middle" });
  s.addNotes("Présentation du binôme et du sujet. XLV est l'ETF du secteur santé américain, un secteur réputé défensif. " +
    "Question de la variante B05 : des modèles plus complexes (économétrie, machine learning, deep learning) apportent-ils " +
    "quelque chose face à des références simples ? Annoncer le plan : la réponse d'abord, puis la méthode, les résultats, " +
    "la mise en œuvre (application, paper trading, reproductibilité) et les limites.");
}

// ================================================================================================
// 2. La réponse en une page
// ================================================================================================
{
  const s = slide("QL_CONTENU", "La réponse en une page", "Introduction");
  const cards = [
    { big: fr(best.ratio_rw, 3), lab: `erreur du meilleur modèle (${best.libelle}) rapportée à la marche aléatoire`,
      verdict: "Prévoir le rendement : non", color: P.orange },
    { big: `${chosen99.exceptions} pour ${fr(chosen99.attendues, 1)}`, lab: `dépassements de la VaR 99 % du ${K.d04.modele_retenu}, pour ${fr(chosen99.attendues, 1)} attendus`,
      verdict: "Prévoir le risque : oui", color: P.teal },
    { big: `${pct(principal.rendement_pct, 1, true)}`, lab: `stratégie gelée, contre ${pct(bh.rendement_pct, 1, true)} pour le buy-and-hold (nets de coûts)`,
      verdict: "Rentabilité : non démontrée", color: P.slate },
  ];
  cards.forEach((c, i) => {
    const x = 0.5 + i * 3.08;
    card(s, x, 1.25, 2.85, 2.75);
    text(s, c.verdict, { x: x + 0.22, y: 1.42, w: 2.45, h: 0.4, fontSize: 14, bold: true, color: c.color });
    text(s, c.big, { x: x + 0.22, y: 1.85, w: 2.45, h: 0.85, fontFace: HEAD, fontSize: 36, bold: true, color: P.deep, valign: "middle" });
    text(s, c.lab, { x: x + 0.22, y: 2.8, w: 2.45, h: 1.05, fontSize: 12, color: P.slate });
  });
  text(s, [{ text: "Sur ce secteur défensif, la complexité ne paie pas pour prévoir le rendement ; ", options: {} },
    { text: "elle aide, modestement, à gérer le risque.", options: { bold: true, color: P.teal } }],
  { x: 0.5, y: 4.3, w: 9.0, h: 0.6, fontSize: 16, valign: "middle" });
  s.addNotes(`Message principal, à dire dès le début. 1) Le meilleur modèle de prévision, ${best.libelle}, a une erreur égale à ` +
    `${fr(best.ratio_rw, 3)} fois celle de la marche aléatoire, écart non significatif (p de Holm ${fr(best.p_holm, 2)}). ` +
    `2) Le ${K.d04.modele_retenu} donne une VaR 99 % bien calibrée : ${chosen99.exceptions} dépassements pour ${fr(chosen99.attendues, 1)} attendus. ` +
    `3) Après coûts, aucune stratégie ne bat le buy-and-hold de façon significative ; la stratégie gelée fait ` +
    `${pct(principal.rendement_pct, 1, true)} contre ${pct(bh.rendement_pct, 1, true)}, mais avec un drawdown de ${pct(principal.drawdown_pct)} ` +
    `contre ${pct(bh.drawdown_pct)}.`);
}

// ================================================================================================
// 3. Démarche : huit livrables
// ================================================================================================
{
  const s = slide("QL_CONTENU", "Une chaîne en huit livrables", "Méthode");
  const steps = [
    ["D02", "Données", "Snapshot figé, 36 contrôles"], ["D03", "Économétrie", "ARIMA, SARIMA, SARIMAX"],
    ["D04", "Risque", "GARCH, VaR, ES"], ["D05", "ML / DL", "Ridge, forêt, boosting, MLP"],
    ["D06", "Stratégie", "Règles, coûts, backtest"], ["D07", "Application", "Streamlit, synthèse + 6 espaces"],
    ["D08", "Paper trading", "Séances réelles, fictives"], ["D09", "Reproductibilité", "Tests, relance complète"],
  ];
  steps.forEach(([k, t, d], i) => {
    const col = i % 4, row = Math.floor(i / 4);
    const x = 0.5 + col * 2.3, y = 1.25 + row * 1.72;
    card(s, x, y, 2.1, 1.55, row === 0 ? P.mist : "F3F7F7");
    dot(s, x + 0.18, y + 0.2, 0.62, k, row === 0 ? P.teal : P.deep, P.white, 13);
    text(s, t, { x: x + 0.18, y: y + 0.92, w: 1.8, h: 0.3, fontSize: 15, bold: true, color: P.deep });
    text(s, d, { x: x + 0.18, y: y + 1.2, w: 1.85, h: 0.3, fontSize: 11, color: P.slate });
  });
  text(s, "Ligne du haut : modéliser et tester. Ligne du bas : décider, montrer, vérifier.",
    { x: 0.5, y: 4.72, w: 9, h: 0.3, fontSize: 12, italic: true, color: P.slate });
  s.addNotes("Chaque livrable lit les sorties gelées du précédent. Les modèles de rendement (D03, D05) et de risque (D04) " +
    "alimentent la règle de trading (D06) ; la même règle tourne dans l'application (D07) et en paper trading (D08) ; " +
    "D09 relance toute la chaîne pour vérifier qu'on retrouve les mêmes résultats.");
}

// ================================================================================================
// 4. Protocole
// ================================================================================================
{
  const s = slide("QL_CONTENU", "Une règle d'or : choisir avant de tester", "Méthode");
  // Frise proportionnelle aux années
  const x0 = 0.5, W = 9.0, years = 10.2; // 2017 -> début 2027
  const seg = [
    ["Amorçage", "2017", 0, 1, "BFCBCE", P.ink], ["Train", "2018 – 2022", 1, 6, P.aqua, P.ink],
    ["Validation", "2023 – 2024", 6, 8, P.teal, P.white], ["Test", "2025 – oct. 2026", 8, 9.83, P.orange, P.white],
    ["Paper", "déc. 2026", 9.92, 10.2, P.sand, P.ink],
  ];
  seg.forEach(([t, d, a, b, fill, col]) => {
    const x = x0 + (a / years) * W, w = ((b - a) / years) * W;
    s.addShape(pres.shapes.RECTANGLE, { x, y: 1.3, w, h: 0.62, fill: { color: fill }, line: { color: P.white, width: 1.5 },
      objectName: name("periode") });
    if (w > 0.6) text(s, t, { x: x + 0.06, y: 1.3, w: w - 0.1, h: 0.62, fontSize: 13, bold: true, color: col, valign: "middle", align: "center" });
    text(s, d, { x: x - 0.25, y: 1.98, w: w + 0.5, h: 0.28, fontSize: 10, color: P.slate, align: "center" });
  });
  text(s, "Paper", { x: x0 + (9.72 / years) * W, y: 0.98, w: 0.6, h: 0.3, fontSize: 10, bold: true, color: "9A6A12" });
  ["T1", "T2", "T3", "T4"].forEach((t, i) => {
    const a = 8 + i * 0.5, b = i < 3 ? a + 0.5 : 9.83;
    text(s, t, { x: x0 + (a / years) * W, y: 2.26, w: ((b - a) / years) * W, h: 0.25, fontSize: 10, bold: true, color: P.orange, align: "center" });
  });
  const rules = [
    ["1", "Gel avant le test", "Chaque choix (ordre ARIMA, GARCH, hyperparamètres, seuil θ) est écrit dans un fichier JSON avant la première prévision du test."],
    ["2", "Jamais d'information future", "Prévision de t avec les données connues à la clôture de t-1 ; ré-estimation toutes les 21 séances (walk-forward)."],
    ["3", "Une référence simple", "Marche aléatoire, moyenne historique ; buy-and-hold et liquidités pour les stratégies."],
  ];
  rules.forEach(([n, t, d], i) => {
    const x = 0.5 + i * 3.08;
    dot(s, x, 2.85, 0.45, n, P.deep, P.white, 13);
    text(s, t, { x: x + 0.6, y: 2.85, w: 2.3, h: 0.45, fontSize: 14, bold: true, color: P.deep, valign: "middle" });
    text(s, d, { x, y: 3.42, w: 2.85, h: 1.5, fontSize: 12, color: P.ink });
  });
  s.addNotes(`Découpage chronologique fixé dès D02. Le test final compte ${K.prevision.n_test} séances, découpées en quatre ` +
    "sous-périodes T1 à T4 : c'est l'angle de la variante B05, la stabilité de l'avantage. Le paper trading commence après " +
    "le gel de la stratégie, sur des séances que personne n'avait vues.");
}

// ================================================================================================
// 5. Données
// ================================================================================================
{
  const s = slide("QL_CONTENU", "D02 · Des données vérifiées et figées", "Méthode");
  stat(s, 0.5, 1.3, 2.8, fr(K.d02.seances_par_ticker, 0), `séances par ticker, XLV et SPY\n(${K.d02.premiere.slice(0, 4)} → ${K.d02.derniere.slice(0, 7)})`);
  stat(s, 3.6, 1.3, 2.8, String(K.d02.controles), `contrôles qualité automatiques\n${K.d02.controles_ok} OK, ${K.d02.controles_info} informations`);
  stat(s, 6.7, 1.3, 2.8, String(K.d02.controles_echec), "contrôle bloquant", P.orange);
  card(s, 0.5, 3.25, 9.0, 1.65);
  bullets(s, [
    "Source : Yahoo Finance (yfinance), prix ajustés des dividendes ; SPY sert de benchmark et de variable externe.",
    `Snapshot figé ${K.d02.snapshot}, empreinte SHA-256 ${K.d02.sha256.slice(0, 12)}… vérifiée à chaque chargement.`,
    "Les rendements extrêmes de mars 2020 sont signalés, jamais supprimés en silence.",
  ], { x: 0.75, y: 3.42, w: 8.5, h: 1.35, fontSize: 13 });
  s.addNotes("Toutes les expériences partent du même fichier, figé le 16 novembre 2026 et identifié par son empreinte. " +
    "Une nouvelle collecte crée un nouveau snapshot daté et ne modifie jamais les résultats gelés : c'est ce que D09 vérifie.");
}

// ================================================================================================
// 6. Prévision du rendement
// ================================================================================================
{
  const s = slide("QL_CONTENU", "Aucun modèle ne bat la marche aléatoire", "Résultats");
  const order = ["hist_mean", "ma60", "ARIMA", "SARIMAX", "Ridge", "RandomForest", "GradientBoosting", "MLP"];
  const labels = order.map((m) => fm[m].libelle.replace(" (PyTorch)", "").replace(" (+ SPY t-1)", ""));
  const groups = [["Références", ["Référence"]], ["Économétrie", ["Économétrie"]], ["ML / DL", ["ML", "DL"]]];
  const data = groups.map(([g, fams]) => ({ name: g, labels,
    values: order.map((m) => (fams.includes(fm[m].famille) ? +((fm[m].ratio_rw - 1) * 100).toFixed(2) : 0)) }));
  s.addChart(pres.charts.BAR, data, Object.assign({}, axis, {
    x: 0.4, y: 1.15, w: 5.6, h: 3.85, barDir: "bar", barGrouping: "stacked", chartColors: ["9AA7AD", P.sand, P.teal],
    showTitle: true, title: "Écart d'erreur (RMSE) avec la marche aléatoire, test, en %",
    showLegend: true, legendPos: "b", catAxisOrientation: "maxMin", catAxisLabelPos: "low", valAxisLabelFormatCode: "0.0",
    showValue: false, objectName: "graphique_prevision",
  }));
  card(s, 6.3, 1.2, 3.2, 3.75);
  text(s, "Négatif = mieux que r̂ = 0", { x: 6.5, y: 1.35, w: 2.9, h: 0.3, fontSize: 12, italic: true, color: P.slate });
  bullets(s, [
    `Meilleur : ${best.libelle}, ${fr(best.ratio_rw, 3)} fois l'erreur de la marche aléatoire (p de Holm ${fr(best.p_holm, 2)}).`,
    `ARIMA et SARIMAX font moins bien (${fr(fm.ARIMA.ratio_rw, 3)}) : la structure du train venait du krach de 2020.`,
    `Jusqu'à ${fr(Math.max(...Object.values(K.prevision.parametres)), 0)} paramètres pour un résultat équivalent à zéro.`,
  ], { x: 6.5, y: 1.75, w: 2.85, h: 3.1, fontSize: 13 });
  s.addNotes(`Ratio RMSE sur ${K.prevision.n_test} séances de test. Aucun écart n'est significatif au test de Diebold-Mariano ` +
    `corrigé de Holm. Seul indice : ${best.libelle} prévoit le bon sens ${pct(best.da_pct)} des séances (Pesaran-Timmermann p brute ` +
    `${fr(best.pt_p, 3)}), mais plus significatif après correction (p ${fr(best.pt_holm, 3)}) et absent en validation : une ` +
    "hypothèse à confirmer sur des séances nouvelles, pas un résultat.");
}

// ================================================================================================
// 7. Stabilité (variante B05)
// ================================================================================================
{
  const s = slide("QL_CONTENU", "L'avantage change de signe d'une période à l'autre", "Résultats");
  const order = ["hist_mean", "ARIMA", "Ridge", "RandomForest", "GradientBoosting", "MLP"];
  const periods = Object.keys(fm.Ridge.sous_periodes);
  const shade = (r) => {
    const d = r - 1;
    if (d <= -0.005) return "BFDDE3"; if (d < 0) return "E2F0F2";
    if (d >= 0.01) return "F6C7B8"; if (d > 0) return "FBE5DD"; return "F3F5F5";
  };
  const head = ["Modèle", ...periods, "Test", "Gagne"].map((h) => ({ text: h, options: { bold: true, color: P.white,
    fill: { color: P.deep }, align: "center", fontFace: BODY, fontSize: 12 } }));
  const rows = order.map((m) => {
    const f = fm[m];
    return [
      { text: f.libelle.replace(" (PyTorch)", ""), options: { bold: true, color: P.ink, fontSize: 12, fill: { color: P.white } } },
      ...periods.map((t) => ({ text: fr(f.sous_periodes[t], 3), options: { align: "center", fontSize: 12, color: P.ink, fill: { color: shade(f.sous_periodes[t]) } } })),
      { text: fr(f.ratio_rw, 3), options: { align: "center", bold: true, fontSize: 12, color: P.ink, fill: { color: shade(f.ratio_rw) } } },
      { text: `${f.victoires_sous_periodes}/4`, options: { align: "center", bold: true, fontSize: 12, color: f.victoires_sous_periodes === 4 ? P.teal : P.orange, fill: { color: P.white } } },
    ];
  });
  s.addTable([head, ...rows], { x: 0.5, y: 1.2, w: 6.2, colW: [1.7, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
    rowH: 0.42, border: { type: "solid", pt: 0.75, color: P.line }, fontFace: BODY, valign: "middle", objectName: "tableau_stabilite" });
  text(s, "Ratio RMSE / marche aléatoire. Bleu : mieux ; orange : moins bien. T1–T2 = 2025, T3–T4 = 2026.",
    { x: 0.5, y: 4.3, w: 6.2, h: 0.5, fontSize: 11, color: P.slate });
  card(s, 7.0, 1.2, 2.5, 3.6);
  const n4 = order.filter((m) => fm[m].victoires_sous_periodes === 4).length;
  text(s, String(n4), { x: 7.2, y: 1.35, w: 2.1, h: 0.95, fontFace: HEAD, fontSize: 54, bold: true, color: P.orange, valign: "middle" });
  text(s, "modèle sur " + order.length + " bat la marche aléatoire dans les quatre sous-périodes",
    { x: 7.2, y: 2.35, w: 2.15, h: 0.95, fontSize: 13, color: P.ink });
  text(s, "C'est la signature du bruit, pas d'un signal exploitable.", { x: 7.2, y: 3.45, w: 2.15, h: 0.9, fontSize: 13, bold: true, color: P.deep });
  s.addNotes("Variante B05 : on ne juge pas un modèle sur son seul score global. Un vrai avantage devrait apparaître dans " +
    "plusieurs sous-périodes. Ici, les écarts sont minuscules (quelques millièmes) et changent de signe : Ridge gagne en T1, " +
    "perd en T3 ; l'ARIMA perd partout.");
}

// ================================================================================================
// 8. Risque
// ================================================================================================
{
  const s = slide("QL_CONTENU", "D04 · Le risque, lui, se prévoit", "Résultats");
  const short = (m) => m.replace("Simulation historique 250 j", "Hist. 250 j").replace("Normale constante", "Normale cste").replace(" (λ=0,94)", "");
  s.addChart(pres.charts.BAR, [{ name: "Dépassements de la VaR 99 %", labels: var99.map((r) => short(r.modele)),
    values: var99.map((r) => r.exceptions) }], Object.assign({}, axis, {
    x: 0.4, y: 1.15, w: 5.6, h: 3.85, barDir: "col", chartColors: [P.teal], showLegend: false, showTitle: true,
    title: `Dépassements de la VaR 99 % sur le test (${fr(chosen99.attendues, 1)} attendus)`, showValue: true,
    dataLabelPosition: "outEnd", valAxisMinVal: 0, valAxisMaxVal: 12, valAxisMajorUnit: 2, catAxisLabelFontSize: 10,
    objectName: "graphique_var",
  }));
  stat(s, 6.3, 1.15, 3.2, `${chosen99.exceptions} / ${fr(chosen99.attendues, 1)}`, `dépassements du ${K.d04.modele_retenu} (modèle retenu) pour ${fr(chosen99.attendues, 1)} attendus`, P.teal, 36);
  bullets(s, [
    "Volatilité en grappes : effet ARCH confirmé sur le train.",
    "Loi de Student : queues épaisses, VaR 99 % plus prudente que la loi normale.",
    `Règle de taille : VaR 99 % de la position ≤ ${fr(K.d04.budget_var99_pct_capital, 0)} % du capital.`,
  ], { x: 6.3, y: 2.65, w: 3.2, h: 2.3, fontSize: 13 });
  s.addNotes(`Backtest de la VaR 99 % sur ${K.prevision.n_test} séances. Le ${K.d04.modele_retenu}, choisi sur la validation, a ` +
    `${chosen99.exceptions} dépassements pour ${fr(chosen99.attendues, 1)} attendus (zone verte de Bâle). La simulation historique sur 250 jours ` +
    "réagit trop lentement et passe en zone jaune. Pour la volatilité elle-même, le gain des GARCH sur EWMA est faible et non " +
    "significatif : la structure existe, mais l'avantage hors échantillon reste modeste.");
}

// ================================================================================================
// 9. Stratégies
// ================================================================================================
{
  const s = slide("QL_CONTENU", "D06 · Après coûts, rien ne bat le buy-and-hold", "Résultats");
  const order = ["Buy-and-hold", "Risque seul (VaR99)", K.d06.principale, "Ridge + risque", "RandomForest + risque",
    "MLP + risque", "ARIMA + risque"];
  const lab = order.map((n) => n.replace(" (VaR99)", "").replace("GradientBoosting", "Boosting").replace("RandomForest", "Forêt"));
  s.addChart(pres.charts.BAR, [
    { name: "Rendement net", labels: lab, values: order.map((n) => +st[n].rendement_pct.toFixed(1)) },
    { name: "Drawdown maximal", labels: lab, values: order.map((n) => +st[n].drawdown_pct.toFixed(1)) },
  ], Object.assign({}, axis, {
    x: 0.4, y: 1.15, w: 5.9, h: 3.85, barDir: "bar", barGrouping: "clustered", chartColors: [P.teal, P.orange],
    showTitle: true, title: "Test 2025 – oct. 2026, en % du capital, nets de coûts", showLegend: true, legendPos: "b",
    catAxisOrientation: "maxMin", catAxisLabelPos: "low", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    valAxisLabelFormatCode: "0", valAxisMinVal: -20, valAxisMaxVal: 50, barGapWidthPct: 60, catAxisLabelFontSize: 10,
    dataLabelFontSize: 9, objectName: "graphique_strategies",
  }));
  card(s, 6.55, 1.2, 2.95, 3.75);
  text(s, "Stratégie gelée", { x: 6.75, y: 1.35, w: 2.6, h: 0.3, fontSize: 13, bold: true, color: P.orange });
  text(s, `${K.d06.principale}, θ = ${fr(K.d06.theta_pct, 2)} %`, { x: 6.75, y: 1.65, w: 2.6, h: 0.5, fontSize: 12, color: P.slate });
  bullets(s, [
    `${pct(principal.rendement_pct, 1, true)} contre ${pct(bh.rendement_pct, 1, true)} pour le buy-and-hold.`,
    `Drawdown ${pct(principal.drawdown_pct)} contre ${pct(bh.drawdown_pct)} : elle protège, mais reste souvent à plat (${pct(principal.exposition_pct, 0)} investi en moyenne).`,
    `Aucune stratégie de modèle n'est significative après correction de Holm.`,
  ], { x: 6.75, y: 2.2, w: 2.6, h: 2.7, fontSize: 12 });
  s.addNotes(`Capital fictif ${fr(K.d06.capital_usd, 0)} USD, coûts ${fr(K.d06.frais_par_cote_pct, 2)} % par côté, décision à la clôture et ` +
    "exécution à l'ouverture suivante. La stratégie principale a été choisie sur la validation parmi 28 combinaisons, puis gelée. " +
    `Elle bat le buy-and-hold dans ${principal.sous_periodes_battues} sous-période sur 4. Significativité : bootstrap par blocs ` +
    "de l'écart de rendement quotidien, corrigé de Holm.");
}

// ================================================================================================
// 10. Coûts, hasard et gestion du risque
// ================================================================================================
{
  const s = slide("QL_CONTENU", "Ce qui compte vraiment : coûts et risque", "Résultats");
  const items = [
    { big: fr(arima.couts_usd, 0) + " $", lab: `de coûts pour ARIMA + risque (${arima.transactions} transactions) : ${pct(arima.rendement_pct, 1, true)} au final`, color: P.orange },
    { big: `${K.d06.significatives_holm.length} sur ${K.d06.n_strategies_modeles}`, lab: "stratégies de modèles significativement meilleures que le buy-and-hold (Holm)", color: P.slate },
    { big: fr(ro.sharpe, 2), lab: `Sharpe de « risque seul », sans aucune prévision du rendement (buy-and-hold : ${fr(bh.sharpe, 2)})`, color: P.teal },
  ];
  items.forEach((c, i) => {
    const x = 0.5 + i * 3.08;
    card(s, x, 1.3, 2.85, 2.4);
    text(s, c.big, { x: x + 0.22, y: 1.45, w: 2.45, h: 0.9, fontFace: HEAD, fontSize: 36, bold: true, color: c.color, valign: "middle" });
    text(s, c.lab, { x: x + 0.22, y: 2.45, w: 2.45, h: 1.15, fontSize: 13, color: P.ink });
  });
  text(s, [{ text: "« Risque seul » : ", options: { bold: true, color: P.teal } },
    { text: `toujours investi, mais la taille baisse quand la VaR prévue monte. Drawdown ${pct(ro.drawdown_pct)} contre ${pct(bh.drawdown_pct)}, ` +
      `et le Sharpe reste ${fr(ro.sharpe_couts_doubles, 2)} quand on double les coûts.`, options: {} }],
  { x: 0.5, y: 4.0, w: 9.0, h: 0.85, fontSize: 14, valign: "middle" });
  s.addNotes("Trois leçons. Les modèles qui changent d'avis tous les jours sont détruits par les frais. Le hasard explique " +
    "les écarts restants : aucune stratégie ne passe la correction de Holm. L'idée qui marche le mieux est la plus simple : " +
    "utiliser la VaR du GARCH pour dimensionner la position, sans prévoir le rendement.");
}

// ================================================================================================
// 11. Paper trading
// ================================================================================================
{
  const s = slide("QL_CONTENU", "D08 · La stratégie gelée en séances réelles", "Mise en œuvre");
  const flow = [["1", "Ouverture", "exécute l'ordre décidé la veille, au prix brut"], ["2", "Journée", "verse les dividendes, rémunère les liquidités"],
    ["3", "Clôture", "valorise le portefeuille, écrit le journal"], ["4", "Décision", "prévoit la séance suivante, fixe l'ordre"]];
  flow.forEach(([n, t, d], i) => {
    const x = 0.5 + i * 2.3;
    dot(s, x, 1.3, 0.5, n, P.teal, P.white, 14);
    text(s, t, { x: x + 0.62, y: 1.3, w: 1.5, h: 0.5, fontSize: 15, bold: true, color: P.deep, valign: "middle" });
    text(s, d, { x, y: 1.9, w: 2.05, h: 0.65, fontSize: 12, color: P.slate });
  });
  const done = d08.seances >= d08.minimum;
  card(s, 0.5, 2.85, 4.3, 2.05, done ? P.mist : "FBE9E3");
  text(s, `${d08.seances} / ${d08.minimum}`, { x: 0.75, y: 2.98, w: 2.0, h: 0.95, fontFace: HEAD, fontSize: 44, bold: true, color: done ? P.teal : P.orange, valign: "middle" });
  text(s, done ? "séances officielles journalisées : objectif atteint" : "séances officielles journalisées à ce jour",
    { x: 2.65, y: 3.05, w: 2.0, h: 0.85, fontSize: 13, color: P.ink, valign: "middle" });
  text(s, d08.seances ? `Valeur : ${fr(d08.valeur_usd, 0)} USD au ${date(d08.derniere_seance)}, ${d08.ordres} ordre(s) exécuté(s).`
    : `Gel le ${date(d08.gel)} ; première séance officielle le ${date(d08.premiere_seance)}. Premier ordre : rester en liquidités.`,
  { x: 0.75, y: 4.0, w: 3.9, h: 0.8, fontSize: 12, color: P.slate });
  card(s, 5.1, 2.85, 4.4, 2.05);
  text(s, "Rejeu avant le gel (non compté)", { x: 5.35, y: 2.98, w: 4.0, h: 0.35, fontSize: 13, bold: true, color: P.deep });
  bullets(s, [
    `${d08.rejeu.seances} séances, du ${date(d08.rejeu.debut)} au ${date(d08.rejeu.fin)}.`,
    `${d08.rejeu.achats ? d08.rejeu.achats + " ordre(s)" : "Aucun ordre"} : la prévision ne dépasse jamais θ.`,
    `Portefeuille ${pct(d08.rejeu.rendement_pct, 2, true)} contre ${pct(d08.rejeu.buy_and_hold_pct, 2, true)} pour le buy-and-hold.`,
  ], { x: 5.35, y: 3.38, w: 4.0, h: 1.45, fontSize: 12 });
  s.addNotes("Le moteur de paper trading utilise les mêmes modèles et la même règle que D06, gelés par empreinte SHA-256 : " +
    "toute modification arrête le moteur. Le journal est en ajout seul. Quelques séances ne permettent aucune conclusion " +
    "statistique : le paper trading prouve que la chaîne fonctionne sur des données nouvelles, pas que la stratégie est rentable.");
}

// ================================================================================================
// 12. Application et démonstration
// ================================================================================================
{
  const s = slide("QL_CONTENU", "D07 · L'application et la démonstration", "Mise en œuvre");
  const spaces = [["01", "Market Data", "provenance, SHA-256, contrôles qualité"], ["02", "Model Laboratory", "comparaison, ARIMA entraîné en direct"],
    ["03", "Risk Management", "volatilité, VaR, dépassements"], ["04", "Trading Strategy", "dernier signal daté et son motif"],
    ["05", "Backtesting", "capital, drawdown, journal des ordres"], ["06", "Paper Trading", "courbe vs buy-and-hold, prochain ordre"]];
  spaces.forEach(([n, t, d], i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = 0.5 + col * 3.08, y = 1.25 + row * 1.5;
    card(s, x, y, 2.85, 1.3);
    dot(s, x + 0.18, y + 0.2, 0.5, n, P.deep, P.white, 12);
    text(s, t, { x: x + 0.8, y: y + 0.2, w: 1.95, h: 0.5, fontSize: 14, bold: true, color: P.deep, valign: "middle" });
    text(s, d, { x: x + 0.18, y: y + 0.8, w: 2.55, h: 0.4, fontSize: 11, color: P.slate });
  });
  text(s, [{ text: "Démonstration : ", options: { bold: true, color: P.orange } },
    { text: "streamlit run app.py, mode DEMO hors ligne, environ 5 minutes. Ouverture sur la page Synthèse ; les résultats officiels ne sont jamais modifiés.", options: {} }],
  { x: 0.5, y: 4.4, w: 9.0, h: 0.55, fontSize: 14, valign: "middle" });
  s.addNotes("Basculer sur l'application. Parcours : 0) Synthèse, la réponse et les chiffres clés en un écran ; 1) Market Data, provenance et SHA-256 vérifié ; 2) Model Laboratory, " +
    "ratio face à la marche aléatoire, puis entraîner un ARIMA(3,0,2) en direct ; 3) Risk Management, VaR 99 % et ses " +
    "dépassements ; 4) Trading Strategy, dernier signal et motif ; 5) Backtesting, capital contre buy-and-hold ; " +
    "6) Paper Trading, courbe face au buy-and-hold et prochain ordre. Scénario détaillé dans docs/livrables/D10_soutenance.md.");
}

// ================================================================================================
// 13. Reproductibilité
// ================================================================================================
{
  const s = slide("QL_CONTENU", "D09 · Des résultats que l'on peut refaire", "Mise en œuvre");
  stat(s, 0.5, 1.25, 2.8, String(d09.fichiers_compares), "fichiers régénérés en relançant toute la chaîne D02 → D08");
  stat(s, 3.6, 1.25, 2.8, String(d09.identiques), `identiques octet pour octet ; ${d09.equivalents} ne diffèrent que par un temps de calcul`);
  stat(s, 6.7, 1.25, 2.8, String(d09.ecarts), "écart sur un résultat", d09.ecarts ? P.orange : P.teal);
  card(s, 0.5, 3.2, 9.0, 1.7);
  bullets(s, [
    `Environnement figé (requirements-lock.txt, Python ${d09.environnement.python}) ; graines fixées pour tous les modèles aléatoires.`,
    "Plus de 200 tests automatiques : absence de fuite d'information, moteur d'ordres, application, paper trading.",
    "La vérification a trouvé et corrigé deux défauts : snapshot non figé en D02/D03, date de gel modifiée à chaque relance.",
  ], { x: 0.75, y: 3.38, w: 8.5, h: 1.45, fontSize: 13 });
  s.addNotes("python -m src.reproducibility copie le projet, relance les pipelines dans l'ordre et compare chaque fichier au " +
    "fichier officiel, avec une tolérance d'une unité sur le dernier chiffre écrit. La commande se termine en erreur au " +
    "moindre écart.");
}

// ================================================================================================
// 14. Limites
// ================================================================================================
{
  const s = slide("QL_CONTENU", "Ce que ces résultats ne disent pas", "Conclusion");
  const lim = [
    ["Petit échantillon", `${K.prevision.n_test} séances de test, un seul actif : seuls de grands écarts sont détectables. Ne rien détecter ne prouve pas l'absence de signal.`],
    ["Recherche limitée", "Grilles d'hyperparamètres volontairement petites ; LSTM et TCN non explorés."],
    ["Coûts simplifiés", "Frais fixes en pourcentage, sans impact de marché ; actions fractionnaires ; taux sans risque constant."],
    ["Paper trading court", "Quelques séances prouvent que la chaîne fonctionne, pas que la stratégie est rentable."],
  ];
  lim.forEach(([t, d], i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.5 + col * 4.6, y = 1.25 + row * 1.85;
    card(s, x, y, 4.4, 1.65, "F3F7F7");
    dot(s, x + 0.2, y + 0.22, 0.42, String(i + 1), P.slate, P.white, 12);
    text(s, t, { x: x + 0.78, y: y + 0.22, w: 3.4, h: 0.42, fontSize: 15, bold: true, color: P.deep, valign: "middle" });
    text(s, d, { x: x + 0.2, y: y + 0.78, w: 4.0, h: 0.8, fontSize: 12, color: P.ink });
  });
  s.addNotes("Être honnête sur la portée : l'absence de significativité n'est pas la preuve qu'aucun signal n'existe. " +
    "Les données Yahoo Finance peuvent être révisées, d'où les snapshots datés.");
}

// ================================================================================================
// 15. Conclusion
// ================================================================================================
{
  const s = slide("QL_SOMBRE", "Gérer le risque, pas prévoir le rendement", "Conclusion");
  text(s, "Sur XLV, le rendement quotidien se comporte presque comme un bruit : ni l'économétrie ni le machine learning " +
    "ne le prévoient mieux que « demain ressemblera en moyenne à hier ». Le risque, lui, se prévoit, et s'en servir pour " +
    "dimensionner la position améliore le couple rendement/risque.",
  { x: 0.5, y: 1.25, w: 9.0, h: 1.3, fontSize: 16, color: P.white });
  const next = [["1", "Élargir", "la règle « risque seul » à d'autres ETF sectoriels"],
    ["2", "Prolonger", "le paper trading au-delà des cinq séances"],
    ["3", "Confirmer", "l'indice directionnel de Ridge sur des séances nouvelles"]];
  next.forEach(([n, t, d], i) => {
    const x = 0.5 + i * 3.08;
    dot(s, x, 2.95, 0.5, n, P.orange, P.white, 14);
    text(s, t, { x: x + 0.65, y: 2.95, w: 2.2, h: 0.5, fontSize: 16, bold: true, color: P.white, valign: "middle" });
    text(s, d, { x, y: 3.6, w: 2.85, h: 0.8, fontSize: 13, color: P.soft });
  });
  text(s, "Merci. Questions ?", { x: 0.5, y: 4.55, w: 9.0, h: 0.45, fontFace: HEAD, fontSize: 20, bold: true, color: P.sand });
  s.addNotes("Réponse à la question B05 : la complexité n'apporte rien pour prévoir le rendement de ce secteur défensif ; " +
    "elle apporte modestement pour le risque. Questions probables : pourquoi Ridge a-t-il un bon sens de direction ? " +
    "(hypothèse, non significative après Holm) ; pourquoi la stratégie gelée et pas la meilleure du test ? (choisir sur le " +
    "test serait tricher) ; que se passe-t-il avec des coûts doublés ? (tableau du rapport, section 5).");
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("Présentation : " + path.relative(ROOT, f)));
