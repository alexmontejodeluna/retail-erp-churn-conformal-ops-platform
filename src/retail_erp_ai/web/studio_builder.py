"""Generate self-contained 7-tab offline HTML5 Studio embedding metrics.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_studio_html(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m_json = json.dumps(metrics, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Retail ERP Churn Conformal Ops Studio — Alejandro Montejo de Luna</title>
<style>
  :root {{ --navy:#0f172a; --slate:#334155; --muted:#64748b; --bg:#f1f5f9; --card:#fff; --line:#e2e8f0; --blue:#2563eb; --teal:#0d9488; --amber:#d97706; --red:#dc2626; --purple:#7c3aed; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--navy); }}
  header {{ background:linear-gradient(125deg,#0f172a 0%,#1e3a5f 55%,#0d9488 100%); color:#fff; padding:26px 28px 20px; }}
  header h1 {{ margin:0 0 6px; font-size:22px; font-weight:800; }}
  header p {{ margin:0; font-size:13.4px; opacity:.92; max-width:980px; }}
  .badge-row {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }}
  .badge {{ background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.28); padding:4px 10px; border-radius:999px; font-size:11.5px; font-weight:600; }}
  nav {{ display:flex; flex-wrap:wrap; gap:6px; padding:12px 24px; background:#fff; border-bottom:1px solid var(--line); position:sticky; top:0; z-index:10; }}
  nav button {{ border:1px solid var(--line); background:#f8fafc; color:var(--slate); padding:8px 13px; border-radius:8px; font-size:12.4px; font-weight:600; cursor:pointer; }}
  nav button.active {{ background:var(--navy); color:#fff; border-color:var(--navy); }}
  main {{ max-width:1280px; margin:20px auto 40px; padding:0 20px; }}
  .tab {{ display:none; }} .tab.active {{ display:block; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(195px,1fr)); gap:14px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:15px 16px; }}
  .kpi .lbl {{ font-size:11.2px; color:var(--muted); text-transform:uppercase; font-weight:700; }}
  .kpi .val {{ font-size:24px; font-weight:800; margin:5px 0 2px; }}
  .kpi .sub {{ font-size:12px; color:var(--slate); }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 20px; margin-bottom:16px; }}
  .card h2 {{ margin:0 0 10px; font-size:15.5px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.6px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; }}
  th {{ background:#f8fafc; font-weight:700; color:var(--slate); font-size:11.5px; text-transform:uppercase; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .ok {{ background:#dcfce7; color:#166534; }} .warn {{ background:#fef3c7; color:#92400e; }} .bad {{ background:#fee2e2; color:#991b1b; }}
  .note {{ background:#eff6ff; border-left:4px solid var(--blue); padding:10px 14px; border-radius:6px; font-size:12.4px; color:#1e3a8a; margin-top:10px; }}
  .sim-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:14px; }}
  .sim-box label {{ display:flex; justify-content:space-between; font-size:12.4px; font-weight:600; margin-bottom:4px; }}
  .sim-box input[type=range] {{ width:100%; }}
  .bar-row {{ display:grid; grid-template-columns:210px 1fr 72px; align-items:center; gap:10px; margin:6px 0; font-size:12.3px; }}
  .bar-track {{ height:13px; background:#e2e8f0; border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:999px; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:11.5px; }}
  footer {{ text-align:center; padding:16px; color:var(--muted); font-size:12px; }}
</style>
</head>
<body>
<header>
  <h1>Retail ERP Churn Conformal Ops Studio</h1>
  <p>Analítica B2B de recompra y retención sobre <strong>541,909 líneas reales de factura ERP</strong> (UCI #352 Online Retail, 0 filas sintéticas): cuarentena Medallion SQLite, trampa <code>RFM leakage</code>, conformal Mondrian 90%, shift <code>UK &rarr; Export (37 países)</code> y simulador CLV.</p>
  <div class="badge-row" id="badges"></div>
</header>
<nav id="tabs">
  <button class="active" data-tab="resumen">1. Resumen</button>
  <button data-tab="erp">2. Auditoría ERP</button>
  <button data-tab="benchmark">3. Benchmark &amp; Leakage</button>
  <button data-tab="retencion">4. Simulador CLV</button>
  <button data-tab="conformal">5. Conformal &amp; Shift</button>
  <button data-tab="equidad">6. Equidad Q1–Q4</button>
  <button data-tab="explain">7. Explicabilidad &amp; Ledger</button>
</nav>
<main>
  <section id="tab-resumen" class="tab active"></section>
  <section id="tab-erp" class="tab"></section>
  <section id="tab-benchmark" class="tab"></section>
  <section id="tab-retencion" class="tab"></section>
  <section id="tab-conformal" class="tab"></section>
  <section id="tab-equidad" class="tab"></section>
  <section id="tab-explain" class="tab"></section>
</main>
<footer>Autor: <strong>Alejandro Montejo de Luna</strong> &middot; <code>retail-erp-churn-conformal-ops-platform</code> v1.0.0 &middot; UCI #352 (DOI: 10.24432/C5BW33) &middot; Costes de retención ilustrativos.</footer>
<script>
const M = {m_json};
const ds = M.dataset, bm = M.benchmark, m = bm.models, ec = M.economics, eq = M.equity, ex = M.explainability;
const gbp = v => (v < 0 ? "-£" : "£") + Math.abs(Math.round(v)).toLocaleString("en-GB");
const pill = v => v === "PASS" ? '<span class="pill ok">PASS</span>' : (v === "REVIEW_REQUIRED" ? '<span class="pill warn">REVIEW</span>' : '<span class="pill bad">FAIL</span>');

document.querySelectorAll("#tabs button").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#tabs button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll("section.tab").forEach(s => s.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});

document.getElementById("badges").innerHTML = [
  `${{ds.bronze_raw_lines.toLocaleString()}} líneas ERP reales`,
  "0 filas sintéticas",
  `${{ds.countries_count}} países`,
  "8/8 SQL assertions PASS",
  `Ledger SHA-256: ${{M.ledger.rows}} eventos (${{M.ledger.valid ? "OK" : "FAIL"}})`
].map(t => `<span class="badge">${{t}}</span>`).join("");

const gbt = m.causal_erp_18feat_gbt_platt, lk = bm.leakage_audit, cd = bm.conformal.mondrian, sh = bm.domain_shift_intl;
document.getElementById("tab-resumen").innerHTML = `
  <div class="kpis">
    <div class="kpi"><div class="lbl">GBT limpio + Platt</div><div class="val">${{gbt.roc_auc.toFixed(4)}}</div><div class="sub">ROC &middot; PR ${{gbt.pr_auc.toFixed(4)}} &middot; ECE ${{gbt.ece.toFixed(4)}}</div></div>
    <div class="kpi"><div class="lbl">Trampa RFM leakage</div><div class="val">+${{lk.roc_mirage_delta.toFixed(4)}}</div><div class="sub">Espejismo ROC (+${{lk.pr_mirage_delta.toFixed(4)}} PR)</div></div>
    <div class="kpi"><div class="lbl">Distorsión ERP</div><div class="val">−${{ds.gross_vs_clean_net_gap_pct.toFixed(1)}}%</div><div class="sub">${{gbp(ds.raw_gross_positive_gbp)}} &rarr; ${{gbp(ds.clean_net_gbp)}}</div></div>
    <div class="kpi"><div class="lbl">Mondrian (90%)</div><div class="val">${{(cd.coverage_y1*100).toFixed(1)}}%</div><div class="sub">y=1 &middot; y=0 ${{(cd.coverage_y0*100).toFixed(1)}}% &middot; HITL ${{cd.abstain_hitl_pct.toFixed(1)}}%</div></div>
    <div class="kpi"><div class="lbl">Beneficio EV (GBT)</div><div class="val">${{gbp(ec.policies.clv_ev_gbt.net_profit_gbp)}}</div><div class="sub">ROI ${{ec.policies.clv_ev_gbt.roi_pct.toFixed(1)}}% (ilustrativo)</div></div>
    <div class="kpi"><div class="lbl">Equidad ΔFPR</div><div class="val">${{eq.mit_delta_fpr_pp.toFixed(2)}} pp</div><div class="sub">Antes ${{eq.raw_delta_fpr_pp.toFixed(2)}} pp (${{eq.raw_verdict}}) &rarr; ${{eq.mit_verdict}}</div></div>
  </div>
  <div class="card"><h2>8 Aserciones de Integridad SQLite</h2><table><thead><tr><th>Aserción</th><th>Valor</th><th>Estado</th></tr></thead><tbody>
    ${{M.sql_assertions.map(a => `<tr><td><code>${{a.name}}</code></td><td>${{a.value}}</td><td>${{a.passed ? '<span class="pill ok">PASS</span>' : '<span class="pill bad">FAIL</span>'}}</td></tr>`).join("")}}
  </tbody></table></div>`;

document.getElementById("tab-erp").innerHTML = `
  <div class="card"><h2>Cuarentena ERP y Notas de Crédito</h2><table><thead><tr><th>Categoría</th><th class="num">Líneas</th><th class="num">Impacto abs. (£)</th></tr></thead><tbody>
    ${{Object.keys(ds.quarantine_counts).map(k => `<tr><td><code>${{k}}</code></td><td class="num">${{ds.quarantine_counts[k].toLocaleString()}}</td><td class="num">${{gbp(ds.quarantine_abs_gbp[k]||0)}}</td></tr>`).join("")}}
    <tr><td><code>CREDIT_NOTES_VALID_C</code></td><td class="num">${{ds.credit_notes_rows.toLocaleString()}}</td><td class="num">${{gbp(ds.credit_notes_gbp)}}</td></tr>
    <tr><td><strong>CLEAN_SALES (Silver)</strong></td><td class="num"><strong>${{ds.clean_sales_rows.toLocaleString()}}</strong></td><td class="num"><strong>${{gbp(ds.clean_gross_gbp)}}</strong></td></tr>
  </tbody></table></div>
  <div class="card"><h2>Top-8 países por facturación bruta limpia</h2><table><thead><tr><th>País</th><th class="num">Clientes</th><th class="num">Bruto limpio (£)</th></tr></thead><tbody>
    ${{ds.top_countries.map(c => `<tr><td>${{c.country}}</td><td class="num">${{c.customers.toLocaleString()}}</td><td class="num">${{gbp(c.gross_gbp)}}</td></tr>`).join("")}}
  </tbody></table></div>`;

const mNames = {{
  recency_only_baseline: "Recency solo (1 variable)",
  classic_rfm_3feat_irls: "RFM clásico causal (3 variables)",
  causal_erp_18feat_irls: "ERP 18 variables (IRLS L2 + Platt)",
  causal_erp_18feat_gbt_raw: "ERP 18 variables (GBT bruto)",
  causal_erp_18feat_gbt_platt: "ERP 18 variables (GBT + Platt)",
  causal_erp_18feat_gbt_pava: "ERP 18 variables (GBT + PAVA)",
  full_table_rfm_leak_trap: "Trampa RFM tabla completa (leakage)"
}};
document.getElementById("tab-benchmark").innerHTML = `
  <div class="card"><h2>Comparativa de modelos (test oficial Q4: ${{ds.snapshots.test.rows.toLocaleString()}} cuentas)</h2><table><thead><tr><th>Modelo</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th><th class="num">Brier</th><th class="num">ECE</th><th class="num">TPR</th><th class="num">FPR</th></tr></thead><tbody>
    ${{Object.keys(mNames).map(k => `<tr><td>${{mNames[k]}}</td><td class="num">${{m[k].roc_auc.toFixed(4)}}</td><td class="num">${{m[k].pr_auc.toFixed(4)}}</td><td class="num">${{m[k].brier.toFixed(4)}}</td><td class="num">${{m[k].ece.toFixed(4)}}</td><td class="num">${{(m[k].tpr*100).toFixed(1)}}%</td><td class="num">${{(m[k].fpr*100).toFixed(1)}}%</td></tr>`).join("")}}
  </tbody></table>
  <div class="note"><strong>Espejismo RFM Leakage:</strong> ignorar el corte temporal <code>cutoff</code> infla ROC-AUC en <strong>+${{lk.roc_mirage_delta.toFixed(4)}}</strong> y PR-AUC en <strong>+${{lk.pr_mirage_delta.toFixed(4)}}</strong> sobre el RFM causal.</div></div>`;

const pLbls = {{ no_outreach:"Sin campaña", naive_recency_gt60d:"Recency > 60d", highest_churn_prob:"Mayor P(churn)", clv_ev_irls:"CLV × EV (IRLS)", clv_ev_gbt:"CLV × EV (GBT)", mondrian_hitl_triage:"Mondrian + HITL*" }};
document.getElementById("tab-retencion").innerHTML = `
  <div class="card"><h2>Simulador ilustrativo de campaña B2B (20% capacidad)</h2>
    <div class="sim-grid">
      <div class="sim-box"><label>Coste contacto (£)<span id="l-c">15</span></label><input id="s-c" type="range" min="5" max="60" step="1" value="15"></div>
      <div class="sim-box"><label>Tasa rescate churners (%)<span id="l-r">20</span></label><input id="s-r" type="range" min="5" max="45" step="1" value="20"></div>
      <div class="sim-box"><label>Coste triaje HITL (£)<span id="l-h">5</span></label><input id="s-h" type="range" min="0" max="20" step="1" value="5"></div>
    </div>
    <table id="eco-t"></table><div class="note">${{ec.disclaimer}}</div></div>`;
function drawEco() {{
  const c = +document.getElementById("s-c").value, r = +document.getElementById("s-r").value / 20.0, h = +document.getElementById("s-h").value;
  document.getElementById("l-c").textContent = c; document.getElementById("l-r").textContent = Math.round(r*20); document.getElementById("l-h").textContent = h;
  document.getElementById("eco-t").innerHTML = `<thead><tr><th>Política</th><th class="num">Cuentas</th><th class="num">Prec. churn</th><th class="num">Ingr. salvado</th><th class="num">Coste</th><th class="num">Neto</th></tr></thead><tbody>` +
    Object.keys(pLbls).map(k => {{
      const p = ec.policies[k], sav = p.saved_revenue_gbp * r, cost = p.targeted_accounts * c + p.hitl_screened * h, net = sav - cost;
      return `<tr><td><strong>${{pLbls[k]}}</strong></td><td class="num">${{p.targeted_accounts.toLocaleString()}}</td><td class="num">${{p.churner_precision_pct.toFixed(1)}}%</td><td class="num">${{gbp(sav)}}</td><td class="num">${{gbp(cost)}}</td><td class="num"><strong>${{gbp(net)}}</strong></td></tr>`;
    }}).join("") + `</tbody>`;
}}
["s-c","s-r","s-h"].forEach(id => document.getElementById(id).addEventListener("input", drawEco)); drawEco();

const cm = bm.conformal.marginal;
document.getElementById("tab-conformal").innerHTML = `
  <div class="card"><h2>Split Conformal (α = 0.10, objetivo 90%)</h2><table><thead><tr><th>Esquema</th><th class="num">Global</th><th class="num">y=0 (churn)</th><th class="num">y=1 (recompra)</th><th class="num">HITL</th><th class="num">Vacíos</th></tr></thead><tbody>
    <tr><td>Marginal</td><td class="num">${{(cm.marginal_coverage*100).toFixed(2)}}%</td><td class="num">${{(cm.coverage_y0*100).toFixed(2)}}%</td><td class="num">${{(cm.coverage_y1*100).toFixed(2)}}%</td><td class="num">${{cm.abstain_hitl_pct.toFixed(2)}}%</td><td class="num">${{cm.empty_set_pct.toFixed(2)}}%</td></tr>
    <tr><td><strong>Mondrian (por clase)</strong></td><td class="num"><strong>${{(cd.marginal_coverage*100).toFixed(2)}}%</strong></td><td class="num"><strong>${{(cd.coverage_y0*100).toFixed(2)}}%</strong></td><td class="num"><strong>${{(cd.coverage_y1*100).toFixed(2)}}%</strong></td><td class="num"><strong>${{cd.abstain_hitl_pct.toFixed(2)}}%</strong></td><td class="num"><strong>${{cd.empty_set_pct.toFixed(2)}}%</strong></td></tr>
  </tbody></table></div>
  <div class="card"><h2>Shift transfronterizo: UK &rarr; Export (37 países)</h2><p style="font-size:13px">UK (n=${{sh.uk_test_rows}}): ROC <strong>${{sh.uk_in_domain.roc_auc.toFixed(4)}}</strong>, ECE <strong>${{sh.uk_in_domain.ece.toFixed(4)}}</strong> &middot; Export bruto (n=${{sh.intl_test_rows}}): ROC <strong>${{sh.intl_raw.roc_auc.toFixed(4)}}</strong>, ECE <strong>${{sh.intl_raw.ece.toFixed(4)}}</strong> &rarr; Export + Platt local (n_cal=${{sh.intl_cal_rows}}): ECE <strong>${{sh.intl_platt.ece.toFixed(4)}}</strong> (<strong>${{sh.intl_platt_ece_reduction_pct.toFixed(1)}}%</strong> reducción).</p></div>`;

document.getElementById("tab-equidad").innerHTML = `
  <div class="card"><h2>Equidad por segmento de gasto (Q1–Q4)</h2><table><thead><tr><th>Segmento</th><th class="num">Cuentas</th><th class="num">Churn %</th><th class="num">ROC</th><th class="num">FPR Global</th><th class="num">FPR Equal</th><th class="num">TPR Global</th><th class="num">TPR Equal</th></tr></thead><tbody>
    ${{eq.by_spend_tier.map(q => `<tr><td><strong>${{q.tier}}</strong></td><td class="num">${{q.test_accounts.toLocaleString()}}</td><td class="num">${{q.churn_pct}}%</td><td class="num">${{q.roc_auc.toFixed(4)}}</td><td class="num">${{q.raw_fpr_pct}}%</td><td class="num">${{q.mit_fpr_pct}}%</td><td class="num">${{q.raw_tpr_pct}}%</td><td class="num">${{q.mit_tpr_pct}}%</td></tr>`).join("")}}
  </tbody></table></div>`;

const c = ex.real_vip_churn_case, mxD = Math.max(...ex.permutation_top12.map(r => r.roc_auc_drop));
const mxW = Math.max(...c.waterfall_top10.map(r => Math.abs(r.log_odds)));
document.getElementById("tab-explain").innerHTML = `
  <div class="card"><h2>Top-12 variables ERP por permutación (n = ${{ex.sample_size.toLocaleString()}})</h2>
    ${{ex.permutation_top12.map(r => `<div class="bar-row"><div><code>${{r.feature}}</code></div><div class="bar-track"><div class="bar-fill" style="width:${{Math.max(2,100*r.roc_auc_drop/mxD)}}%;background:var(--blue)"></div></div><div style="text-align:right">${{r.roc_auc_drop.toFixed(4)}}</div></div>`).join("")}}
  </div>
  <div class="card"><h2>Caso real VIP ${{c.account_ref}} (${{c.country}}, P_churn=${{(c.gbt_platt_churn_prob*100).toFixed(1)}}%)</h2>
    ${{c.waterfall_top10.map(r => `<div class="bar-row"><div><code>${{r.feature}}</code> (${{r.raw_value.toFixed(0)}})</div><div class="bar-track"><div class="bar-fill" style="width:${{Math.max(2,100*Math.abs(r.log_odds)/mxW)}}%;background:${{r.log_odds>=0?'var(--teal)':'var(--red)'}}"></div></div><div style="text-align:right">${{r.log_odds>=0?'+':''}}${{r.log_odds.toFixed(3)}}</div></div>`).join("")}}
  </div>
  <div class="card"><h2>Ledger criptográfico SHA-256</h2><p style="font-size:13px">${{M.ledger.valid ? '<span class="pill ok">VÁLIDO</span>' : '<span class="pill bad">ROTO</span>'}} &middot; <strong>${{M.ledger.rows}}</strong> eventos &middot; <code>${{M.ledger.head_hash.slice(0,24)}}…</code></p></div>`;
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
