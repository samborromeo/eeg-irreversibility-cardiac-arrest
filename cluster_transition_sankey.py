"""
Figure 3: Sankey diagram of patient transitions between clusters across the
three stages (spectral -> + information structure -> + temporal asymmetry),
as a self-contained interactive HTML page, plus trajectory tables.

Cluster labels per stage are the final Leiden labels numbered by
favorable-outcome rate (config.ordered_cluster_labels).

Input:  RESULTS_DIR/grid_search/<stage>/final_cluster_assignments.xlsx
Output: RESULTS_DIR/sankey/figure3_sankey.html, cluster_trajectories.xlsx
        (both contain patient IDs; do not distribute)
"""

import pandas as pd
import json
import os

import config

# ── Load data: ordered cluster labels of each stage, one column per stage ─────
stages     = [ "Spec", "Spec+Comp+Net", "Spec+Comp+Net+Dyn"]
stage_cols = [ "Spec", "Spec+Comp+Net", "Spec+Comp+Net+Dyn"]

df = None
for stage_key, col in zip(config.STAGES, stage_cols):
    lab = config.ordered_cluster_labels(stage_key)[["IDs", "cluster"]].rename(columns={"cluster": col})
    df = lab if df is None else df.merge(lab, on="IDs", how="inner", validate="one_to_one")

df = df.dropna(subset=stage_cols)
for c in stage_cols:
    df[c] = df[c].astype(int)
print(f"Loaded {len(df)} patients")

output_dir = config.stage_dir("sankey")

# ── Build nodes ───────────────────────────────────────────────────────────────
node_labels, node_map = [], {}
for s_idx, stage in enumerate(stages):
    for c in sorted(df[stage_cols[s_idx]].unique()):
        node_map[(s_idx, int(c))] = len(node_labels)
        node_labels.append({"stage": stage, "stage_idx": s_idx, "cluster": int(c)})

# ── Build links ───────────────────────────────────────────────────────────────
links = []
for s_idx in range(len(stages) - 1):
    col_from, col_to = stage_cols[s_idx], stage_cols[s_idx + 1]
    flow = df.groupby([col_from, col_to]).size().reset_index(name="count")
    for _, row in flow.iterrows():
        sc, tc = int(row[col_from]), int(row[col_to])
        mask   = (df[col_from] == sc) & (df[col_to] == tc)
        links.append({
            "source":       node_map[(s_idx,     sc)],
            "target":       node_map[(s_idx + 1, tc)],
            "value":        int(row["count"]),
            "patients":     df.loc[mask, "IDs"].tolist(),
            "from_stage":   stages[s_idx],
            "from_cluster": sc,
            "to_stage":     stages[s_idx + 1],
            "to_cluster":   tc,
        })

# ── Node → patient lookup (string keys for JS) ────────────────────────────────
node_patients = {}
for s_idx, stage in enumerate(stages):
    col = stage_cols[s_idx]
    for c in sorted(df[col].unique()):
        nidx = node_map[(s_idx, int(c))]
        node_patients[str(nidx)] = df.loc[df[col] == int(c), "IDs"].tolist()

# ── Patient trajectories ──────────────────────────────────────────────────────
patient_traj = {
    str(row["IDs"]): [int(row[c]) for c in stage_cols]
    for _, row in df.iterrows()
}

data_json = json.dumps({
    "nodes":         node_labels,
    "links":         links,
    "node_patients": node_patients,
    "patient_traj":  patient_traj,
    "stages":        stages,
})

# ── HTML ──────────────────────────────────────────────────────────────────────
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>EEG Cluster Trajectories</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"></script>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font-family: 'DejaVu Sans', sans-serif;
  background: #ffffff;
  color: #1a1a2e;
  display: flex;
  flex-direction: column;
  height: 100vh;
  overflow: hidden;
}}
header {{
  padding: 14px 28px;
  background: #1a1a2e;
  color: #f7f4ef;
  font-size: 16px;
  flex-shrink: 0;
}}
header span {{ font-size: 11px; opacity: 0.55; margin-left: 14px; }}
.main {{ display: flex; flex: 1; overflow: hidden; }}
#chart {{ flex: 1; overflow: hidden; }}
#panel {{
  width: 270px; min-width: 270px;
  background: #fff;
  border-left: 1px solid #ddd;
  display: flex; flex-direction: column;
}}
#ph {{
  padding: 14px 16px 10px;
  border-bottom: 1px solid #e5e5e5;
  background: #f0ece3;
  flex-shrink: 0;
  font-size: 13px; font-weight: bold;
}}
#ph .sub {{ font-size: 11px; font-weight: normal; color: #777; margin-top: 3px; }}
#pb {{ overflow-y: auto; flex: 1; padding: 12px 16px; }}
.ptag {{
  display: inline-block;
  background: #e8f0fe; color: #1a1a2e;
  border: 1px solid #c5d5f7;
  border-radius: 4px; padding: 3px 7px;
  margin: 3px 2px; font-size: 11px;
  font-family: 'Courier New', monospace;
  cursor: pointer;
}}
.ptag:hover {{ background: #4C72B0; color: #fff; border-color: #4C72B0; }}
.ptag.active {{ background: #1a1a2e; color: #f7f4ef; }}
#empty {{ color: #aaa; font-size: 12px; font-style: italic; padding: 6px 0; }}
#traj {{
  display: none; margin-top: 10px; padding: 8px;
  background: #f7f4ef; border-radius: 4px;
  font-size: 11px; color: #444; line-height: 1.6;
}}
.badge {{
  display: inline-block; background: #1a1a2e; color: #f7f4ef;
  border-radius: 10px; padding: 1px 7px; font-size: 10px; margin-left: 5px;
}}
#clearbtn {{
  display: none; margin-top: 10px; padding: 5px 11px;
  background: none; border: 1px solid #bbb; border-radius: 4px;
  cursor: pointer; font-size: 11px; font-family: 'DejaVu Sans', sans-serif; color: #666;
}}
#clearbtn:hover {{ background: #eee; }}
</style>
</head>
<body>
<header>
  Patient Cluster Trajectories — EEG Feature Scales
  <span>Click any cluster or flow to see patients · Click background to clear</span>
  <button onclick="savePNG()" style="float:right;padding:4px 10px;cursor:pointer;">Save PNG</button>
</header>
<div class="main">
  <div id="chart"><svg id="svg"></svg></div>
  <div id="panel">
    <div id="ph">
      <div id="pt">Select a node or flow</div>
      <div class="sub" id="ps">Patients will appear here</div>
    </div>
    <div id="pb">
      <div id="empty">Click a cluster node or a flow.</div>
      <div id="plist"></div>
      <div id="traj"></div>
      <button id="clearbtn" onclick="clearAll()">✕ Clear</button>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};

const PAL = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B3","#937860","#DA8BC3","#8C8C8C"];
const col  = c => PAL[c % PAL.length];
function rgba(hex, a) {{
  const r=parseInt(hex.slice(1,3),16), g=parseInt(hex.slice(3,5),16), b=parseInt(hex.slice(5,7),16);
  return `rgba(${{r}},${{g}},${{b}},${{a}})`;
}}

const svg    = d3.select("#svg");
const stages = DATA.stages;
const nodes  = DATA.nodes;
const links  = DATA.links;
function savePNG(scale = 3) {{
  const svgEl = document.getElementById("svg");
  const W = +svgEl.getAttribute("width"), H = +svgEl.getAttribute("height");
  const clone = svgEl.cloneNode(true);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.style.fontFamily = "'DejaVu Sans', sans-serif";
  const xml = new XMLSerializer().serializeToString(clone);

  const img = new Image();
  img.onload = () => {{
    const canvas = document.createElement("canvas");
    canvas.width = W * scale;
    canvas.height = H * scale;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0);
    const a = document.createElement("a");
    a.download = "sankey.png";
    a.href = canvas.toDataURL("image/png");
    a.click();
  }};
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(xml);
}}

function draw() {{
  svg.selectAll("*").remove();
  const W = Math.max(document.getElementById("chart").clientWidth,  500);
  const H = Math.max(document.getElementById("chart").clientHeight, 380);
  svg.attr("width", W).attr("height", H);

  const LABEL_FS = 14;
  const PAD = {{ top: 54, bot: 30, left: 120, right: 30 }};
  const iW  = W - PAD.left - PAD.right;
  const iH  = H - PAD.top  - PAD.bot;

  const stageX = stages.map((_, i) => PAD.left + (i / (stages.length - 1)) * iW);
  const NW = 24, NPAD = 12, PPX = 6;

  // node heights
  const nh = {{}};
  nodes.forEach((n, i) => {{
    nh[i] = Math.max((DATA.node_patients[String(i)] || []).length * PPX, 18);
  }});

  // node y positions — centre each column
  const nodePos = {{}};
  stages.forEach((_, si) => {{
    const grp = nodes.map((n,i) => ({{...n,i}})).filter(n => n.stage_idx === si);
    const colH = grp.reduce((s,n) => s + nh[n.i], 0) + NPAD*(grp.length-1);
    let y = PAD.top + Math.max((iH - colH)/2, 0);
    grp.forEach(n => {{
      nodePos[n.i] = {{ x: stageX[si], y, h: nh[n.i] }};
      y += nh[n.i] + NPAD;
    }});
  }});

  // pre-compute link offsets
  const srcOff = new Array(links.length).fill(0);
  const tgtOff = new Array(links.length).fill(0);
  const runS = {{}}, runT = {{}};
  links.forEach((d, i) => {{
    const sp = (DATA.node_patients[String(d.source)] || []).length;
    const tp = (DATA.node_patients[String(d.target)] || []).length;
    d._lh = Math.max(sp > 0 ? (d.value/sp)*nodePos[d.source].h : 2, 2);
    d._rh = Math.max(tp > 0 ? (d.value/tp)*nodePos[d.target].h : 2, 2);
    if (runS[d.source] == null) runS[d.source] = 0;
    if (runT[d.target] == null) runT[d.target] = 0;
    srcOff[i] = runS[d.source];
    tgtOff[i] = runT[d.target];
    runS[d.source] += d._lh;
    runT[d.target] += d._rh;
  }});

  const g = svg.append("g");

  // stage headers
  stages.forEach((s, si) => {{
    g.append("text")
      .attr("x", stageX[si]).attr("y", PAD.top - 20)
      .attr("text-anchor","middle")
      .attr("font-size", 15).attr("font-family","'DejaVu Sans',sans-serif")
      .attr("font-weight","bold").attr("fill","#1a1a2e")
      .text(s);
  }});

  // LINKS drawn first so nodes sit on top
  const linkG = g.selectAll(".lk")
    .data(links.map((d,i) => ({{...d, _i:i}})))
    .enter().append("g").attr("class","lk")
    .style("cursor","pointer")
    .on("click", function(ev, d) {{
      ev.stopPropagation();
      clearHighlight();
      d3.selectAll(".lk").classed("dimmed", true);
      d3.selectAll(".nd").classed("dimmed", true);
      d3.select(this).classed("highlighted",true).classed("dimmed",false);
      d3.selectAll(".nd").filter(n => n.i===d.source || n.i===d.target)
        .classed("highlighted",true).classed("dimmed",false);
      showLink(d);
    }});

  linkG.each(function(d) {{
    const i   = d._i;
    const src = nodePos[d.source];
    const tgt = nodePos[d.target];
    const lh  = d._lh, rh = d._rh;
    const x0  = src.x + NW/2;
    const y0  = src.y + srcOff[i];
    const x1  = tgt.x - NW/2;
    const y1  = tgt.y + tgtOff[i];
    const cx  = (x0+x1)/2;

    d3.select(this).append("path")
      .attr("d",
        `M${{x0}},${{y0}} C${{cx}},${{y0}} ${{cx}},${{y1}} ${{x1}},${{y1}}` +
        `L${{x1}},${{y1+rh}} C${{cx}},${{y1+rh}} ${{cx}},${{y0+lh}} ${{x0}},${{y0+lh}} Z`)
      .attr("fill", rgba(col(d.from_cluster), 0.45))
      .attr("stroke","none");
  }});

  // NODES
  const nodeG = g.selectAll(".nd")
    .data(nodes.map((n,i) => ({{...n, i}})))
    .enter().append("g").attr("class","nd")
    .style("cursor","pointer")
    .on("click", function(ev, d) {{
      ev.stopPropagation();
      clearHighlight();
      d3.selectAll(".nd").classed("dimmed",true);
      d3.selectAll(".lk").classed("dimmed",true);
      d3.select(this).classed("highlighted",true).classed("dimmed",false);
      d3.selectAll(".lk").filter(l => l.source===d.i || l.target===d.i)
        .classed("highlighted",true).classed("dimmed",false);
      showNode(d);
    }});

  nodeG.append("rect")
    .attr("x",      d => nodePos[d.i].x - NW/2)
    .attr("y",      d => nodePos[d.i].y)
    .attr("width",  NW)
    .attr("height", d => nodePos[d.i].h)
    .attr("fill",   d => col(d.cluster))
    .attr("rx", 4);

  nodeG.append("text")
      .attr("x",  d => nodePos[d.i].x - NW/2 - 5)
      .attr("y",  d => nodePos[d.i].y + nodePos[d.i].h/2)
      .attr("text-anchor","end").attr("dominant-baseline","middle")
      .attr("font-size",18).attr("fill","#1a1a2e")
      .attr("font-weight","bold")
      .text(d => `C${{d.cluster}} (${{(DATA.node_patients[String(d.i)]||[]).length}})`);

  if (!document.getElementById("dyn-style")) {{
    const st = document.createElement("style");
    st.id = "dyn-style";
    st.textContent = `
      .nd.dimmed rect {{ opacity: 0.15; }}
      .nd.highlighted rect {{ stroke: #fff; stroke-width: 2.5px; }}
      .lk.dimmed path {{ opacity: 0.05; }}
      .lk.highlighted path {{ opacity: 0.85; }}
    `;
    document.head.appendChild(st);
  }}

  svg.on("click", () => {{ clearHighlight(); clearPanel(); }});
}}

// ── Panel ─────────────────────────────────────────────────────────────────────
function showNode(d) {{
  const pts = DATA.node_patients[String(d.i)] || [];
  document.getElementById("pt").innerHTML =
    `${{d.stage}} — Cluster ${{d.cluster}} <span class="badge">${{pts.length}}</span>`;
  document.getElementById("ps").textContent = "All patients in this cluster";
  render(pts);
}}
function showLink(d) {{
  document.getElementById("pt").innerHTML =
    `${{d.from_stage}} C${{d.from_cluster}} → ${{d.to_stage}} C${{d.to_cluster}} <span class="badge">${{d.patients.length}}</span>`;
  document.getElementById("ps").textContent = "Patients on this flow";
  render(d.patients);
}}
function render(pts) {{
  document.getElementById("empty").style.display  = "none";
  document.getElementById("traj").style.display   = "none";
  document.getElementById("clearbtn").style.display = "inline-block";
  const el = document.getElementById("plist");
  el.innerHTML = "";
  pts.forEach(pid => {{
    const t = document.createElement("span");
    t.className = "ptag"; t.textContent = pid;
    t.title = "Click for full trajectory";
    t.onclick = e => {{ e.stopPropagation(); showTraj(pid, t); }};
    el.appendChild(t);
  }});
}}
function showTraj(pid, tag) {{
  document.querySelectorAll(".ptag").forEach(t => t.classList.remove("active"));
  tag.classList.add("active");
  const tr = DATA.patient_traj[String(pid)];
  const el = document.getElementById("traj");
  if (tr) {{
    el.style.display = "block";
    el.innerHTML = `<strong>${{pid}}</strong><br>` +
      DATA.stages.map((s,i) => `${{s}}: <b>Cluster ${{tr[i]}}</b>`).join(" → ");
  }}
}}
function clearHighlight() {{
  d3.selectAll(".nd").classed("highlighted",false).classed("dimmed",false);
  d3.selectAll(".lk").classed("highlighted",false).classed("dimmed",false);
}}
function clearPanel() {{
  document.getElementById("pt").textContent = "Select a node or flow";
  document.getElementById("ps").textContent = "Patients will appear here";
  document.getElementById("empty").style.display = "block";
  document.getElementById("plist").innerHTML = "";
  document.getElementById("traj").style.display  = "none";
  document.getElementById("clearbtn").style.display = "none";
}}
function clearAll() {{ clearHighlight(); clearPanel(); }}

draw();
window.addEventListener("resize", draw);
</script>
</body>
</html>"""

out_path = os.path.join(output_dir, "figure3_sankey.html")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(html)
print(f"✓ Saved: {out_path}")

# ── Excel export ──────────────────────────────────────────────────────────────
traj_df = df.copy()

# Fully stable = same cluster across every stage
traj_df["Fully_Stable"] = True
for c in stage_cols[1:]:
    traj_df["Fully_Stable"] &= (traj_df[c] == traj_df[stage_cols[0]])

# Per-transition "moved" flags (one column per consecutive stage pair)
moved_cols = []
for i in range(len(stage_cols) - 1):
    col_from, col_to = stage_cols[i], stage_cols[i + 1]
    mv_col = f"Moved_Stage{i+1}_to_{i+2}"
    traj_df[mv_col] = traj_df[col_from] != traj_df[col_to]
    moved_cols.append(mv_col)

traj_df["Moved_Any_Stage"] = traj_df[moved_cols].any(axis=1)
traj_df["Trajectory"] = traj_df[stage_cols].astype(str).apply(lambda r: " → ".join(r), axis=1)

pattern_counts = (traj_df.groupby("Trajectory").size()
                  .reset_index(name="N_Patients")
                  .sort_values("N_Patients", ascending=False)
                  .reset_index(drop=True))

def flow_matrix(df, col_from, col_to):
    return df.groupby([col_from, col_to]).size().unstack(fill_value=0)

# Build stability summary generically across however many stages we have
summary_metrics, summary_values = ["Total patients"], [len(traj_df)]
summary_metrics.append("Fully stable (same cluster all stages)")
summary_values.append(int(traj_df["Fully_Stable"].sum()))

for i, mv_col in enumerate(moved_cols):
    summary_metrics.append(f"Moved Stage {i+1}→{i+2}")
    summary_values.append(int(traj_df[mv_col].sum()))

summary_metrics.append("Moved at least one stage")
summary_values.append(int(traj_df["Moved_Any_Stage"].sum()))

summary_metrics.append("% fully stable")
summary_values.append(f"{traj_df['Fully_Stable'].mean()*100:.1f}%")

stability_summary = pd.DataFrame({"Metric": summary_metrics, "Value": summary_values})

excel_path = os.path.join(output_dir, "cluster_trajectories.xlsx")
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    traj_df.to_excel(writer,          sheet_name="Patient_Trajectories", index=False)
    pattern_counts.to_excel(writer,   sheet_name="Trajectory_Patterns",  index=False)
    for i in range(len(stage_cols) - 1):
        flow_matrix(traj_df, stage_cols[i], stage_cols[i + 1]).to_excel(
            writer, sheet_name=f"Flow_Stage{i+1}_to_{i+2}")
    stability_summary.to_excel(writer, sheet_name="Stability_Summary",   index=False)

print(f"✓ Saved: {excel_path}")
