"""Tests for docs/simulador_pareto_vram.html (Modo Base/Avanzado + Soliton Auto-Solver + Live Blueprint).

Runs strictly on CPU (zero GPU VRAM) using Node.js syntax check, Node.js engine harness
across all 19 frontier models x 8 VRAM budgets (152+ evaluations), and a lightweight DOM
stub verifying live slider dragging, regime transitions, and SVG Pareto budget marker.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "docs" / "simulador_pareto_vram.html"
NODE_BIN = shutil.which("node")


def _extract_scripts(html_text: str) -> list[str]:
    return re.findall(r"<script[^>]*>(.*?)</script>", html_text, flags=re.DOTALL | re.IGNORECASE)


def _run_node(code: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    assert NODE_BIN is not None, "node binary is required for JS verification"
    return subprocess.run(
        [NODE_BIN, "-e", code],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_html_structure_and_offline_compatibility() -> None:
    html = HTML_PATH.read_text(encoding="utf-8")

    # Offline file:// + GitHub Pages compatibility: no external script/stylesheet CDNs
    assert not re.search(r'<script[^>]+src=["\']https?://', html, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, re.IGNORECASE)

    # Modo Base / Modo Avanzado toggle with Modo Base active by default
    assert 'id="btnUiBase"' in html
    assert 'id="btnUiAdvanced"' in html
    assert "Modo Base" in html
    assert "Modo Avanzado" in html
    assert '<body class="ui-mode-base">' in html
    assert re.search(r'<button[^>]*id="btnUiBase"[^>]*class="[^"]*active', html)

    # Big interactive RAM/VRAM slider (4 -> 512 GB, step 0.5 GB)
    assert re.search(
        r'<input[^>]*id="sldBaseBudget"[^>]*min="4"[^>]*max="512"[^>]*step="0\.5"',
        html,
    )

    # Hardware preset chips
    for expected_chip in [
        "8 GB",
        "12 GB",
        "16 GB",
        "24 GB · 1×3090 / M4 Pro",
        "36 GB · M4 Max",
        "48 GB · 2×3090",
        "96 GB · Blackwell",
        "128 GB",
        "256 GB",
    ]:
        assert expected_chip in html, f"Missing hardware preset chip: {expected_chip}"

    # Context pills & priority pills
    for ctx_val in ("4096", "32768", "131072", "262144", "1048576"):
        assert f'data-ctx="{ctx_val}"' in html
    for prio in ("Equilibrado", "Máx. Calidad", "Máx. Contexto"):
        assert prio in html

    # Live "Estado del Modelo" Blueprint Panel & transition strip IDs
    for elem_id in [
        "baseControlDeck",
        "liveBlueprintPanel",
        "bpStatusBadge",
        "bpBudgetBar",
        "bpSectionTable",
        "bpSectionBody",
        "bpParamsStrip",
        "bpTransitionLine",
        "bpValZ3",
        "bpValZ2",
        "bpValKv",
        "bpValCkv",
        "bpValSvd",
        "bpValCtx",
        "bpValKl",
        "bpValQual",
        "bpValToks",
        "bpValDisk",
        "btnApplyAutoBudget",
        "sldSvdRank",
        "sldSliceRatio",
    ]:
        assert f'id="{elem_id}"' in html, f"Missing element id={elem_id}"

    # Core Auto-Solver symbol present
    assert "function solveOptimalForBudget(" in html


@pytest.mark.skipif(NODE_BIN is None, reason="node not installed")
def test_js_syntax_valid_via_node_check() -> None:
    html = HTML_PATH.read_text(encoding="utf-8")
    scripts = _extract_scripts(html)
    assert len(scripts) >= 1, "Expected at least one <script> block"

    for idx, script in enumerate(scripts):
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=True) as tf:
            tf.write(script)
            tf.flush()
            proc = subprocess.run(
                [NODE_BIN, "--check", tf.name],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert proc.returncode == 0, f"JS syntax error in script #{idx}:\n{proc.stderr}"


@pytest.mark.skipif(NODE_BIN is None, reason="node not installed")
def test_auto_solver_sweep_19_models_x_8_budgets() -> None:
    """Sweep all 19 frontier models x {8,12,16,24,36,48,96,128} GB across all 3 priorities.

    Verifies:
      - Exact 19 models in MODEL_CATALOG
      - 0 NaN and 0 Infinity across all 19 x 8 = 152 (x 3 priorities = 456) evaluations
      - Strict monotonicity: increasing budgetGB never yields a strictly worse (higher) KL
      - Strict budget adherence when feasible and accurate deficit reporting when infeasible
      - Exact 5-section VRAM sum conservation
      - Real-time latency (< 5 ms avg per solve)
      - Distinct regimes activate for Qwen3.8-27B as budget shrinks 96 -> 48 -> 24 -> 16 -> 12 GB
    """
    html = HTML_PATH.read_text(encoding="utf-8")
    scripts = _extract_scripts(html)
    assert scripts, "No <script> found"

    with tempfile.NamedTemporaryFile("w", suffix=".cjs", encoding="utf-8", delete=True) as tf:
        tf.write(scripts[0])
        tf.flush()

        harness = f"""
const eng = require({json.dumps(tf.name)});
const budgets = [8, 12, 16, 24, 36, 48, 96, 128];
const priorities = ["balanced", "quality", "context"];
const numericFields = [
  "budgetGB", "minFeasibleGB", "deficitGB", "freeGB", "T_ctx",
  "kvCompFactor", "c_kv", "ckvMax", "svdRank", "sliceRatio",
  "b2", "b3", "b4", "M_total", "M_weights", "M_Z1", "M_Z2", "M_Z3", "M_Z4",
  "M_engram_vram", "M_invariants", "M_gdn", "M_kv", "M_kv_gdn", "M_overhead",
  "kl_total", "qualPct", "tokPerSec", "diskGB", "maxCtxAtBudget", "recommendedTP",
  "solveTimeMs", "candidatesEvaluated"
];

const errors = [];
let totalEvals = 0;
let totalMs = 0;

if (eng.MODEL_CATALOG.length !== 19) {{
  errors.push(`Expected 19 models in MODEL_CATALOG, got ${{eng.MODEL_CATALOG.length}}`);
}}

for (const prio of priorities) {{
  for (const model of eng.MODEL_CATALOG) {{
    let prevKL = Infinity;
    let prevBudget = -1;
    for (const b of budgets) {{
      const r = eng.solveOptimalForBudget(b, 32768, prio, model);
      totalEvals++;
      totalMs += r.solveTimeMs;

      for (const k of numericFields) {{
        const v = r[k];
        if (typeof v !== "number" || Number.isNaN(v) || !Number.isFinite(v)) {{
          errors.push(`Non-finite ${{k}}=${{v}} for ${{model.id}} @ ${{b}}GB (${{prio}})`);
        }}
      }}

      // Strict budget adherence
      if (r.feasible) {{
        if (r.M_total > b + 1e-6) {{
          errors.push(`Feasible=true but M_total=${{r.M_total}} > ${{b}}GB for ${{model.id}} (${{prio}})`);
        }}
        if (r.deficitGB !== 0) {{
          errors.push(`Feasible=true but deficitGB=${{r.deficitGB}} for ${{model.id}} (${{prio}})`);
        }}
      }} else {{
        if (r.M_total <= b + 1e-9) {{
          errors.push(`Feasible=false but M_total=${{r.M_total}} <= ${{b}}GB for ${{model.id}} (${{prio}})`);
        }}
        if (Math.abs((r.M_total - b) - r.deficitGB) > 1e-6) {{
          errors.push(`Deficit mismatch for ${{model.id}} @ ${{b}}GB (${{prio}})`);
        }}
      }}

      // 5-section VRAM conservation
      const secSum = r.M_invariants + r.M_Z2 + r.M_Z3 + r.M_engram_vram + r.M_kv_gdn + r.M_overhead;
      if (Math.abs(secSum - r.M_total) > 1e-6) {{
        errors.push(`VRAM sum mismatch ${{secSum}} != ${{r.M_total}} for ${{model.id}} @ ${{b}}GB`);
      }}

      // Monotonicity: increasing budget never yields strictly worse (higher) KL
      if (r.kl_total > prevKL + 1e-9) {{
        errors.push(
          `Monotonicity violation for ${{model.id}} (${{prio}}): KL(${{b}}GB)=${{r.kl_total.toFixed(6)}} > KL(${{prevBudget}}GB)=${{prevKL.toFixed(6)}}`
        );
      }}
      prevKL = r.kl_total;
      prevBudget = b;
    }}
  }}
}}

// Check regime progression on Qwen3.8-27B @ 128K context across 96 -> 48 -> 24 -> 16 -> 12 GB
const q27 = eng.MODEL_CATALOG.find(m => m.id === "qwen38_27b");
const trace32k = [96, 48, 24, 16, 12].map(b => eng.solveOptimalForBudget(b, 32768, "balanced", q27));
const trace128k = [96, 48, 24, 16, 12].map(b => eng.solveOptimalForBudget(b, 131072, "balanced", q27));

const distinctWeights32k = new Set(trace32k.map(r => r.schemeZ3));
const distinctKv128k = new Set(trace128k.map(r => r.kvMode));

if (distinctWeights32k.size < 4) {{
  errors.push(`Expected >= 4 distinct weight regimes for Qwen3.8-27B @ 32K, got: ${{[...distinctWeights32k].join(", ")}}`);
}}
if (distinctKv128k.size < 3) {{
  errors.push(`Expected >= 3 distinct KV modes for Qwen3.8-27B @ 128K, got: ${{[...distinctKv128k].join(", ")}}`);
}}
if (trace32k[0].schemeZ3 !== "BF16") {{
  errors.push(`Expected BF16 for Qwen3.8-27B @ 96GB, got ${{trace32k[0].schemeZ3}}`);
}}
if (!(trace128k[2].b3 > trace128k[3].b3 || trace128k[2].kvMode !== trace128k[3].kvMode)) {{
  errors.push(`Expected step-down from 24GB to 16GB on Qwen3.8-27B @ 128K`);
}}

// Check 8GB infeasible reporting on Qwen3.8-27B @ 128K
const q27_8gb = eng.solveOptimalForBudget(8, 131072, "balanced", q27);
if (q27_8gb.feasible) {{
  errors.push("Expected Qwen3.8-27B @ 8GB 128K to be physically infeasible");
}}
if (!(q27_8gb.deficitGB > 0 && q27_8gb.minFeasibleGB > 8)) {{
  errors.push("Expected positive deficitGB and minFeasibleGB > 8 for Qwen3.8-27B @ 8GB");
}}

console.log(JSON.stringify({{
  totalEvals,
  avgMs: totalMs / Math.max(1, totalEvals),
  trace32k: trace32k.map(r => ({{ budget: r.budgetGB, z3: r.schemeZ3, kv: r.kvMode, svd: r.svdRank, kl: +r.kl_total.toFixed(4), vram: +r.M_total.toFixed(2), feasible: r.feasible }})),
  trace128k: trace128k.map(r => ({{ budget: r.budgetGB, z3: r.schemeZ3, kv: r.kvMode, ckv: r.c_kv, svd: r.svdRank, kl: +r.kl_total.toFixed(4), vram: +r.M_total.toFixed(2), feasible: r.feasible }})),
  errors
}}));
"""
        proc = _run_node(harness)
        assert proc.returncode == 0, f"Node harness failed:\n{proc.stderr}\n{proc.stdout}"
        payload = json.loads(proc.stdout.strip())
        assert payload["errors"] == [], f"Solver verification errors:\n{payload['errors']}"
        assert payload["totalEvals"] == 19 * 8 * 3
        assert payload["avgMs"] < 5.0, f"Auto-solver too slow: {payload['avgMs']:.2f} ms/call"


@pytest.mark.skipif(NODE_BIN is None, reason="node not installed")
def test_dom_end_to_end_slider_drag_blueprint_and_mode_toggle() -> None:
    """Execute the full browser script in Node with a lightweight DOM stub.

    Verifies:
      - Zero runtime errors on startup with Modo Base active by default
      - Dragging sldBaseBudget from 96 -> 24 -> 16 -> 8 GB morphs Live Blueprint pills,
        populates the 'Qué cambió al mover la RAM' transition banner, and draws the
        vertical 'Presupuesto:' marker + ★ optimal point inside paretoSvg
      - Switching to Modo Avanzado and clicking btnApplyAutoBudget executes cleanly
    """
    html = HTML_PATH.read_text(encoding="utf-8")
    scripts = _extract_scripts(html)
    assert scripts, "No <script> block found"

    # Extract all element IDs and dataset attributes from the HTML so the DOM stub mirrors the real DOM
    ids = sorted(set(re.findall(r'\bid="([^"]+)"', html)))

    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=True) as tf:
        tf.write(scripts[0])
        tf.flush()

        dom_harness = f"""
const fs = require("fs");
const vm = require("vm");

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add: (...cs) => cs.forEach(c => set.add(c)),
    remove: (...cs) => cs.forEach(c => set.delete(c)),
    toggle: (c, force) => {{
      if (force === undefined) {{ if (set.has(c)) set.delete(c); else set.add(c); }}
      else if (force) set.add(c);
      else set.delete(c);
    }},
    contains: (c) => set.has(c),
    toArray: () => [...set]
  }};
}}

function makeEl(id = "") {{
  const listeners = {{}};
  const attrs = {{}};
  const el = {{
    id,
    value: "",
    checked: id === "chkSoliton" || id === "chkPESQ" || id === "chkEngramOffload" || id === "chkGdnFP32" || id === "chkHfBaseOnly",
    disabled: false,
    open: false,
    innerHTML: "",
    textContent: "",
    className: "",
    dataset: {{}},
    style: {{}},
    children: [],
    offsetWidth: 100,
    classList: makeClassList(id === "btnUiBase" ? ["active"] : []),
    appendChild(child) {{ this.children.push(child); return child; }},
    addEventListener(ev, fn) {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
    dispatch(ev, extra = {{}}) {{
      const event = Object.assign({{ target: this, preventDefault() {{}}, stopPropagation() {{}} }}, extra);
      for (const fn of (listeners[ev] || [])) fn(event);
    }},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    getAttribute(k) {{ return attrs[k]; }},
    focus() {{}},
    closest() {{ return null; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 920, height: 375 }}; }}
  }};
  return el;
}}

const elements = new Map();
for (const id of {json.dumps(ids)}) {{
  elements.set(id, makeEl(id));
}}
elements.get("sldBaseBudget").value = "24";
elements.get("sldAdvBudget").value = "24";
elements.get("selKvDtype").value = "fp8";
elements.get("selTP").value = "1";

const bpPills = new Map();
for (const p of ["schemeZ3","schemeZ2","kvMode","c_kv","svdRank","ctx","kl","qual","toks","disk"]) {{
  const pill = makeEl("pill_" + p);
  pill.dataset.param = p;
  bpPills.set(p, pill);
}}

const body = makeEl("body");
body.classList = makeClassList(["ui-mode-base"]);

const documentStub = {{
  body,
  getElementById(id) {{
    if (!elements.has(id)) elements.set(id, makeEl(id));
    return elements.get(id);
  }},
  createElement(tag) {{ return makeEl(tag); }},
  querySelector(sel) {{
    const m = sel.match(/data-param="([^"]+)"/);
    if (m) return bpPills.get(m[1]) || null;
    return null;
  }},
  querySelectorAll() {{ return []; }}
}};

const store = new Map();
const storageStub = {{
  getItem: (k) => store.has(k) ? store.get(k) : null,
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k)
}};

const sandbox = {{
  window: null,
  document: documentStub,
  localStorage: storageStub,
  sessionStorage: storageStub,
  performance: globalThis.performance,
  console,
  Math, Number, String, Array, Object, Set, Map, JSON, RegExp, Error, Date,
  parseInt, parseFloat, isNaN, isFinite, encodeURIComponent,
  setTimeout, clearTimeout,
  fetch: async () => ({{ ok: false, status: 503 }})
}};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;

const code = fs.readFileSync({json.dumps(tf.name)}, "utf8");
vm.runInNewContext(code, sandbox, {{ filename: "simulador_pareto_vram.js" }});

const out = {{}};
out.initialBaseMode = body.classList.contains("ui-mode-base");
out.initialZ3 = elements.get("bpValZ3").textContent;
out.initialSvgHasBudget = elements.get("paretoSvg").innerHTML.includes("Presupuesto: 24.0 GB");
out.initialSvgHasStar = elements.get("paretoSvg").innerHTML.includes("★");

// Drag budget slider 96 -> 24 -> 16 -> 8 GB
const sld = elements.get("sldBaseBudget");
const states = [];
for (const gb of [96, 24, 16, 8]) {{
  sld.value = String(gb);
  sld.dispatch("input");
  states.push({{
    gb,
    readout: elements.get("baseBudgetReadout").textContent,
    z3: elements.get("bpValZ3").textContent,
    kv: elements.get("bpValKv").textContent,
    status: elements.get("bpStatusBadge").textContent,
    transition: elements.get("bpTransitionLine").innerHTML,
    svgHasBudget: elements.get("paretoSvg").innerHTML.includes(`Presupuesto: ${{gb.toFixed(1)}} GB`),
    z3Pulsed: bpPills.get("schemeZ3").classList.contains("changed")
  }});
}}
out.dragStates = states;

// Toggle to Modo Avanzado and apply auto-optimal
elements.get("btnUiAdvanced").dispatch("click");
out.advancedActive = body.classList.contains("ui-mode-advanced") && !body.classList.contains("ui-mode-base");
elements.get("sldAdvBudget").value = "24";
elements.get("sldAdvBudget").dispatch("input");
elements.get("btnApplyAutoBudget").dispatch("click");
out.afterApplyZ3 = elements.get("bpValZ3").textContent;
out.afterApplyBtnText = elements.get("btnApplyAutoBudget").textContent;

// Toggle back to Modo Base
elements.get("btnUiBase").dispatch("click");
out.backToBase = body.classList.contains("ui-mode-base");

console.log(JSON.stringify(out));
"""
        proc = _run_node(dom_harness)
        assert proc.returncode == 0, f"DOM harness failed:\n{proc.stderr}\n{proc.stdout}"
        res = json.loads(proc.stdout.strip())

        assert res["initialBaseMode"] is True
        assert res["initialSvgHasBudget"] is True
        assert res["initialSvgHasStar"] is True
        assert "NaN" not in res["initialZ3"]

        drag = {s["gb"]: s for s in res["dragStates"]}
        assert drag[96]["z3"].startswith("BF16")
        assert drag[96]["svgHasBudget"] is True
        assert drag[24]["z3"] != drag[96]["z3"]
        assert drag[24]["z3Pulsed"] is True
        assert "Qué cambió al mover la RAM" in drag[24]["transition"]
        assert drag[16]["z3"] != drag[24]["z3"] or drag[16]["kv"] != drag[24]["kv"]
        assert "EXCEDE" in drag[8]["status"]

        assert res["advancedActive"] is True
        assert "24.0 GB" in res["afterApplyBtnText"]
        assert "NaN" not in res["afterApplyZ3"]
        assert res["backToBase"] is True
