"""
Dynamic Unified Cross-Dashboard Synthesizer.

Combines already-completed four-step outputs (Step 1: Sentinel, Step 2: Feature Interpreter,
Step 3: Causal Reasoner, Step 4: Executive Synthesizer) for ANY dynamically selected set of
dashboards into ONE Unified Cross-Dashboard Processing Report (UnifiedDecisionDossier).

Design Invariants:
- Never re-runs individual dashboard pipelines.
- Never hardcodes dashboard counts, dashboard IDs, department names, or fixed combinations.
- Reads dashboard/department metadata dynamically from causal_graph.yaml and caller config.
- Never forces causal relationships between unrelated dashboards.
- Reports missing dashboard stages clearly instead of inventing results.
- Guarantees Net Exposure = Gross Exposure - Overlap Adjustment (>= 0).
"""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from portal.agents.config import get_causal_graph_config
from portal.agents.schemas import (
    ConfidenceBreakdown,
    RecommendedAction,
    UnifiedAnomalySummary,
    UnifiedCausalChain,
    UnifiedDashboardInput,
    UnifiedDecisionDossier,
    UnifiedDepartmentImpact,
    UnifiedDriverSummary,
    UnifiedFinancialImpact,
    UnifiedFlowNodeFinding,
    UnifiedScenarioPlan,
)

logger = logging.getLogger(__name__)


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _dedupe_preserve(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


class DynamicUnifiedSynthesizer:
    """
    Executes the four Unified Synthesis steps over precomputed per-dashboard outputs.
    """

    def __init__(self, causal_graph_cfg: Optional[Dict[str, Any]] = None):
        self.graph_cfg = causal_graph_cfg if causal_graph_cfg is not None else get_causal_graph_config()
        self._node_meta: Dict[str, Dict[str, str]] = {}
        for node in self.graph_cfg.get("nodes", []) or []:
            nid = str(node.get("id", "")).upper().strip()
            if nid:
                self._node_meta[nid] = {
                    "name": str(node.get("name") or nid),
                    "department": str(node.get("stage") or node.get("department") or "Operations"),
                }

    def _resolve_meta(
        self,
        dashboard_id: str,
        dashboard_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[str, str]:
        """Resolve (dashboard_name, department) dynamically from caller metadata or causal_graph.yaml."""
        did = str(dashboard_id or "").upper().strip()
        meta_override = (dashboard_metadata or {}).get(did, {})
        graph_meta = self._node_meta.get(did, {})
        name = str(meta_override.get("name") or graph_meta.get("name") or did)
        dept = str(
            meta_override.get("department")
            or meta_override.get("stage")
            or graph_meta.get("department")
            or "Operations"
        )
        return name, dept

    # ------------------------------------------------------------------
    # Step 0: Collect Existing Four-Step Outputs (No Re-Execution)
    # ------------------------------------------------------------------
    def collect_existing_outputs(
        self,
        selected_dashboard_ids: List[str],
        completed_results: Dict[str, Dict[str, Any]],
        dashboard_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[UnifiedDashboardInput]:
        """
        Normalize already-completed Step 1-4 outputs for every selected dashboard.
        Accepts either native orchestrator dicts (anomaly_report/interpreter_report/causal_analysis/dossier)
        or ReAct bridge payloads (agentic_anomalies/agentic_interpret_drivers/agentic_causal/agentic_dossier).
        """
        collected: List[UnifiedDashboardInput] = []
        clean_ids = _dedupe_preserve([str(d).upper().strip() for d in selected_dashboard_ids if str(d).strip()])

        for did in clean_ids:
            raw = (completed_results or {}).get(did) or (completed_results or {}).get(did.lower()) or {}
            name, dept = self._resolve_meta(did, dashboard_metadata)
            if isinstance(raw, dict):
                name = str(raw.get("dashboard_name") or name)
                dept = str(raw.get("department") or dept)

            s1 = self._extract_step1(did, raw)
            s2 = self._extract_step2(did, raw)
            s3 = self._extract_step3(did, raw)
            s4 = self._extract_step4(did, raw)
            evids = self._extract_evidence(raw, s1, s2, s3, s4)

            available: List[str] = []
            missing: List[str] = []
            for label, payload in (
                ("step1_sentinel", s1),
                ("step2_interpreter", s2),
                ("step3_reasoner", s3),
                ("step4_synthesizer", s4),
            ):
                if payload and payload.get("_present"):
                    available.append(label)
                else:
                    missing.append(label)

            collected.append(
                UnifiedDashboardInput(
                    dashboard_id=did,
                    dashboard_name=name,
                    department=dept,
                    step1_sentinel=s1,
                    step2_interpreter=s2,
                    step3_reasoner=s3,
                    step4_synthesizer=s4,
                    evidence_items=evids,
                    available_stages=available,
                    missing_stages=missing,
                )
            )
        return collected

    def _extract_step1(self, did: str, raw: Dict[str, Any]) -> Dict[str, Any]:
        if not raw:
            return {}
        anom_rep = raw.get("anomaly_report") or raw.get("agentic_anomalies") or {}
        if hasattr(anom_rep, "model_dump"):
            anom_rep = anom_rep.model_dump()
        step1_audit = raw.get("step1_audit_report") or {}
        anomalies = list(anom_rep.get("anomalies") or []) if isinstance(anom_rep, dict) else []
        if not anomalies and not step1_audit:
            return {}
        return {
            "_present": True,
            "anomalies": anomalies,
            "step1_audit": step1_audit,
            "total_exposure_usd": _to_float(anom_rep.get("total_exposure_usd") if isinstance(anom_rep, dict) else 0.0),
        }

    def _extract_step2(self, did: str, raw: Dict[str, Any]) -> Dict[str, Any]:
        if not raw:
            return {}
        interp = raw.get("interpreter_report") or {}
        if hasattr(interp, "model_dump"):
            interp = interp.model_dump()
        s2_drivers = raw.get("agentic_interpret_drivers") or []
        s2_report = raw.get("step2_root_cause_report") or {}
        global_drivers = interp.get("global_drivers", {}) if isinstance(interp, dict) else {}
        shared_drivers = interp.get("shared_drivers", []) if isinstance(interp, dict) else []
        if not global_drivers and not s2_drivers and not s2_report and not shared_drivers:
            return {}
        return {
            "_present": True,
            "global_drivers": global_drivers,
            "shared_drivers": shared_drivers,
            "agentic_interpret_drivers": list(s2_drivers),
            "step2_report": s2_report,
        }

    def _extract_step3(self, did: str, raw: Dict[str, Any]) -> Dict[str, Any]:
        if not raw:
            return {}
        causal = raw.get("causal_analysis") or raw.get("agentic_causal") or {}
        if hasattr(causal, "model_dump"):
            causal = causal.model_dump()
        prop_info = raw.get("agentic_propagation_info") or {}
        if not causal and not prop_info:
            return {}
        chains = causal.get("chains", []) if isinstance(causal, dict) else []
        edges = causal.get("validated_edges", []) if isinstance(causal, dict) else []
        exposure = causal.get("exposure", {}) if isinstance(causal, dict) else {}
        return {
            "_present": True,
            "chains": list(chains),
            "validated_edges": list(edges),
            "exposure": exposure if isinstance(exposure, dict) else {},
            "propagation_info": prop_info if isinstance(prop_info, dict) else {},
        }

    def _extract_step4(self, did: str, raw: Dict[str, Any]) -> Dict[str, Any]:
        if not raw:
            return {}
        dossier = raw.get("dossier") or raw.get("agentic_dossier") or {}
        if hasattr(dossier, "model_dump"):
            dossier = dossier.model_dump()
        scenarios = raw.get("agentic_remediation_scenarios") or []
        if not dossier and not scenarios:
            return {}
        return {
            "_present": True,
            "dossier": dossier if isinstance(dossier, dict) else {},
            "scenarios": list(scenarios),
        }

    def _extract_evidence(
        self,
        raw: Dict[str, Any],
        s1: Dict[str, Any],
        s2: Dict[str, Any],
        s3: Dict[str, Any],
        s4: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        evids: List[Dict[str, Any]] = []
        for item in raw.get("evidence_items", []) or []:
            if isinstance(item, dict):
                evids.append(item)
        return evids

    # ------------------------------------------------------------------
    # Unified Step 1: Anomaly Synthesis
    # ------------------------------------------------------------------
    def synthesize_step1_anomalies(
        self,
        dashboards: List[UnifiedDashboardInput],
    ) -> UnifiedAnomalySummary:
        """Combine Sentinel results across all selected dashboards without repeating full reports."""
        breaches: List[Dict[str, Any]] = []
        criticals: List[Dict[str, Any]] = []
        dashboard_issues: Dict[str, List[Dict[str, Any]]] = {}
        missing_stages: Dict[str, List[str]] = {}
        problem_freq: Dict[str, Dict[str, Any]] = {}
        evid_ids: List[str] = []
        critical_count = 0
        high_count = 0
        dashboards_with_breaches = 0

        for d in dashboards:
            if "step1_sentinel" in d.missing_stages:
                missing_stages[d.dashboard_id] = list(d.missing_stages)
                continue

            anoms = d.step1_sentinel.get("anomalies", [])
            s1_audit = d.step1_sentinel.get("step1_audit", {})
            d_issues: List[Dict[str, Any]] = []
            has_breach = False

            for a in anoms:
                sev = str(a.get("severity", "medium")).lower()
                atype = str(a.get("type", "hotspot"))
                metric = str(a.get("metric") or a.get("target_column") or d.dashboard_name)
                desc = str(a.get("description") or f"{metric} anomaly in {d.dashboard_id}")
                obs = a.get("observed")
                thresh = a.get("sla_target") if a.get("sla_target") is not None else a.get("threshold")
                a_evids = [str(e) for e in (a.get("evidence_ids") or [])]
                evid_ids.extend(a_evids)

                issue_rec = {
                    "dashboard_id": d.dashboard_id,
                    "dashboard_name": d.dashboard_name,
                    "department": d.department,
                    "anomaly_id": a.get("id", ""),
                    "type": atype,
                    "severity": sev,
                    "metric": metric,
                    "observed": obs,
                    "baseline_or_threshold": thresh,
                    "description": desc,
                    "evidence_ids": a_evids,
                }
                d_issues.append(issue_rec)
                if atype in ("threshold_breach", "kpi_regression", "low_sxi") or sev in ("critical", "high"):
                    has_breach = True
                    breaches.append(issue_rec)
                if sev == "critical":
                    critical_count += 1
                    criticals.append(issue_rec)
                elif sev == "high":
                    high_count += 1

                # Track repeated / common operational problem types across dashboards
                pkey = f"{atype}:{metric.lower()}"
                entry = problem_freq.setdefault(
                    pkey,
                    {
                        "pattern": f"{atype.replace('_', ' ').title()} on {metric}",
                        "dashboards": set(),
                        "departments": set(),
                        "occurrences": 0,
                    },
                )
                entry["dashboards"].add(d.dashboard_id)
                entry["departments"].add(d.department)
                entry["occurrences"] += 1

            # Also inspect step1_audit summary if anomalies list was empty
            if not d_issues and isinstance(s1_audit, dict) and s1_audit:
                what_h = s1_audit.get("what_happened", {})
                status_str = str(what_h.get("status") or s1_audit.get("status") or "").lower()
                if status_str in ("breached", "critical", "high", "warning"):
                    has_breach = True
                    rec = {
                        "dashboard_id": d.dashboard_id,
                        "dashboard_name": d.dashboard_name,
                        "department": d.department,
                        "anomaly_id": f"ANOM-{d.dashboard_id}-AUDIT",
                        "type": "threshold_breach",
                        "severity": "critical" if status_str in ("breached", "critical") else "high",
                        "metric": what_h.get("metric_name") or d.dashboard_name,
                        "observed": what_h.get("observed_value"),
                        "baseline_or_threshold": what_h.get("target_value"),
                        "description": what_h.get("explanation") or s1_audit.get("what_text") or d.dashboard_name,
                        "evidence_ids": [],
                    }
                    d_issues.append(rec)
                    breaches.append(rec)
                    if rec["severity"] == "critical":
                        critical_count += 1
                        criticals.append(rec)
                    else:
                        high_count += 1

            if has_breach:
                dashboards_with_breaches += 1
            if d_issues:
                dashboard_issues[d.dashboard_id] = d_issues

        repeated: List[Dict[str, Any]] = []
        common_problems: List[str] = []
        for entry in problem_freq.values():
            if len(entry["dashboards"]) > 1 or entry["occurrences"] > 1:
                repeated.append(
                    {
                        "pattern": entry["pattern"],
                        "dashboards": sorted(entry["dashboards"]),
                        "departments": sorted(entry["departments"]),
                        "occurrences": entry["occurrences"],
                    }
                )
                common_problems.append(
                    f"{entry['pattern']} across {', '.join(sorted(entry['dashboards']))}"
                )

        if len(missing_stages) == len(dashboards) and dashboards:
            overall_status = "INCOMPLETE"
        elif critical_count > 0:
            overall_status = "CRITICAL"
        elif high_count > 0 or dashboards_with_breaches > 0:
            overall_status = "HIGH"
        else:
            overall_status = "HEALTHY"

        return UnifiedAnomalySummary(
            overall_status=overall_status,
            total_dashboards_selected=len(dashboards),
            dashboards_with_breaches=dashboards_with_breaches,
            total_anomalies=sum(len(v) for v in dashboard_issues.values()),
            critical_count=critical_count,
            high_count=high_count,
            overall_kpi_breaches=breaches,
            critical_anomalies=criticals,
            common_operational_problems=_dedupe_preserve(common_problems),
            repeated_anomalies=repeated,
            dashboard_wise_issues=dashboard_issues,
            missing_dashboard_stages=missing_stages,
            evidence_ids=_dedupe_preserve(evid_ids),
        )

    # ------------------------------------------------------------------
    # Unified Step 2: Driver Synthesis
    # ------------------------------------------------------------------
    def synthesize_step2_drivers(
        self,
        dashboards: List[UnifiedDashboardInput],
    ) -> UnifiedDriverSummary:
        """Combine Feature Interpreter results across all selected dashboards."""
        driver_agg: Dict[str, Dict[str, Any]] = {}
        positive_list: List[Dict[str, Any]] = []
        negative_list: List[Dict[str, Any]] = []
        evid_ids: List[str] = []

        for d in dashboards:
            if "step2_interpreter" in d.missing_stages:
                continue

            g_map = d.step2_interpreter.get("global_drivers", {})
            if isinstance(g_map, dict):
                for sol_key, drv_list in g_map.items():
                    if not isinstance(drv_list, list):
                        continue
                    for drv in drv_list:
                        feat = str(drv.get("feature") or drv.get("business_label") or "").strip()
                        if not feat:
                            continue
                        label = str(drv.get("business_label") or feat)
                        direction = str(drv.get("direction") or "neutral").lower()
                        imp = _to_float(drv.get("importance_pct") or drv.get("importance_score") or 0.0)
                        d_evids = [str(e) for e in (drv.get("evidence_ids") or [])]
                        evid_ids.extend(d_evids)
                        self._accumulate_driver(
                            driver_agg, feat, label, direction, imp,
                            d.dashboard_id, d.department, d_evids, positive_list, negative_list
                        )

            for drv in d.step2_interpreter.get("agentic_interpret_drivers", []) or []:
                feat = str(drv.get("col") or drv.get("feature") or drv.get("name") or "").strip()
                if not feat:
                    continue
                label = str(drv.get("name") or feat)
                direction = str(drv.get("direction") or "negative").lower()
                imp = _to_float(drv.get("pct") or drv.get("importance_pct") or 0.0)
                self._accumulate_driver(
                    driver_agg, feat, label, direction, imp,
                    d.dashboard_id, d.department, [], positive_list, negative_list
                )

            for sd in d.step2_interpreter.get("shared_drivers", []) or []:
                feat = str(sd.get("feature") or "").strip()
                if not feat:
                    continue
                label = str(sd.get("business_label") or feat)
                score = _to_float(sd.get("cross_solution_friction_score") or 0.0)
                s_evids = [str(e) for e in (sd.get("evidence_ids") or [])]
                evid_ids.extend(s_evids)
                self._accumulate_driver(
                    driver_agg, feat, label, "negative", score,
                    d.dashboard_id, d.department, s_evids, positive_list, negative_list
                )

        ranked_all = sorted(
            driver_agg.values(),
            key=lambda x: (len(x["dashboards"]), x["total_importance"]),
            reverse=True,
        )

        common_drivers: List[Dict[str, Any]] = []
        shared_features: List[Dict[str, Any]] = []
        multi_dash: List[Dict[str, Any]] = []
        multi_dept: List[Dict[str, Any]] = []
        patterns: List[str] = []

        for item in ranked_all:
            dash_list = sorted(item["dashboards"])
            dept_list = sorted(item["departments"])
            rec = {
                "feature": item["feature"],
                "business_label": item["business_label"],
                "direction": item["direction"],
                "avg_importance": round(item["total_importance"] / max(1, item["count"]), 2),
                "dashboards_affected": dash_list,
                "departments_affected": dept_list,
                "evidence_ids": _dedupe_preserve(item["evidence_ids"]),
            }
            common_drivers.append(rec)
            if len(dash_list) > 1:
                shared_features.append(rec)
                multi_dash.append(rec)
                patterns.append(
                    f"Shared driver '{item['business_label']}' impacts {', '.join(dash_list)}"
                )
            if len(dept_list) > 1:
                multi_dept.append(rec)
                patterns.append(
                    f"Cross-department driver '{item['business_label']}' spans {', '.join(dept_list)}"
                )

        positive_sorted = sorted(positive_list, key=lambda x: x.get("importance", 0.0), reverse=True)[:10]
        negative_sorted = sorted(negative_list, key=lambda x: x.get("importance", 0.0), reverse=True)[:10]

        return UnifiedDriverSummary(
            common_root_cause_drivers=common_drivers[:15],
            shared_features=shared_features,
            strongest_positive_drivers=positive_sorted,
            strongest_negative_drivers=negative_sorted,
            multi_dashboard_drivers=multi_dash,
            multi_department_drivers=multi_dept,
            common_operational_patterns=_dedupe_preserve(patterns),
            evidence_ids=_dedupe_preserve(evid_ids),
        )

    def _accumulate_driver(
        self,
        driver_agg: Dict[str, Dict[str, Any]],
        feat: str,
        label: str,
        direction: str,
        imp: float,
        dashboard_id: str,
        department: str,
        evids: List[str],
        positive_list: List[Dict[str, Any]],
        negative_list: List[Dict[str, Any]],
    ) -> None:
        key = feat.lower().strip()
        entry = driver_agg.setdefault(
            key,
            {
                "feature": feat,
                "business_label": label,
                "direction": direction,
                "total_importance": 0.0,
                "count": 0,
                "dashboards": set(),
                "departments": set(),
                "evidence_ids": [],
            },
        )
        entry["total_importance"] += imp
        entry["count"] += 1
        entry["dashboards"].add(dashboard_id)
        entry["departments"].add(department)
        entry["evidence_ids"].extend(evids)

        snap = {
            "feature": feat,
            "business_label": label,
            "dashboard_id": dashboard_id,
            "department": department,
            "importance": round(imp, 2),
            "direction": direction,
        }
        if direction == "positive":
            positive_list.append(snap)
        elif direction == "negative":
            negative_list.append(snap)

    # ------------------------------------------------------------------
    # Unified Step 3: Upstream–Downstream & Financial Consolidation
    # ------------------------------------------------------------------
    def synthesize_step3_causal_flow(
        self,
        dashboards: List[UnifiedDashboardInput],
        anomaly_summary: UnifiedAnomalySummary,
        driver_summary: UnifiedDriverSummary,
    ) -> Tuple[
        List[UnifiedFlowNodeFinding],
        List[UnifiedFlowNodeFinding],
        List[UnifiedFlowNodeFinding],
        List[UnifiedCausalChain],
        UnifiedFinancialImpact,
        List[str],
    ]:
        """
        Build dynamic upstream -> intermediate -> downstream flow strictly among selected dashboards
        using existing Causal Reasoner results and causal_graph.yaml, plus deduplicated financial impact.
        """
        selected_set = {d.dashboard_id for d in dashboards}
        dash_by_id = {d.dashboard_id: d for d in dashboards}
        caveats: List[str] = []

        # Collect existing edges between selected dashboards from Step 3 outputs
        edge_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for d in dashboards:
            for e in d.step3_reasoner.get("validated_edges", []) or []:
                c = str(e.get("cause_solution", "")).upper().strip()
                ef = str(e.get("effect_solution", "")).upper().strip()
                if c in selected_set and ef in selected_set and c != ef:
                    status = str(e.get("status", "supported association")).lower()
                    if status == "unsupported":
                        continue
                    edge_lookup[(c, ef)] = {
                        "cause": c,
                        "effect": ef,
                        "mechanism": str(e.get("mechanism") or f"{c} impacts {ef}"),
                        "status": status if status in ("validated", "supported association", "weak") else "hypothesis",
                        "strength": _to_float(e.get("strength") or e.get("spearman_corr") or 0.5),
                        "evidence_ids": [str(x) for x in (e.get("test_evidence_ids") or [])],
                    }

        # Supplement with causal_graph.yaml edges ONLY between selected dashboards
        shared_pairs: Set[Tuple[str, str]] = set()
        for sd in driver_summary.shared_features:
            ds = sd.get("dashboards_affected", [])
            for i in range(len(ds)):
                for j in range(i + 1, len(ds)):
                    shared_pairs.add((ds[i], ds[j]))
                    shared_pairs.add((ds[j], ds[i]))

        for spec in self.graph_cfg.get("edges", []) or []:
            c = str(spec.get("cause", "")).upper().strip()
            ef = str(spec.get("effect", "")).upper().strip()
            if c in selected_set and ef in selected_set and c != ef and (c, ef) not in edge_lookup:
                has_shared = (c, ef) in shared_pairs
                both_anomalous = (
                    c in anomaly_summary.dashboard_wise_issues
                    and ef in anomaly_summary.dashboard_wise_issues
                )
                if has_shared and both_anomalous:
                    status = "supported association"
                    strength = _to_float(spec.get("weight", 0.6))
                elif has_shared or both_anomalous:
                    status = "weak"
                    strength = _to_float(spec.get("weight", 0.4))
                else:
                    status = "hypothesis"
                    strength = _to_float(spec.get("weight", 0.25))
                edge_lookup[(c, ef)] = {
                    "cause": c,
                    "effect": ef,
                    "mechanism": str(spec.get("mechanism") or f"{c} propagates to {ef}"),
                    "status": status,
                    "strength": strength,
                    "evidence_ids": [f"GRAPH-{c}-{ef}"],
                }

        active_edges = list(edge_lookup.values())
        if len(selected_set) > 1 and not active_edges:
            caveats.append(
                "No validated or graph-defined causal links connect the selected dashboards; "
                "unrelated dashboards were not forced into artificial chains."
            )

        # Build adjacency & in/out degree among connected selected dashboards
        adj: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        in_deg: Dict[str, int] = defaultdict(int)
        out_deg: Dict[str, int] = defaultdict(int)
        connected_nodes: Set[str] = set()
        for e in active_edges:
            adj[e["cause"]].append(e)
            out_deg[e["cause"]] += 1
            in_deg[e["effect"]] += 1
            connected_nodes.add(e["cause"])
            connected_nodes.add(e["effect"])

        # Financial consolidation
        fin_impact = self._consolidate_financial_exposure(dashboards, active_edges)

        # Classify connected dashboards into upstream / intermediate / downstream
        upstream_findings: List[UnifiedFlowNodeFinding] = []
        intermediate_findings: List[UnifiedFlowNodeFinding] = []
        downstream_findings: List[UnifiedFlowNodeFinding] = []

        exp_by_dash = {b["dashboard_id"]: b["annual_usd"] for b in fin_impact.dashboard_breakdown}
        for nid in sorted(connected_nodes):
            d = dash_by_id[nid]
            ind = in_deg.get(nid, 0)
            outd = out_deg.get(nid, 0)
            if ind == 0 and outd > 0:
                role = "upstream"
            elif ind > 0 and outd > 0:
                role = "intermediate"
            else:
                role = "downstream"

            issues = anomaly_summary.dashboard_wise_issues.get(nid, [])
            kpi_prob = issues[0]["description"] if issues else f"Operational telemetry in {d.dashboard_name}"
            rc_cands = [
                str(drv.get("business_label") or drv.get("feature"))
                for drv in (d.step2_interpreter.get("agentic_interpret_drivers") or [])[:3]
            ]
            mechs = [
                e["mechanism"]
                for e in active_edges
                if e["cause"] == nid or e["effect"] == nid
            ]
            evids = _dedupe_preserve(
                [ev for iss in issues for ev in iss.get("evidence_ids", [])]
                + [ev for e in active_edges if e["cause"] == nid or e["effect"] == nid for ev in e.get("evidence_ids", [])]
            )
            finding = UnifiedFlowNodeFinding(
                dashboard_id=nid,
                dashboard_name=d.dashboard_name,
                department=d.department,
                role=role,
                kpi_problem=kpi_prob,
                root_cause_candidates=rc_cands,
                causal_mechanisms=_dedupe_preserve(mechs),
                impact_summary=f"{d.dashboard_name} ({d.department}) — {len(issues)} active finding(s)",
                financial_consequence_usd=exp_by_dash.get(nid, 0.0),
                supporting_evidence=evids,
            )
            if role == "upstream":
                upstream_findings.append(finding)
            elif role == "intermediate":
                intermediate_findings.append(finding)
            else:
                downstream_findings.append(finding)

        # Build dynamic acyclic causal chains
        chains = self._build_causal_chains(active_edges, dash_by_id)
        return upstream_findings, intermediate_findings, downstream_findings, chains, fin_impact, caveats

    def _build_causal_chains(
        self,
        active_edges: List[Dict[str, Any]],
        dash_by_id: Dict[str, UnifiedDashboardInput],
    ) -> List[UnifiedCausalChain]:
        if not active_edges:
            return []
        adj: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        in_deg: Dict[str, int] = defaultdict(int)
        nodes: Set[str] = set()
        for e in active_edges:
            adj[e["cause"]].append(e)
            in_deg[e["effect"]] += 1
            nodes.add(e["cause"])
            nodes.add(e["effect"])

        roots = sorted([n for n in nodes if in_deg.get(n, 0) == 0]) or [sorted(nodes)[0]]
        chains: List[UnifiedCausalChain] = []

        def dfs(curr: str, path_nodes: List[str], path_edges: List[Dict[str, Any]]) -> None:
            outs = [e for e in adj.get(curr, []) if e["effect"] not in path_nodes]
            if not outs:
                if len(path_nodes) >= 2:
                    statuses = [e["status"] for e in path_edges]
                    if all(s == "validated" for s in statuses):
                        c_status = "validated"
                    elif any(s in ("validated", "supported association") for s in statuses):
                        c_status = "supported association"
                    elif any(s == "weak" for s in statuses):
                        c_status = "weak"
                    else:
                        c_status = "hypothesis"
                    avg_str = sum(e["strength"] for e in path_edges) / max(1, len(path_edges))
                    depts = _dedupe_preserve([dash_by_id[n].department for n in path_nodes])
                    evids = _dedupe_preserve([ev for e in path_edges for ev in e.get("evidence_ids", [])])
                    chains.append(
                        UnifiedCausalChain(
                            chain_id=f"UCHAIN-{len(chains) + 1:03d}",
                            nodes=list(path_nodes),
                            departments=depts,
                            edges=list(path_edges),
                            relationship_strength=round(avg_str, 3),
                            validation_status=c_status,
                            narrative=" -> ".join(path_nodes) + f" ({c_status})",
                            evidence_ids=evids,
                        )
                    )
                return
            for e in outs[:3]:
                dfs(e["effect"], path_nodes + [e["effect"]], path_edges + [e])

        for r in roots:
            dfs(r, [r], [])
        return chains

    def _consolidate_financial_exposure(
        self,
        dashboards: List[UnifiedDashboardInput],
        active_edges: List[Dict[str, Any]],
    ) -> UnifiedFinancialImpact:
        """
        Compute Gross Exposure, Overlap Adjustment, and Net Exposure = Gross - Overlap,
        preserving actual / estimated / default_assumption attribution.
        """
        gross_usd = 0.0
        actual_usd = 0.0
        estimated_usd = 0.0
        default_usd = 0.0
        reported_overlap = 0.0
        breakdown: List[Dict[str, Any]] = []
        evid_ids: List[str] = []
        dash_annual: Dict[str, float] = {}

        for d in dashboards:
            exp = d.step3_reasoner.get("exposure", {})
            lines = exp.get("lines", []) if isinstance(exp, dict) else []
            d_gross = 0.0
            d_source = "estimated"

            if lines:
                for ln in lines:
                    sol = str(ln.get("solution", "")).upper().strip()
                    if sol and sol != d.dashboard_id and len(dashboards) > 1:
                        continue
                    amt = _to_float(ln.get("annual_usd", 0.0))
                    d_gross += amt
                    src_map = ln.get("assumption_sources", {}) or {}
                    if any(v in ("customer", "empirical_dataset") for v in src_map.values()):
                        actual_usd += amt
                        d_source = "actual"
                    elif any(v == "default" for v in src_map.values()) or exp.get("uses_default_assumptions"):
                        default_usd += amt
                        d_source = "default_assumption"
                    else:
                        estimated_usd += amt
                        d_source = "estimated"
                    evid_ids.extend([str(e) for e in (ln.get("evidence_ids") or [])])
                reported_overlap += _to_float(exp.get("overlap_adjustment_usd", 0.0))
            else:
                # Fallback to dossier exposure_summary or anomaly total_exposure_usd
                dos = d.step4_synthesizer.get("dossier", {})
                exp_sum = dos.get("exposure_summary", {}) if isinstance(dos, dict) else {}
                nums = exp_sum.get("numbers", {}) if isinstance(exp_sum, dict) else {}
                d_gross = _to_float(nums.get("net_annual_usd") or d.step1_sentinel.get("total_exposure_usd") or 0.0)
                estimated_usd += d_gross
                d_source = "estimated"

            gross_usd += d_gross
            dash_annual[d.dashboard_id] = round(d_gross, 2)
            breakdown.append(
                {
                    "dashboard_id": d.dashboard_id,
                    "dashboard_name": d.dashboard_name,
                    "department": d.department,
                    "annual_usd": round(d_gross, 2),
                    "source_type": d_source,
                }
            )

        # Deduplicate overlapping impact across connected causal edges if not already deduplicated
        edge_overlap = 0.0
        for e in active_edges:
            c_amt = dash_annual.get(e["cause"], 0.0)
            e_amt = dash_annual.get(e["effect"], 0.0)
            if c_amt > 0 and e_amt > 0:
                edge_overlap += min(c_amt, e_amt) * 0.25 * _to_float(e.get("strength", 0.5))

        overlap_usd = min(gross_usd, max(reported_overlap, edge_overlap)) if len(dashboards) > 1 else min(gross_usd, reported_overlap)
        net_usd = max(0.0, gross_usd - overlap_usd)

        return UnifiedFinancialImpact(
            gross_exposure_usd=round(gross_usd, 2),
            overlap_adjustment_usd=round(overlap_usd, 2),
            net_exposure_usd=round(net_usd, 2),
            actual_usd=round(actual_usd, 2),
            estimated_usd=round(estimated_usd, 2),
            default_assumption_usd=round(default_usd, 2),
            dashboard_breakdown=breakdown,
            deduplication_method="connected_causal_overlap_deduplication",
            evidence_ids=_dedupe_preserve(evid_ids),
        )

    # ------------------------------------------------------------------
    # Unified Step 4: Executive Synthesis
    # ------------------------------------------------------------------
    def synthesize_step4_executive(
        self,
        run_id: str,
        dashboards: List[UnifiedDashboardInput],
        anomaly_summary: UnifiedAnomalySummary,
        driver_summary: UnifiedDriverSummary,
        upstream_findings: List[UnifiedFlowNodeFinding],
        intermediate_findings: List[UnifiedFlowNodeFinding],
        downstream_findings: List[UnifiedFlowNodeFinding],
        chains: List[UnifiedCausalChain],
        fin_impact: UnifiedFinancialImpact,
        step3_caveats: List[str],
    ) -> UnifiedDecisionDossier:
        """Assemble Unified Steps 1-3 into ONE UnifiedDecisionDossier."""
        dept_groups: Dict[str, List[UnifiedDashboardInput]] = defaultdict(list)
        for d in dashboards:
            dept_groups[d.department].append(d)

        affected_depts: List[UnifiedDepartmentImpact] = []
        unified_recs: List[RecommendedAction] = []
        exp_by_dash = {b["dashboard_id"]: b["annual_usd"] for b in fin_impact.dashboard_breakdown}
        ratio = (fin_impact.net_exposure_usd / fin_impact.gross_exposure_usd) if fin_impact.gross_exposure_usd > 0 else 1.0

        for dept, d_list in sorted(dept_groups.items()):
            d_ids = [x.dashboard_id for x in d_list]
            d_names = [x.dashboard_name for x in d_list]
            anom_cnt = sum(len(anomaly_summary.dashboard_wise_issues.get(did, [])) for did in d_ids)
            crit_cnt = sum(
                1 for did in d_ids for iss in anomaly_summary.dashboard_wise_issues.get(did, [])
                if iss.get("severity") == "critical"
            )
            dept_gross = sum(exp_by_dash.get(did, 0.0) for did in d_ids)
            dept_net = round(dept_gross * ratio, 2)
            dept_drivers = _dedupe_preserve(
                [
                    drv["business_label"]
                    for drv in driver_summary.common_root_cause_drivers
                    if dept in drv.get("departments_affected", [])
                ]
            )[:5]
            dept_recs: List[str] = []
            for x in d_list:
                dos = x.step4_synthesizer.get("dossier", {})
                for act in (dos.get("actions", []) if isinstance(dos, dict) else []):
                    if isinstance(act, dict) and act.get("title"):
                        dept_recs.append(str(act["title"]))
            if not dept_recs:
                dept_recs.append(f"Stabilize KPI breaches across {', '.join(d_ids)} in {dept}.")
            dept_recs = _dedupe_preserve(dept_recs)[:4]

            affected_depts.append(
                UnifiedDepartmentImpact(
                    department=dept,
                    dashboard_ids=d_ids,
                    dashboard_names=d_names,
                    anomaly_count=anom_cnt,
                    critical_count=crit_cnt,
                    shared_drivers=dept_drivers,
                    gross_exposure_usd=round(dept_gross, 2),
                    net_exposure_usd=dept_net,
                    impact_summary=(
                        f"{dept}: {len(d_ids)} dashboard(s) ({', '.join(d_ids)}), "
                        f"{anom_cnt} anomalies ({crit_cnt} critical), net exposure ${dept_net:,.2f}."
                    ),
                    recommendations=dept_recs,
                )
            )
            unified_recs.append(
                RecommendedAction(
                    title=dept_recs[0],
                    scenario_level="L2",
                    target_solutions=d_ids,
                    owner_function=dept,
                    horizon="30d",
                    evidence_ids=_dedupe_preserve(anomaly_summary.evidence_ids[:3] or ["EVID-UNIFIED-001"]),
                )
            )

        selected_ids = [d.dashboard_id for d in dashboards]
        all_depts = [ad.department for ad in affected_depts]
        top_drivers = [d["business_label"] for d in driver_summary.common_root_cause_drivers[:3]]

        scenarios = [
            UnifiedScenarioPlan(
                level="L1",
                title=f"Tactical SLA Stabilization across {', '.join(selected_ids)}",
                horizon="14-30 Days",
                owner="Department Operations Leads",
                is_recommended=False,
                target_dashboards=selected_ids,
                target_departments=all_depts,
                bullets=[
                    f"Address {anomaly_summary.critical_count} critical anomaly(s) across {anomaly_summary.dashboards_with_breaches} breached dashboard(s).",
                    f"Monitor top drivers: {', '.join(top_drivers) if top_drivers else 'active operational levers'}.",
                ],
                expected_recovery=f"Up to 35% reduction in net exposure (${fin_impact.net_exposure_usd * 0.35:,.0f})",
                effort_cost="Low (Policy & Threshold Tuning)",
                confidence=0.90,
            ),
            UnifiedScenarioPlan(
                level="L2",
                title=f"Cross-Department Coordinated Remediation ({', '.join(all_depts)})",
                horizon="30-60 Days",
                owner="VP Operations & Cross-Functional Leads",
                is_recommended=True,
                target_dashboards=selected_ids,
                target_departments=all_depts,
                bullets=[
                    f"Eliminate shared bottlenecks spanning {', '.join(all_depts)}.",
                    f"Break {len(chains)} cross-dashboard causal propagation chain(s) to recover ${fin_impact.net_exposure_usd * 0.65:,.0f}.",
                ],
                expected_recovery=f"Up to 65% reduction in net exposure (${fin_impact.net_exposure_usd * 0.65:,.0f})",
                effort_cost="Medium (Cross-Department Process Alignment)",
                confidence=0.86,
            ),
            UnifiedScenarioPlan(
                level="L3",
                title="Structural End-to-End Telemetry & Prevention Redesign",
                horizon="60-90 Days",
                owner="Executive Leadership (CSCO / COO)",
                is_recommended=False,
                target_dashboards=selected_ids,
                target_departments=all_depts,
                bullets=[
                    "Automate upstream-to-downstream guardrails across all selected departments.",
                    f"Target full mitigation of ${fin_impact.net_exposure_usd:,.0f} net annualized exposure.",
                ],
                expected_recovery=f"Up to 85% structural recovery (${fin_impact.net_exposure_usd * 0.85:,.0f})",
                effort_cost="High (Structural & Systems Integration)",
                confidence=0.78,
            ),
        ]

        # Confidence & Evidence
        completeness = sum(len(d.available_stages) for d in dashboards) / max(1, 4 * len(dashboards))
        edge_val = (
            sum(1 for c in chains if c.validation_status in ("validated", "supported association")) / len(chains)
            if chains else (1.0 if len(dashboards) == 1 else 0.5)
        )
        all_evids = _dedupe_preserve(
            anomaly_summary.evidence_ids + driver_summary.evidence_ids + fin_impact.evidence_ids
        )
        conf = ConfidenceBreakdown(
            model_reliability=round(min(1.0, completeness), 3),
            edge_validation=round(min(1.0, edge_val), 3),
            data_quality=round(min(1.0, 0.9 if not anomaly_summary.missing_dashboard_stages else 0.7), 3),
            overall=round(min(1.0, (completeness + edge_val + 0.85) / 3.0), 3),
        )

        caveats = list(step3_caveats)
        missing_reports = {d.dashboard_id: d.missing_stages for d in dashboards if d.missing_stages}
        if missing_reports:
            caveats.append(f"Missing pipeline stages reported (not invented): {missing_reports}")
        if fin_impact.default_assumption_usd > 0:
            caveats.append(
                f"${fin_impact.default_assumption_usd:,.2f} of gross exposure relies on default assumptions."
            )
        if not all_evids:
            caveats.append("Limited formal Evidence IDs present in upstream artifacts; summary relies on stage outputs.")

        risks = [
            f"Overall operational status is {anomaly_summary.overall_status} with {anomaly_summary.critical_count} critical anomaly(s).",
            f"Net annualized exposure of ${fin_impact.net_exposure_usd:,.2f} (after ${fin_impact.overlap_adjustment_usd:,.2f} duplicate overlap adjustment).",
        ]
        if chains:
            risks.append(f"{len(chains)} cross-dashboard causal chain(s) amplify upstream friction downstream.")

        exec_summary = (
            f"Unified synthesis across {len(dashboards)} selected dashboard(s) ({', '.join(selected_ids)}) "
            f"spanning {len(affected_depts)} department(s) ({', '.join(all_depts)}): "
            f"detected {anomaly_summary.total_anomalies} anomalies ({anomaly_summary.critical_count} critical) "
            f"with Gross Exposure ${fin_impact.gross_exposure_usd:,.2f}, Overlap Adjustment ${fin_impact.overlap_adjustment_usd:,.2f}, "
            f"and Net Exposure ${fin_impact.net_exposure_usd:,.2f}."
        )

        selected_summary = [
            {
                "dashboard_id": d.dashboard_id,
                "dashboard_name": d.dashboard_name,
                "department": d.department,
                "available_stages": d.available_stages,
                "missing_stages": d.missing_stages,
            }
            for d in dashboards
        ]

        return UnifiedDecisionDossier(
            run_id=run_id,
            generated_at=datetime.now(timezone.utc).isoformat(),
            selected_dashboard_ids=selected_ids,
            selected_dashboards_summary=selected_summary,
            unified_executive_summary=exec_summary,
            unified_anomaly_summary=anomaly_summary,
            unified_driver_summary=driver_summary,
            upstream_findings=upstream_findings,
            intermediate_findings=intermediate_findings,
            downstream_findings=downstream_findings,
            cross_dashboard_chains=chains,
            shared_root_causes=driver_summary.shared_features,
            affected_departments=affected_depts,
            consolidated_financial_impact=fin_impact,
            unified_recommendations=unified_recs,
            scenarios=scenarios,
            overall_business_impact=exec_summary,
            overall_business_risks=risks,
            confidence_summary=conf,
            evidence_references=all_evids,
            caveats=_dedupe_preserve(caveats),
            stage_statuses={
                "step1_unified_anomaly_synthesis": "completed",
                "step2_unified_driver_synthesis": "completed",
                "step3_unified_causal_synthesis": "completed",
                "step4_unified_executive_synthesis": "completed",
            },
            missing_dashboard_reports=missing_reports,
        )

    def synthesize(
        self,
        selected_dashboard_ids: List[str],
        completed_results: Dict[str, Dict[str, Any]],
        dashboard_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
        run_id: Optional[str] = None,
    ) -> UnifiedDecisionDossier:
        """Main entrypoint: ANY selected dashboards -> 4 Unified Steps -> ONE UnifiedDecisionDossier."""
        rid = run_id or f"unified_{uuid.uuid4().hex[:10]}"
        collected = self.collect_existing_outputs(selected_dashboard_ids, completed_results, dashboard_metadata)
        s1 = self.synthesize_step1_anomalies(collected)
        s2 = self.synthesize_step2_drivers(collected)
        up, mid, down, chains, fin, s3_caveats = self.synthesize_step3_causal_flow(collected, s1, s2)
        return self.synthesize_step4_executive(rid, collected, s1, s2, up, mid, down, chains, fin, s3_caveats)


def run_unified_cross_dashboard_synthesis(
    selected_dashboard_ids: List[str],
    completed_results: Dict[str, Dict[str, Any]],
    dashboard_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
    causal_graph_cfg: Optional[Dict[str, Any]] = None,
    run_id: Optional[str] = None,
) -> UnifiedDecisionDossier:
    """Convenience function to run the Dynamic Unified Cross-Dashboard Synthesizer."""
    synth = DynamicUnifiedSynthesizer(causal_graph_cfg=causal_graph_cfg)
    return synth.synthesize(
        selected_dashboard_ids=selected_dashboard_ids,
        completed_results=completed_results,
        dashboard_metadata=dashboard_metadata,
        run_id=run_id,
    )
