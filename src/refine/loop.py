"""Critic-Refine-Loop: Orchestrierung von Aktor und 3-Ebenen-Kritiker.

Kostenkaskade: Tool-Kritiker (lokal) und Faithfulness-Gate (lokal) laufen immer;
der LLM-Regel-Kritiker nur, wenn konfiguriert. Konvergenz = alle Ebenen grün
oder max_rounds erreicht.

Paper reference: Diagnose (steps 4-5), section "The critic-refine loop";
Supplementary "Duel protocol".
"""
from __future__ import annotations

from src.critics import (tool_critic, faithfulness_gate, rule_critic,
                         coverage_critic, lexical_critic)
from src.refine import actor


def run_item(source: str,
             actor_model: str = actor.DEFAULT_ACTOR,
             max_rounds: int = 3,
             use_tool_critic: bool = True,
             use_rule_critic: bool = True,
             use_faithfulness: bool = True,
             use_coverage_critic: bool = False,
             use_lexical_critic: bool = False,
             use_hallucination_findings: bool = False,
             feedback_cap: int | None = None,
             revise_model: str | None = None,
             minimal_edit: bool = False,
             seed_draft: str | None = None) -> dict:
    """Führt den vollen Loop für einen Quelltext aus.

    seed_draft: vorhandener Erstentwurf (z.B. aus der Zero-Shot-Bedingung) —
    dann misst das nachgelagerte Duell den reinen Revisions-Mehrwert statt
    Generierungs-Varianz.
    """
    trajectory = []
    draft = seed_draft or actor.generate(source, model=actor_model)
    if not draft:
        return {"final": None, "rounds": 0, "trajectory": [], "error": "generation_failed"}

    for round_no in range(max_rounds + 1):
        # getrennt sammeln, damit bei feedback_cap nach Prioritaet gedeckelt
        # werden kann: Halluzination > Coverage > Tool > Lexik > Regeln.
        # Ohne cap (Altbedingungen) bleibt die bisherige Reihenfolge/Anzahl.
        fb_parts: dict[str, list[str]] = {k: [] for k in
                                          ("gate", "coverage", "tool", "lexical", "rule")}
        record = {"round": round_no, "draft": draft}

        if use_tool_critic:
            tc = tool_critic.critique(draft)
            record["tool_critic"] = tc
            fb_parts["tool"].extend(tc["violations"])

        if use_lexical_critic:
            lc = lexical_critic.critique(draft, source=source)
            record["lexical"] = lc
            fb_parts["lexical"].extend(lc["violations"])

        if use_faithfulness:
            fg = faithfulness_gate.critique(
                source, draft, per_sentence=use_hallucination_findings)
            record["faithfulness"] = fg
            fb_parts["gate"].extend(fg["violations"])

        if use_coverage_critic:
            cc = coverage_critic.critique(source, draft)
            record["coverage"] = cc
            fb_parts["coverage"].extend(cc["violations"])

        if use_rule_critic:
            rc = rule_critic.critique(source, draft)
            record["rule_critic"] = rc
            for v in rc["violations"]:
                fb_parts["rule"].append(
                    f"Regel {v.get('rule', '?')} verletzt bei „{v.get('quote', '')[:80]}“ "
                    f"— {v.get('fix', '')}"
                )
            for ci in rc["content_issues"]:
                fb_parts["rule"].append(f"Inhalt {ci.get('type', '?')}: {ci.get('detail', '')}")

        if feedback_cap:
            prio = ["gate", "coverage", "tool", "lexical", "rule"]
            feedback = [f for k in prio for f in fb_parts[k]][:feedback_cap]
        else:
            feedback = [f for k in ("tool", "lexical", "gate", "coverage", "rule")
                        for f in fb_parts[k]]

        record["feedback"] = feedback
        # ungedeckelte Gesamtzahl fuer die Best-of-Trajectory-Auswahl
        record["n_findings_total"] = sum(len(v) for v in fb_parts.values())
        trajectory.append(record)

        if not feedback or round_no == max_rounds:
            break

        revised = actor.revise(source, draft, feedback,
                               model=revise_model or actor_model,
                               minimal_edit=minimal_edit)
        if not revised:
            break
        draft = revised

    # Best-of-Trajectory: Faithfulness degradiert empirisch über Runden —
    # der letzte Draft ist nicht automatisch der beste. Auswahl: wenigste
    # Feedback-Punkte; bei Gleichstand höhere Faithfulness, dann frühere Runde.
    def _rank(rec):
        faith = rec.get("faithfulness", {}).get("metrics", {}).get("faithfulness", 0.0)
        n = rec.get("n_findings_total", len(rec["feedback"]))
        return (n, -faith, rec["round"])

    best = min(trajectory, key=_rank) if trajectory else None

    return {
        "final": best["draft"] if best else draft,
        "final_round": best["round"] if best else None,
        "first_draft": trajectory[0]["draft"] if trajectory else None,
        "rounds": len(trajectory) - 1,
        "converged": bool(trajectory) and not trajectory[-1]["feedback"],
        "trajectory": trajectory,
    }
