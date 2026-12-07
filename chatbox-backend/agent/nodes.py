from __future__ import annotations

from tenancy import is_guest

from langchain_runner.rag_chain import get_llm_chain
from template_store import MIN_MATCH_SCORE, TEMPLATE_CHOICE_SCORE_GAP, get_template, search_templates_with_metadata

from .evaluator import evaluate_agent_output, _draft_body
from .state import WritingAgentState
from .store import load_session, load_session_history, persist_agent_state
from .memory import conversation_context
from .long_term_memory import load_memories, remember_accepted_request


def append_trace(state: WritingAgentState, node: str, **data) -> list[dict]:
    return [*(state.get("trace") or []), {"node": node, **data}]


def load_session_node(state: WritingAgentState) -> WritingAgentState:
    if is_guest():
        return {"trace": append_trace(state, "load_session", found=False, persistence="disabled")}
    session = load_session(state["session_id"])
    updates: WritingAgentState = {
        "trace": append_trace(
            state,
            "load_session",
            found=bool(session),
            session_id=state["session_id"],
        )
    }
    if session:
        updates["active_template_id"] = state.get("active_template_id") or session.get("active_template_id")
        updates["current_draft"] = state.get("current_draft") or session.get("current_draft") or ""
        updates["previous_draft"] = updates["current_draft"]
        updates["history"] = load_session_history(state["session_id"])
    memories = load_memories(state, session_exists=bool(session))
    updates.update(memories)
    updates["trace"] = append_trace({**state, **updates}, "load_memory", **memories["memory_status"])
    return updates


def planner_node(state: WritingAgentState) -> WritingAgentState:
    steps = state.get("steps", 0)
    max_steps = state.get("max_steps", 5)
    action = state.get("action")
    next_tool = "finish"

    if state.get("reply") or state.get("blocked_reason") or steps >= max_steps:
        next_tool = "finish"
    elif action == "new_task":
        next_tool = "generate_draft" if state.get("retrieved_templates") else "retrieve_template"
    elif action == "continue_editing":
        if state.get("active_template_id") and not state.get("active_template"):
            next_tool = "load_active_template"
        else:
            next_tool = "revise_draft"
    elif action == "wild":
        next_tool = "generate_wild"

    return {
        "next_tool": next_tool,
        "trace": append_trace(
            state,
            "planner",
            decision=next_tool,
            step=steps,
            max_steps=max_steps,
        ),
    }


def route_next_tool(state: WritingAgentState) -> str:
    return state.get("next_tool") or "finish"


def retrieve_template_node(state: WritingAgentState) -> WritingAgentState:
    selected_id = state.get("selected_template_id")
    if selected_id:
        template = get_template(selected_id)
        if not template or not template.get("enabled", True):
            return {"blocked_reason": "selected_template_unavailable", "reply": "",
                    "template_meta": {"used_template": False, "reason": "The selected template is unavailable."},
                    "trace": append_trace(state, "retrieve_template", status="selected_template_unavailable")}
        results = [{"template": template, "distance": 0.0, "vector_distance": None,
                    "bm25_score": 0.0, "final_score": 1.0, "matched_terms": [],
                    "retrieval_source": "manual"}]
    else:
        results = search_templates_with_metadata(state.get("intent", ""), limit=3)
    trace_data = [
        {
            "template_id": result["template"].get("id"),
            "title": result["template"].get("title"),
            "distance": result["distance"],
            "vector_distance": result["vector_distance"],
            "bm25_score": result["bm25_score"],
            "final_score": result["final_score"],
            "retrieval_source": result.get("retrieval_source"),
            "matched_terms": result["matched_terms"],
        }
        for result in results
    ]
    updates: WritingAgentState = {
        "retrieved_templates": results,
        "trace": append_trace(state, "retrieve_template", results=trace_data),
    }
    if results:
        updates["active_template"] = results[0]["template"]
        updates["active_template_id"] = results[0]["template"].get("id")
    return updates


def generate_draft_node(state: WritingAgentState) -> WritingAgentState:
    retrieved = state.get("retrieved_templates") or []
    if not retrieved:
        return {
            "reply": "",
            "blocked_reason": "no_template_match",
            "template_meta": {
                "used_template": False,
                "requires_template": True,
                "reason": "No templates were returned by retrieval.",
            },
            "trace": append_trace(state, "generate_draft", status="no_template"),
        }

    top = retrieved[0]
    if top.get("retrieval_source") != "manual" and float(top.get("final_score") or 0.0) < MIN_MATCH_SCORE:
        return {
            "reply": "",
            "blocked_reason": "no_template_match",
            "active_template": None,
            "active_template_id": None,
            "template_meta": {
                "used_template": False,
                "requires_template": True,
                "match_score": top.get("final_score"),
                "min_match_score": MIN_MATCH_SCORE,
                "selected_template": top["template"].get("title", ""),
                "selected_template_id": top["template"].get("id", ""),
                "reason": (
                    f"Best template match score was below the minimum threshold "
                    f"of {MIN_MATCH_SCORE:.2f}."
                ),
            },
            "trace": append_trace(
                state,
                "generate_draft",
                status="below_match_threshold",
                selected_template_id=top["template"].get("id"),
                match_score=top.get("final_score"),
                min_match_score=MIN_MATCH_SCORE,
            ),
        }

    if top.get("retrieval_source") != "manual":
        choices = [result for result in retrieved
                   if result["final_score"] >= MIN_MATCH_SCORE
                   and result["template"].get("source") == top["template"].get("source")
                   and top["final_score"] - result["final_score"] <= TEMPLATE_CHOICE_SCORE_GAP + 1e-9]
        if len(choices) > 1:
            return {"reply": "", "blocked_reason": "template_choice_required",
                    "active_template": None, "active_template_id": None,
                    "template_meta": {"used_template": False, "requires_selection": True,
                        "reason": "Several templates match your request. Choose one to start writing.",
                        "candidates": [{"id": result["template"]["id"], "title": result["template"]["title"],
                            "source": result["template"].get("source", "private"), "score": result["final_score"]}
                            for result in choices]},
                    "trace": append_trace(state, "generate_draft", status="template_choice_required")}
    # The selected template is the sole structural reference for this draft.
    context = top["template"].get("content", "")
    result = get_llm_chain().run(
        {
            "intent": state.get("intent", ""),
            "history": conversation_context(state),
            "style": state.get("style") or "Formal",
            "language": state.get("language") or "English",
            "context": context,
            "previous": "",
            "action": "new_task",
            "evaluation_feedback": "",
        }
    )
    template = top["template"]
    return {
        "reply": result.strip(),
        "template_meta": {
            "used_template": True,
            "selected_template": template.get("title", ""),
            "selected_template_id": template.get("id", ""),
            "match_score": None if top.get("retrieval_source") == "manual" else top["final_score"],
            "match_distance": top["distance"],
            "vector_distance": top["vector_distance"],
            "bm25_score": top["bm25_score"],
            "final_score": None if top.get("retrieval_source") == "manual" else top["final_score"],
            "min_match_score": MIN_MATCH_SCORE,
            "retrieval_source": top.get("retrieval_source"),
            "matched_terms": top["matched_terms"],
            "reason": (
                "Selected explicitly by the user." if top.get("retrieval_source") == "manual" else
                "Selected by hybrid retrieval from merged pgvector semantic and BM25 keyword candidates."
            ),
        },
        "trace": append_trace(
            state,
            "generate_draft",
            status="ok",
            selected_template_id=template.get("id"),
            retrieval_source=top.get("retrieval_source"),
        ),
    }


def load_active_template_node(state: WritingAgentState) -> WritingAgentState:
    active_template_id = state.get("active_template_id")
    active_template = get_template(active_template_id) if active_template_id else None
    return {
        "active_template": active_template,
        "trace": append_trace(
            state,
            "load_active_template",
            found=bool(active_template),
            template_id=active_template_id,
        ),
    }


def revise_draft_node(state: WritingAgentState) -> WritingAgentState:
    current_draft = state.get("current_draft") or state.get("previous_draft") or ""
    if not current_draft.strip():
        return {
            "reply": "please generate a draft before continuing editing",
            "template_meta": {
                "used_template": False,
                "reason": "Continue Editing requires an existing draft.",
            },
            "trace": append_trace(state, "revise_draft", status="missing_current_draft"),
        }

    active_template = state.get("active_template")
    result = get_llm_chain().run(
        {
            "intent": state.get("intent", ""),
            "history": conversation_context(state),
            "style": state.get("style") or "Formal",
            "language": state.get("language") or "English",
            "context": active_template.get("content", "") if active_template else "",
            "previous": _draft_body(current_draft),
            "action": "continue_editing",
            "evaluation_feedback": "",
        }
    )
    return {
        "reply": result.strip(),
        "template_meta": {
            "used_template": bool(active_template),
            "selected_template": active_template.get("title", "") if active_template else "",
            "selected_template_id": active_template.get("id", "") if active_template else "",
            "reason": (
                "Continued editing the current draft using the active template."
                if active_template
                else "Continued editing the current draft without reselecting a template."
            ),
        },
        "trace": append_trace(
            state,
            "revise_draft",
            status="ok",
            used_active_template=bool(active_template),
        ),
    }


def generate_wild_node(state: WritingAgentState) -> WritingAgentState:
    result = get_llm_chain().run(
        {
            "intent": state.get("intent", ""),
            "history": conversation_context(state),
            "style": state.get("style") or "Formal",
            "language": state.get("language") or "English",
            "context": "",
            "previous": "",
            "action": "wild",
            "evaluation_feedback": "",
        }
    )
    return {
        "reply": result.strip(),
        "template_meta": {
            "used_template": False,
            "reason": "Generated without template retrieval because the user selected wild mode.",
        },
        "active_template_id": None,
        "trace": append_trace(state, "generate_wild", status="ok"),
    }


def observe_node(state: WritingAgentState) -> WritingAgentState:
    last_tool = state.get("next_tool")
    observations = [
        *(state.get("observations") or []),
        {
            "tool": last_tool,
            "has_reply": bool(state.get("reply")),
            "has_template": bool(state.get("active_template_id")),
        },
    ]
    return {
        "steps": state.get("steps", 0) + 1,
        "last_tool": last_tool,
        "observations": observations,
        "trace": append_trace(
            state,
            "observe",
            tool=last_tool,
            has_reply=bool(state.get("reply")),
        ),
    }


def finalize_node(state: WritingAgentState) -> WritingAgentState:
    if state.get("blocked_reason"):
        return {
            "trace": append_trace(
                state,
                "finalize",
                status=f"blocked_{state['blocked_reason']}",
                steps=state.get("steps", 0),
            )
        }

    if state.get("reply"):
        return {
            "trace": append_trace(
                state,
                "finalize",
                status="ok",
                steps=state.get("steps", 0),
            )
        }

    return {
        "reply": "I could not complete the request within the agent step limit.",
        "template_meta": {
            "used_template": False,
            "reason": "Agent stopped before producing a final draft.",
        },
        "trace": append_trace(
            state,
            "finalize",
            status="step_limit_or_no_reply",
            steps=state.get("steps", 0),
        ),
    }


def evaluator_node(state: WritingAgentState) -> WritingAgentState:
    if state.get("blocked_reason"):
        evaluation = {
            "passed": False,
            "checks": {
                "preserves_original_structure": True,
                "completed_user_request": False,
                "used_correct_template": False,
                "contains_changes": False,
                "no_unrelated_fabrication": True,
            },
            "issues": [
                "completed_user_request",
                "used_correct_template",
                "contains_changes",
            ],
            "reason": (state.get("template_meta") or {}).get("reason", "Template selection is required before generation."),
            "source": "template_gate",
        }
        return {
            "evaluation": evaluation,
            "evaluation_feedback": "",
            "trace": append_trace(
                state,
                "evaluator",
                status=f"blocked_{state['blocked_reason']}",
                failed_checks=evaluation["issues"],
                source=evaluation["source"],
            ),
        }

    evaluation = evaluate_agent_output(state)
    feedback = ""
    if not evaluation["passed"]:
        feedback = (
            "Evaluator failed these checks: "
            + ", ".join(evaluation["issues"])
            + ". "
            + evaluation.get("reason", "")
        )
    return {
        "evaluation": evaluation,
        "evaluation_feedback": feedback,
        "trace": append_trace(
            state,
            "evaluator",
            status="passed" if evaluation["passed"] else "failed",
            failed_checks=evaluation["issues"],
            source=evaluation.get("source"),
        ),
    }


def route_after_evaluation(state: WritingAgentState) -> str:
    evaluation = state.get("evaluation") or {}
    if (
        not evaluation.get("passed", False)
        and state.get("reply")
        and state.get("retry_count", 0) < state.get("max_retries", 1)
    ):
        return "revise_with_feedback"
    return "persist_state"


def revise_with_feedback_node(state: WritingAgentState) -> WritingAgentState:
    feedback = state.get("evaluation_feedback") or "Fix the evaluator failures."
    active_template = state.get("active_template")
    context = active_template.get("content", "") if active_template else ""
    result = get_llm_chain().run(
        {
            "intent": state.get("intent", ""),
            "action": state.get("action") or "new_task",
            "evaluation_feedback": feedback,
            "history": conversation_context(state),
            "style": state.get("style") or "Formal",
            "language": state.get("language") or "English",
            "context": context,
            "previous": _draft_body(state.get("reply") or ""),
        }
    )
    return {
        "reply": result.strip(),
        "retry_count": state.get("retry_count", 0) + 1,
        "trace": append_trace(
            state,
            "revise_with_feedback",
            status="ok",
            feedback=feedback,
        ),
    }


def persist_state_node(state: WritingAgentState) -> WritingAgentState:
    saved = persist_agent_state(state)
    memory_update = {"status": "disabled"} if is_guest() else remember_accepted_request({**state, **saved})
    return {
        **saved,
        "trace": append_trace(
            state,
            "persist_state",
            status="disabled" if is_guest() else "ok",
            session_id=state.get("session_id"),
            memory_update=memory_update,
        )
    }
