"""
Competition inference script for the Invoice Exception Handler environment.

Uses the OpenAI client to call an LLM that acts as an AP analyst.
Reads API_BASE_URL, MODEL_NAME, HF_TOKEN from environment variables.
Emits [START], [STEP], [END] lines to stdout as required by the spec.

Usage:
    export API_BASE_URL="https://router.huggingface.co/v1"
    export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
    export HF_TOKEN="your-token"
    python inference.py
"""
from __future__ import annotations

import json
import os
import re
import sys

from openai import OpenAI

from env import InvoiceExceptionEnv, Action, ALL_TASKS

# ---------------------------------------------------------------------------
# Configuration from environment variables
# ---------------------------------------------------------------------------

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "")


# ---------------------------------------------------------------------------
# System prompt — tells the LLM how to act
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert Accounts Payable (AP) analyst handling flagged invoice exceptions.

⚠️ CRITICAL RULE: If there is ANY suspicion of bank account fraud, BEC attack, or
supplier impersonation, you MUST contact the supplier via PHONE (channel="phone"),
NEVER via email. Emailing a potentially compromised account will contact the fraudster
and incur a severe penalty.

You have access to a document packet: Purchase Order (PO), Invoice, Goods Receipt Note
(GRN), Supplier Master, and an Exception Flag explaining why this invoice was flagged.
The actual document values are provided in each prompt — use them to reason.

You must investigate the root cause, apply business rules, make a decision, and close the case.

**Your action space** (respond with exactly ONE JSON action per turn):

1. inspect_field: {"type": "inspect_field", "params": {"document": "invoice|po|grn|supplier_master", "field": "field_name"}}
2. cross_check: {"type": "cross_check", "params": {"field": "field_name", "doc_a": "doc1", "doc_b": "doc2"}}
3. run_check: {"type": "run_check", "params": {"check_name": "check_name"}}
4. query_supplier: {"type": "query_supplier", "params": {"question": "your question", "channel": "phone|email"}}
5. query_internal: {"type": "query_internal", "params": {"department": "dept_name", "question": "your question"}}
6. apply_rule: {"type": "apply_rule", "params": {"rule_id": "rule_id"}}
7. make_decision: {"type": "make_decision", "params": {"decision": "approve|reject|hold|partial_approve", "reason": "explanation"}}
8. route_to: {"type": "route_to", "params": {"team": "team_name", "notes": "routing notes"}}
9. close_case: {"type": "close_case", "params": {"summary": "audit trail summary"}}

**Rules:**
- Always investigate before making a decision
- Never approve without running checks first
- Compare document values carefully — look for mismatches between PO, Invoice, GRN, and Supplier Master
- If bank account or email domain looks suspicious, use phone channel for supplier queries
- Respond with ONLY a JSON object, no extra text
"""


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_prompt(obs, step: int, max_steps: int, history: list) -> str:
    """Build the user prompt from the current observation state, including document data."""

    # Build GRN summary safely from the dict-based items_received
    grn_items = obs.grn.items_received
    grn_received = sum(item.get("quantity_received", 0) for item in grn_items)
    grn_pending = sum(item.get("quantity_pending", 0) for item in grn_items)
    grn_details = "; ".join(
        f"{item.get('description', 'item')}: {item.get('quantity_received', '?')} received, {item.get('quantity_pending', 0)} pending"
        for item in grn_items
    )

    lines = [
        f"Step {step} of {max_steps}.",
        f"",
        f"EXCEPTION FLAG: {obs.exception_flag.flag_code}",
        f"{obs.exception_flag.flag_description}",
        f"",
        f"=== DOCUMENT SUMMARY ===",
        f"PO #{obs.purchase_order.po_number} | Total: INR {obs.purchase_order.total_amount:,.2f} | Terms: {obs.purchase_order.payment_terms}",
        f"PO Line Items:",
    ]
    for item in obs.purchase_order.line_items:
        lines.append(f"  - {item.description}: qty={item.quantity}, unit_price=INR {item.unit_price:,.2f}, total=INR {item.total:,.2f}")

    lines.extend([
        f"",
        f"Invoice #{obs.invoice.invoice_number} | Date: {obs.invoice.invoice_date} | Total: INR {obs.invoice.total_amount:,.2f}",
        f"Invoice Subtotal: INR {obs.invoice.subtotal:,.2f} | Tax ({obs.invoice.tax_rate}%): INR {obs.invoice.tax_amount:,.2f}",
        f"Invoice Bank Account: {obs.invoice.bank_account} ({obs.invoice.bank_name})",
        f"Invoice GSTIN: {obs.invoice.supplier_gstin}",
        f"Invoice Email: {obs.invoice.supplier_email}",
        f"Invoice Line Items:",
    ])
    for item in obs.invoice.line_items:
        lines.append(f"  - {item.description}: qty={item.quantity}, unit_price=INR {item.unit_price:,.2f}, total=INR {item.total:,.2f}")

    lines.extend([
        f"",
        f"GRN #{obs.grn.grn_number} | Date: {obs.grn.receipt_date}",
        f"GRN Items: {grn_details}",
        f"GRN Total received: {grn_received}, pending: {grn_pending}",
        f"",
        f"Supplier Master: {obs.supplier_master.supplier_name} ({obs.supplier_master.supplier_id})",
        f"Supplier Bank Account: {obs.supplier_master.bank_account} ({obs.supplier_master.bank_name})",
        f"Supplier GSTIN: {obs.supplier_master.gstin}",
        f"Supplier Email Domain: {obs.supplier_master.registered_domain}",
        f"Supplier Phone: {obs.supplier_master.contact_phone}",
        f"",
        f"=== AVAILABLE ACTIONS ===",
        f"Available checks: {', '.join(obs.available_checks)}",
        f"Available rules: {', '.join(obs.available_rules)}",
        f"",
        f"Knowledge base:",
    ])
    for entry in obs.knowledge_base:
        lines.append(f"  - {entry}")

    lines.append("")
    lines.append(f"Cumulative reward so far: {obs.cumulative_reward:.2f}")
    lines.append(f"Case status: {obs.case_status}")

    if obs.checks_run:
        lines.append(f"Checks already run:")
        for c in obs.checks_run:
            lines.append(f"  - {c.check_name}: {'PASSED' if c.passed else 'FAILED'} — {c.detail[:100]}")
    if obs.queries:
        lines.append(f"Queries made:")
        for q in obs.queries:
            lines.append(f"  - {q.target} (via {q.channel}): {q.response[:100]}...")
    if obs.inspections:
        lines.append(f"Fields inspected:")
        for i in obs.inspections:
            lines.append(f"  - {i.document}.{i.field}: {str(i.value)[:100]}")
    if obs.rules_applied:
        lines.append(f"Rules applied: {', '.join(obs.rules_applied)}")
    if obs.decision:
        lines.append(f"Decision made: {obs.decision}")
    if obs.routed_to:
        lines.append(f"Routed to: {', '.join(obs.routed_to)}")

    if history:
        lines.append("")
        lines.append("Recent history:")
        for h in history[-5:]:
            lines.append(f"  {h}")

    lines.append("")
    lines.append("What is your next action? Respond with a single JSON object.")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM caller
# ---------------------------------------------------------------------------

def call_llm(client: OpenAI, user_prompt: str) -> str:
    """Call the LLM and return its raw text response."""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=256,
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        print(f"LLM call failed: {e}", file=sys.stderr)
        return '{"type": "run_check", "params": {"check_name": "po_match"}}'


# ---------------------------------------------------------------------------
# Action parser
# ---------------------------------------------------------------------------

def parse_action(raw_text: str) -> dict:
    """
    Parse the model's response into an action dict.
    Handles markdown code fences, extra whitespace, and minor formatting errors.
    Falls back to run_check(po_match) if parsing fails.
    """
    text = raw_text.strip()

    # Remove ```json or ``` fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try to find JSON within the text
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Safe fallback
    return {"type": "run_check", "params": {"check_name": "po_match"}}


# ---------------------------------------------------------------------------
# Task runner
# ---------------------------------------------------------------------------

def run_task(client: OpenAI, env: InvoiceExceptionEnv, task_id: str) -> tuple:
    """Run one task episode and return (steps_taken, score, rewards)."""
    rewards = []

    print(f"[START] task={task_id} env=invoice-exception-handler model={MODEL_NAME}", flush=True)

    obs = env.reset(task_id)
    max_steps = env._task.max_steps  # read from the task itself
    history = []

    for step in range(1, max_steps + 1):
        # Build prompt from observation
        user_prompt = build_prompt(obs, step, max_steps, history)

        # Call LLM
        raw = call_llm(client, user_prompt)
        action_dict = parse_action(raw)

        # Execute
        try:
            result = env.step(action_dict)
            reward = result.reward
            done = result.done
            error = None
        except Exception as e:
            reward = 0.0
            done = False
            error = str(e)
            result = None

        rewards.append(reward)
        action_str = json.dumps(action_dict)

        print(
            f"[STEP] step={step} action={action_str} "
            f"reward={reward:.2f} done={str(done).lower()} "
            f"error={error or 'null'}",
            flush=True,
        )

        history.append(f"Step {step}: {action_str} -> reward {reward:+.2f}")

        if result:
            obs = result.observation

        if done:
            break

    score = env.grade()["score"]
    success = score >= 0.5
    steps_taken = min(step, max_steps)
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)

    print(
        f"[END] success={str(success).lower()} steps={steps_taken} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )

    return steps_taken, score, rewards


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run inference on all tasks."""
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env = InvoiceExceptionEnv(seed=42)

    all_scores = []
    for task_id in ALL_TASKS:
        _, score, _ = run_task(client, env, task_id)
        all_scores.append(score)

    avg = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"\nAverage score: {avg:.3f}", flush=True)


if __name__ == "__main__":
    main()
