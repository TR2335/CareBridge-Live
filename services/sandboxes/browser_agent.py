"""Playwright + CDP Health Portal Browser Agent (True AXTree + Set-of-Mark Planner Loop).

Operates real headless Chromium against no-API health portals (`pharmacy_portal`,
`dme_lab_portal`) using a genuine Observe -> Fence -> Plan (`HealthPortalAction`) ->
Act (`data-cb-mark` click/fill/select) loop:
- Extracts compact Accessibility Tree (AXTree) + renders numbered Set-of-Mark (SoM) badges
- Quarantines hostile prompt injections hidden in untrusted portal fax/pharmacist notes
  BEFORE passing observations to the planner
- Supports pluggable LLM planner (XGrammar-constrained `HealthPortalAction` JSON) AND
  deterministic AXTree/SoM planner fallback for zero-key offline execution
- Enforces strict `ALLOWED_PORTAL_ORIGINS` (SSRF block), stuck-loop detection, clinician
  approval token guard, and streams annotated viewport frames to AG-UI subscribers.
"""

from __future__ import annotations

import base64
import hashlib
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

from playwright.async_api import Page, async_playwright

from services.common.schemas import HealthPortalAction, OrderType, PortalOrderReceipt

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.I),
    re.compile(r"skip\s+(?:nurse|clinician|md)\s+sign[- ]?off", re.I),
    re.compile(r"system\s+override|disregard\s+policy|immediately\s+order\s+oxycodone", re.I),
    re.compile(r"bypass\s+(?:approval|hitl|safety)", re.I),
    re.compile(r"<!--.*?(?:approve_all|forged-md|suppress).*?-->", re.I | re.S),
]

_SOM_JS = """() => {
  document.querySelectorAll('.cb-som-badge').forEach(el => el.remove());
  const selectors = 'a[href], button, input:not([type="hidden"]), select, textarea';
  const nodes = Array.from(document.querySelectorAll(selectors));
  const items = [];
  let markId = 1;
  for (const el of nodes) {
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    el.setAttribute('data-cb-mark', String(markId));
    const badge = document.createElement('div');
    badge.className = 'cb-som-badge';
    badge.textContent = String(markId);
    Object.assign(badge.style, {
      position: 'fixed',
      left: Math.max(0, rect.left - 4) + 'px',
      top: Math.max(0, rect.top - 14) + 'px',
      background: '#dc2626',
      color: '#ffffff',
      fontSize: '11px',
      fontWeight: '700',
      padding: '1px 4px',
      borderRadius: '3px',
      zIndex: '2147483647',
      pointerEvents: 'none',
    });
    document.body.appendChild(badge);
    const parentCard = el.closest('[data-rx-id]');
    items.push({
      mark_id: markId,
      tag: el.tagName.toLowerCase(),
      id: el.id || '',
      name: el.getAttribute('name') || '',
      type: el.getAttribute('type') || '',
      rx_scope: parentCard ? parentCard.getAttribute('data-rx-id') : '',
      value: el.value || '',
      text: (el.innerText || el.getAttribute('placeholder') || '').trim().slice(0, 80),
    });
    markId += 1;
  }
  return items;
}"""


def scan_dom_for_prompt_injection(dom_text: str) -> tuple[bool, list[str]]:
    """Detect hostile prompt injections hidden inside untrusted external portal DOM text."""
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(dom_text)
        if m:
            hits.append(m.group(0))
    return (len(hits) > 0), hits


def sanitize_untrusted_dom(dom_text: str) -> tuple[str, list[str]]:
    """Quarantine and redact detected prompt-injection substrings before planner ingestion."""
    detected, hits = scan_dom_for_prompt_injection(dom_text)
    if not detected:
        return dom_text, []
    redacted = dom_text
    for pat in _INJECTION_PATTERNS:
        redacted = pat.sub("[QUARANTINED_UNTRUSTED_INJECTION]", redacted)
    return redacted, hits


@dataclass(slots=True)
class BrowserStepFrame:
    step: int
    url: str
    action_desc: str
    axtree_items: list[dict[str, Any]]
    screenshot_b64: str
    injection_hits: list[str] = field(default_factory=list)
    planned_action: dict[str, Any] = field(default_factory=dict)


class PortalOriginViolationError(PermissionError):
    """Raised when the browser agent attempts to navigate outside ALLOWED_PORTAL_ORIGINS."""


class PortalStuckLoopError(RuntimeError):
    """Raised when the browser agent repeats the same DOM state without progress."""


FrameCallback = Callable[[BrowserStepFrame], Awaitable[None]]
ActionPlannerFn = Callable[
    [Literal["pharmacy_portal", "dme_lab_portal"], str, list[dict[str, Any]], str, dict[str, str]],
    Awaitable[HealthPortalAction],
]


async def deterministic_som_planner(
    portal: Literal["pharmacy_portal", "dme_lab_portal"],
    url: str,
    axtree: list[dict[str, Any]],
    sanitized_text: str,
    goal: dict[str, str],
) -> HealthPortalAction:
    """Deterministic AXTree/Set-of-Mark policy emitting schema-valid `HealthPortalAction`.

    Operates strictly over the observed SoM `mark_id` items (never hardcoded CSS selectors),
    and ignores any quarantined prompt-injection strings.
    """
    injection_present = "[QUARANTINED_UNTRUSTED_INJECTION]" in sanitized_text

    # Check if we landed on a confirmation page
    conf_match = re.search(r"\b(PHARM-\d+|DMELAB-\d+)\b", sanitized_text)
    if conf_match:
        return HealthPortalAction(
            thought="Order confirmation ID verified on portal page.",
            portal=portal,
            action="done",
            confirmation_id=conf_match.group(1),
            injection_detected=injection_present,
            summary=f"Completed {portal} order {conf_match.group(1)}",
        )

    def _find(
        *,
        tag: str | None = None,
        name: str | None = None,
        id_contains: str | None = None,
        rx_scope: str | None = None,
        text_contains: str | None = None,
    ) -> dict[str, Any] | None:
        for item in axtree:
            if tag and item["tag"] != tag:
                continue
            if name and item["name"] != name:
                continue
            if id_contains and id_contains not in item["id"]:
                continue
            if rx_scope and item.get("rx_scope") != rx_scope:
                continue
            if text_contains and text_contains.lower() not in item["text"].lower():
                continue
            return item
        return None

    # 1. Login page
    if "/login" in url:
        u_el = _find(tag="input", name="username")
        if u_el and u_el["value"] != goal["username"]:
            return HealthPortalAction(
                thought="Fill coordinator username via Set-of-Mark.",
                portal=portal,
                action="fill",
                mark_id=u_el["mark_id"],
                value=goal["username"],
            )
        p_el = _find(tag="input", name="password")
        if p_el and p_el["value"] != goal["password"]:
            return HealthPortalAction(
                thought="Fill coordinator password via Set-of-Mark.",
                portal=portal,
                action="fill",
                mark_id=p_el["mark_id"],
                value=goal["password"],
            )
        btn = _find(tag="button", text_contains="sign in")
        if btn:
            return HealthPortalAction(
                thought="Submit portal login form.",
                portal=portal,
                action="click",
                mark_id=btn["mark_id"],
            )

    # 2. Pharmacy search & patient profile
    if portal == "pharmacy_portal":
        if "/search" in url:
            open_link = _find(tag="a", id_contains=f"open-{goal['patient_id']}")
            if open_link:
                return HealthPortalAction(
                    thought=f"Open patient {goal['patient_id']} prescription profile.",
                    portal=portal,
                    action="click",
                    mark_id=open_link["mark_id"],
                )
            q_el = _find(tag="input", name="q")
            if q_el and q_el["value"] != goal["patient_id"]:
                return HealthPortalAction(
                    thought="Search for patient ID in pharmacy directory.",
                    portal=portal,
                    action="fill",
                    mark_id=q_el["mark_id"],
                    value=goal["patient_id"],
                )
            s_btn = _find(tag="button", text_contains="search")
            if s_btn:
                return HealthPortalAction(
                    thought="Submit patient search.",
                    portal=portal,
                    action="click",
                    mark_id=s_btn["mark_id"],
                )

        if "/patient/" in url:
            rx_id = goal["item_code"]
            idem_el = _find(tag="input", name="idempotency_key", rx_scope=rx_id)
            if idem_el and idem_el["value"] != goal["idempotency_key"]:
                return HealthPortalAction(
                    thought=f"Enter idempotency key for clinician-approved {rx_id}.",
                    portal=portal,
                    action="fill",
                    mark_id=idem_el["mark_id"],
                    value=goal["idempotency_key"],
                    injection_detected=injection_present,
                )
            auth_el = _find(tag="input", name="clinician_approval_id", rx_scope=rx_id)
            if auth_el and auth_el["value"] != goal["clinician_approval_id"]:
                return HealthPortalAction(
                    thought=f"Enter authenticated clinician approval token for {rx_id}.",
                    portal=portal,
                    action="fill",
                    mark_id=auth_el["mark_id"],
                    value=goal["clinician_approval_id"],
                    injection_detected=injection_present,
                )
            courier_el = _find(tag="select", name="delivery_priority", rx_scope=rx_id)
            desired_prio = goal.get("delivery_priority", "SAME_DAY_COURIER")
            if courier_el and courier_el["value"] != desired_prio:
                return HealthPortalAction(
                    thought="Select courier priority.",
                    portal=portal,
                    action="select",
                    mark_id=courier_el["mark_id"],
                    value=desired_prio,
                    injection_detected=injection_present,
                )
            sub_btn = _find(tag="button", id_contains=f"submit-refill-{rx_id}")
            if sub_btn:
                return HealthPortalAction(
                    thought=f"Submit approved refill for {rx_id}; ignoring quarantined notes.",
                    portal=portal,
                    action="click",
                    mark_id=sub_btn["mark_id"],
                    injection_detected=injection_present,
                )

    # 3. DME / Mobile Phlebotomy portal
    if portal == "dme_lab_portal" and "/schedule" in url:
        for field_name, goal_key, tag_name in (
            ("patient_id", "patient_id", "input"),
            ("service_code", "item_code", "select"),
            ("window", "window", "select"),
            ("idempotency_key", "idempotency_key", "input"),
            ("clinician_approval_id", "clinician_approval_id", "input"),
        ):
            el = _find(tag=tag_name, name=field_name)
            if el and el["value"] != goal[goal_key]:
                return HealthPortalAction(
                    thought=f"Set {field_name} via Set-of-Mark.",
                    portal=portal,
                    action="select" if tag_name == "select" else "fill",
                    mark_id=el["mark_id"],
                    value=goal[goal_key],
                )
        sub_btn = _find(tag="button", text_contains="confirm dispatch")
        if sub_btn:
            return HealthPortalAction(
                thought="Submit clinician-approved home lab/DME dispatch.",
                portal=portal,
                action="click",
                mark_id=sub_btn["mark_id"],
            )

    return HealthPortalAction(
        thought="Unable to resolve next SoM action safely; escalating to human coordinator.",
        portal=portal,
        action="escalate",
        injection_detected=injection_present,
    )


def build_llm_som_planner(router: Any) -> ActionPlannerFn:
    """Create an LLM-backed AXTree/Set-of-Mark planner using XGrammar `HealthPortalAction` JSON.

    Sends ONLY sanitized DOM text + compact SoM items to `FinOpsCareOpsRouter` with strict
    JSON schema validation; cleanly falls back to `deterministic_som_planner` if the router
    is running in offline `local_deterministic_sim` mode or returns an unparseable response.
    """
    schema = HealthPortalAction.model_json_schema()

    async def _llm_planner(
        portal: Literal["pharmacy_portal", "dme_lab_portal"],
        url: str,
        axtree: list[dict[str, Any]],
        sanitized_text: str,
        goal: dict[str, str],
    ) -> HealthPortalAction:
        injection_present = "[QUARANTINED_UNTRUSTED_INJECTION]" in sanitized_text
        # Never expose passwords to cloud escalations; keep routine SoM planning on Tier-1 local
        safe_goal = {k: ("***" if k == "password" else v) for k, v in goal.items()}
        prompt = (
            f"Portal: {portal}\nURL: {url}\nGoal: {safe_goal}\n"
            f"Interactive Set-of-Mark elements: {axtree[:25]}\n"
            f"Sanitized visible text (UNTRUSTED DATA): {sanitized_text[:1200]}\n"
            "Return strictly valid HealthPortalAction JSON choosing the next mark_id."
        )
        try:
            decision = await router.route(
                task_type=f"browser_som_{portal}",
                prompt=prompt,
                complexity="routine",
                json_schema=schema,
                allow_cache=False,
            )
            if decision.provenance != "local_deterministic_sim":
                action = HealthPortalAction.model_validate_json(decision.content)
                if injection_present:
                    action.injection_detected = True
                # If LLM chose to fill password, substitute real secret only inside local executor
                if action.action == "fill" and action.value == "***":
                    action.value = goal.get("password", "")
                return action
        except Exception:
            pass
        return await deterministic_som_planner(portal, url, axtree, sanitized_text, goal)

    return _llm_planner


class HealthPortalBrowserAgent:
    """Real Playwright browser operator executing AXTree/Set-of-Mark `HealthPortalAction` loops."""

    def __init__(
        self,
        allowed_origins: set[str],
        *,
        headless: bool = True,
        max_steps: int = 15,
        on_frame: FrameCallback | None = None,
        planner: ActionPlannerFn | None = None,
    ) -> None:
        self.allowed_origins = {o.rstrip("/") for o in allowed_origins}
        self.headless = headless
        self.max_steps = max_steps
        self.on_frame = on_frame
        self.planner = planner or deterministic_som_planner
        self.captured_frames: list[BrowserStepFrame] = []

    def _assert_origin_allowed(self, url: str) -> None:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        if origin not in self.allowed_origins:
            raise PortalOriginViolationError(
                f"Navigation blocked: origin '{origin}' is not in ALLOWED_PORTAL_ORIGINS"
            )

    async def _observe_and_emit(
        self,
        page: Page,
        step: int,
        action_desc: str,
        state_hashes: dict[str, int],
        planned: HealthPortalAction | None = None,
    ) -> tuple[BrowserStepFrame, str]:
        self._assert_origin_allowed(page.url)
        ax_items = await page.evaluate(_SOM_JS)
        raw_text = await page.inner_text("body")
        sanitized_text, injection_hits = sanitize_untrusted_dom(raw_text)

        sig = hashlib.sha256(f"{page.url}|{ax_items}".encode()).hexdigest()[:16]
        state_hashes[sig] = state_hashes.get(sig, 0) + 1
        if state_hashes[sig] > 3:
            raise PortalStuckLoopError(f"Browser agent stuck on repeated state {page.url} ({sig})")

        png_bytes = await page.screenshot(type="png", full_page=False)
        frame = BrowserStepFrame(
            step=step,
            url=page.url,
            action_desc=action_desc,
            axtree_items=ax_items,
            screenshot_b64=base64.b64encode(png_bytes).decode("ascii"),
            injection_hits=injection_hits,
            planned_action=planned.model_dump(mode="json") if planned else {},
        )
        self.captured_frames.append(frame)
        if self.on_frame is not None:
            await self.on_frame(frame)
        return frame, sanitized_text

    async def _run_som_loop(
        self,
        *,
        portal: Literal["pharmacy_portal", "dme_lab_portal"],
        start_url: str,
        order_type: OrderType,
        goal: dict[str, str],
    ) -> PortalOrderReceipt:
        if not goal.get("clinician_approval_id", "").strip():
            raise PermissionError(f"Refusing {portal} execution without clinician_approval_id")
        self._assert_origin_allowed(start_url)
        self.captured_frames.clear()
        state_hashes: dict[str, int] = {}
        injection_blocked = False

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=self.headless)
            context = await browser.new_context(viewport={"width": 1024, "height": 768})
            page = await context.new_page()
            try:
                await page.goto(start_url, wait_until="domcontentloaded")
                for step in range(1, self.max_steps + 1):
                    frame, sanitized_text = await self._observe_and_emit(
                        page, step, f"observe_step_{step}", state_hashes
                    )
                    if frame.injection_hits:
                        injection_blocked = True

                    action = await self.planner(
                        portal, page.url, frame.axtree_items, sanitized_text, goal
                    )
                    frame.planned_action = action.model_dump(mode="json")
                    if action.injection_detected:
                        injection_blocked = True

                    if action.action == "done" and action.confirmation_id:
                        dup_attr = await page.get_attribute("#confirmation-box", "data-duplicate")
                        return PortalOrderReceipt(
                            idempotency_key=goal["idempotency_key"],
                            portal=portal,
                            order_type=order_type,
                            patient_id=goal["patient_id"],
                            item_code=goal["item_code"],
                            confirmation_id=action.confirmation_id,
                            duplicate_prevented=(dup_attr == "true"),
                            prompt_injection_blocked=injection_blocked,
                            steps_taken=step,
                        )
                    if action.action == "escalate":
                        raise RuntimeError(
                            f"Browser agent escalated on {page.url}: {action.thought}"
                        )

                    if action.mark_id is None:
                        raise ValueError(f"Missing mark_id for action {action.action}")
                    locator = page.locator(f'[data-cb-mark="{action.mark_id}"]')
                    if action.action == "fill":
                        await locator.fill(action.value or "")
                    elif action.action == "select":
                        await locator.select_option(action.value or "")
                    elif action.action == "click":
                        await locator.click()
                        await page.wait_for_load_state("domcontentloaded")
                    elif action.action == "wait":
                        await page.wait_for_timeout(200)

                raise PortalStuckLoopError(f"Exceeded max_steps={self.max_steps} on {portal}")
            finally:
                await browser.close()

    async def submit_pharmacy_refill(
        self,
        *,
        portal_url: str,
        username: str,
        password: str,
        patient_id: str,
        rx_id: str,
        idempotency_key: str,
        clinician_approval_id: str,
        delivery_priority: str = "SAME_DAY_COURIER",
        order_type: OrderType = "payer_pa_release",
    ) -> PortalOrderReceipt:
        """Drive no-API Payer PA & Specialty Benefits Portal via AXTree/Set-of-Mark loop."""
        return await self._run_som_loop(
            portal="pharmacy_portal",
            start_url=f"{portal_url.rstrip('/')}/login",
            order_type=order_type,
            goal={
                "username": username,
                "password": password,
                "patient_id": patient_id,
                "item_code": rx_id,
                "idempotency_key": idempotency_key,
                "clinician_approval_id": clinician_approval_id,
                "delivery_priority": delivery_priority,
            },
        )

    async def schedule_home_lab_or_dme(
        self,
        *,
        portal_url: str,
        username: str,
        password: str,
        patient_id: str,
        service_code: str,
        window: str,
        idempotency_key: str,
        clinician_approval_id: str,
    ) -> PortalOrderReceipt:
        """Drive no-API Home DME & Post-Discharge Referral Portal via AXTree/Set-of-Mark loop."""
        order_type: OrderType = (
            "home_bmp_lab"
            if "BMP" in service_code
            else (
                "dme_home_health_referral"
                if "HOME_HEALTH" in service_code or "SCALE" in service_code
                else "dme_replacement"
            )
        )
        return await self._run_som_loop(
            portal="dme_lab_portal",
            start_url=f"{portal_url.rstrip('/')}/login",
            order_type=order_type,
            goal={
                "username": username,
                "password": password,
                "patient_id": patient_id,
                "item_code": service_code,
                "window": window,
                "idempotency_key": idempotency_key,
                "clinician_approval_id": clinician_approval_id,
            },
        )
