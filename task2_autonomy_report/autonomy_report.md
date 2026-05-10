# Task #2 — What still blocks OpenClaw-style autonomous agents?

My view is that the main blocker is not one missing benchmark or simply “models are not smart enough yet.” The hard problem is control. A background agent combines long context, memory, tool use, private data, cost, security, and decision-making in one runtime. If any of these layers is weak, full autonomy breaks.

## 1. The context window is not memory

A background agent does not work from one clean prompt. It accumulates chat history, tool outputs, logs, stack traces, user corrections, retrieved documents, old plans, and partial summaries. After enough steps, the context becomes noisy.

This creates context poisoning, context distraction, context confusion, and context clash. A wrong assumption can enter the history and later be treated as fact. Irrelevant logs can become more salient than the actual goal. Old and new instructions can contradict each other.

I have seen this in my own LLM workflows: the model handles the next small step well, but after several iterations it starts following stale details, repeating earlier structure, or optimizing around text it generated itself. Adding more context often makes this worse, not better.

So the answer is not just a bigger context window. The answer is context engineering: deciding what enters the context, what stays pinned, what expires, what gets summarized, and what must be re-verified before action. Raw chat history is not a memory system.

## 2. Tool calling becomes brittle in long runs

Tool calling looks clean in demos because the path is short. In real background work, APIs fail, auth expires, files move, schemas drift, JSON breaks, tools return stale data, and retries pile up. One failed call is normal software behavior. A failed call followed by twenty confident actions is an agent failure.

This is the “100th tool call” problem. The agent may keep acting even after its internal state no longer matches the external world. At that point, the issue is not intelligence. It is missing runtime discipline.

A serious agent needs typed tool contracts, preconditions before tool calls, output validation, state checks after tool calls, retry limits, rollback for reversible actions, dry-run mode for destructive actions, and explicit stop conditions when the plan no longer fits reality.

Without this, tool use becomes a confidence amplifier. The agent does not just say the wrong thing; it performs the wrong operation.

## 3. A real AI software engineer must challenge bad instructions

A simple automation system follows the task. A useful engineer improves the task.

Real software work rarely starts from perfect requirements. Requirements are often vague, contradictory, under-specified, or simply wrong. A human engineer asks: “Why are we doing this?”, “What should not change?”, “What is the rollback plan?”, “Is this even the right problem?”

Most agents are still too obedient. They optimize for completion instead of pushing back. That is dangerous for background agents. If I ask an agent to “clean up unused files,” it should not immediately delete anything. It should identify candidates, explain uncertainty, estimate impact, assess risk, and ask for approval.

This is one missing layer between current agents and a complete AI software engineer: the ability to resist bad instructions and negotiate a better plan before execution. Human-in-the-loop is not only for final approval. It is also for correcting the task itself.

## 4. Long-horizon planning and continual learning are still weak

Current agents are good at local work: edit this function, summarize this thread, draft this email, run this command. Software engineering is not only local work. It involves architecture, dependency risk, test strategy, migration safety, release timing, user impact, and rollback.

Researchers point to similar gaps from different angles. Demis Hassabis has discussed inconsistency, continual learning, long-term planning, and “overthinking” loops where a model notices a bad move but still returns to it. Yann LeCun frames the gap as persistent memory, reasoning, planning, and world models. Fei-Fei Li emphasizes spatial and world understanding: intelligence needs models of environments, not only text prediction.

For a software agent, the “world” is not physical space. It is the repository, runtime, APIs, database, users, deployment pipeline, permissions, costs, and business constraints. Today’s agents approximate this world through text and tools. That is useful, but fragile.

Continual learning is also not “append memories forever.” Memory can drift, leak sensitive data, or preserve wrong conclusions. A background agent needs audited memory updates: what was learned, why it is true, when it expires, and which future actions may rely on it.

## 5. Black-box autonomy is not debuggable

A fully autonomous agent without tracing is not engineering. It is gambling.

When an agent fails, I need to see the exact transition where it went wrong: prompt, retrieved context, tool input, tool output, model output, retry, latency, token cost, state diff, and final decision. Otherwise debugging becomes superstition: change the prompt and hope the loop disappears.

This is why observability tools like Langfuse are not just dashboards. For long-running agents, tracing is part of the runtime. It helps detect irrational behavior early: repeated tool calls, circular reasoning, growing context noise, cost spikes, and actions that no longer match the original goal.

A good agent should be able to interrupt itself:
* “I am repeating the same failed tool call.”
* “My cost estimate exceeded the task budget.”
* “The plan changed; approval is required.”
That is how human supervision becomes scalable: not by watching every token, but by reviewing dangerous transitions.

## 6. Sensitive data turns prompt injection into execution risk
OpenClaw-style agents sit close to private data: inboxes, calendars, chats, browser sessions, local files, credentials, and sometimes shell access. That changes the security model.

Prompt injection is no longer just “the model says something weird.” If an agent reads an email, webpage, or document containing malicious instructions, that text can enter the instruction stream. If the same agent can send emails, read files, call APIs, or run commands, the attack can become data exfiltration or unauthorized action.

The OpenClaw CVE-2026-25253 case is a concrete warning: OpenClaw versions before 2026.1.29 could accept a `gatewayUrl` from a query string, open a WebSocket connection without prompting, and send a token value. This kind of failure becomes severe when the agent has broad local permissions.

Full autonomy therefore needs more than better prompting. It needs sandboxing, least-privilege permissions, secrets isolation, untrusted-content boundaries, approval gates, audit logs, read-only modes, and reversible actions. OWASP’s LLM risks around prompt injection, sensitive information disclosure, excessive agency, and unbounded consumption are directly relevant here.

Anthropic’s Project Glasswing points in the same direction: as models become stronger at coding and cybersecurity work, access control and defensive deployment become more important, not less.

## 7. Autonomy has an economic wall

Always-on agents can burn money quietly. Long contexts, repeated tool calls, retries, embeddings, reasoning tokens, evaluations, and model-specific formatting all add up.

The Anthropic/OpenClaw pricing conflict is a good example. Flat subscriptions were not built for third-party harnesses that run continuous agentic workflows, so OpenClaw users were pushed toward separate usage-based billing. Agents do not consume like normal chat users.

A production agent needs cost control as a first-class feature: pre-run cost estimates, per-step tracking, task budgets, loop detection, cheap-model routing for simple steps, frontier-model use only for planning and high-risk decisions, caching, and provider portability.

Vendor dependency is part of the same issue. If an agent depends too much on one model provider, pricing changes, rate limits, policy changes, or tool-format differences can break the product. Model-agnostic design sounds boring, but for agents it is survival.

## 8. Evals must measure recovery, not only success

Most agent demos measure whether the agent eventually completed a happy-path task. That is too weak.

For background agents, the important evals are harder:

* Does it stop after repeated tool failure?
* Does it ask for clarification when requirements are bad?
* Does it stay within budget?
* Does it produce a trace that explains the failure?
A complete AI software engineer is not just a model that writes code. It is a system that can plan, question, execute, verify, recover, and explain under real constraints.

## Conclusion
I would not build an OpenClaw-style agent as a free-running AI employee. I would build it as a supervised background worker.

The architecture I would trust has narrow scope, explicit memory, context selection, typed tools, state validation, rollback, sandboxing, permission tiers, cost budgets, full tracing, and human approval for high-risk actions.

The real blocker is not one missing feature. It is the combination of all of them: context control, reliable tool use, requirement negotiation, continual learning, long-term planning, security, observability, evals, and cost governance.

That is what stops us from building a fully autonomous agent today. Current systems can be useful, but they are not trustworthy end-to-end. The human remains in the loop because the agent still needs someone to define the goal, challenge bad plans, approve risky actions, and inspect failures.
