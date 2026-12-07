# JagiLLM-Coder: product requirements

Decided 2026-12-07. This applies to **Track B (JagiLLM-Coder)**. The from-scratch Track A model
stays an educational exercise and is not expected to meet these.

## The one rule

**Excellent at Bojan's actual daily work, fast, and nothing else.** General knowledge, chit-chat,
trivia and other languages/domains don't matter. A smaller model that is better and faster on this
work beats a bigger general one.

## Speed

- A simple answer must not take minutes. Targets to validate with benchmarks on this machine:
  - first token in < 1–2 s
  - ≥ 20 tokens/s generation for everyday questions
- This rules out large dense models on CPU. Candidates: small dense models (1.5–4B) or MoE models
  with few active parameters, quantized. Measured local speed decides, not parameter count.

## What "my work" means (measured from git, last 60 days)

| Project | Commits (60d) | Stack |
|---|---|---|
| x6 (work) | ~1,200 | TypeScript monorepo (Turbo): NestJS + Drizzle ORM + PostgreSQL + Socket.IO backend; React frontend packaged with Capacitor (Android/iOS) and Electron (desktop); Astro site; Vitest; Google GenAI / MCP SDK |
| gameroom | ~830 | Unity C# games for Android, JS/MJS tooling |
| buddy_bill | ~600 | TypeScript/TSX, SQL, Kotlin (Android) |
| clipforge | ~250 | Python (video pipeline) |
| hinode-launcher | small | Kotlin Android launcher |

So the priorities, in order:
1. TypeScript: NestJS, Drizzle/PostgreSQL/SQL, React, Capacitor, Electron, Socket.IO, Vitest, monorepo tooling
2. Unity C# (mobile games)
3. Android / Kotlin / Gradle, Google Play publishing
4. Python scripting, shell, Docker, AWS

The original plan's list (Next.js, Express, MongoDB, AngularJS) is lower priority than this.

## Task types to be excellent at

Debugging from errors/logs, writing and fixing code in these stacks, code review, tests,
SQL/migrations, build/release problems (Gradle, Electron updater, Capacitor), architecture questions
about the user's own projects.

## How we get there

- **RAG over the user's own repos** gives project knowledge (architecture, conventions, current code).
  Fine-tuning does not.
- **LoRA fine-tuning** only for behaviour the evals show is missing (style, format, stack-specific habits).
- **Evaluation first:** build a fixed set of real tasks from the user's own work (e.g. past bugs and
  their commits) and measure base model + RAG on it before training anything.

## Constraints

- **x6 is a work codebase.** Its code must never go into this public repo, into published datasets,
  or into published model weights/adapters. Using it locally (RAG, private evals) needs to fit the
  employer's policy. Personal projects are fine to use.
- Everything runs locally by default; cloud GPUs only for training runs.
