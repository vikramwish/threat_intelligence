# Follow-up pilot status log

## 2026-12-06 18:25 IST / 12:55 UTC — P2 protection baseline

P2 here means the ongoing frozen `results/runs/confirm_main/` experiment, not hypothesis P2.

### Frozen P2 inventory
- Frozen paths enforced by `scripts/run_confirmatory.py`: `src`, `scripts`, `configs`, `data/fresh`, `docs/preregistration`.
- Freeze tag/commit: `confirmatory-freeze` at `de0249c`.
- Run/output namespace: `results/runs/confirm_main/` (`RUN_INFO.json`, `ledger.jsonl`, cell JSONs, `critic_verdicts.json`, `mappings.json`, final `MANIFEST.sha256`, `COMPLETED`).
- Shared disk cache: `results/cache/<sha256>.json`; no separate salt/namespace. Cache keys hash provider, model ID, system prompt, user prompt, temperature, max_tokens and `call_tag`. Follow-up jobs must therefore use unique call tags and separate output ledgers.
- Keys/providers in use: `ADAPTION_API_KEY` for generators M1 `qwen3.5-397b`, M2 `gemma-4-31b-it`, critic `deepseek-v4-flash`; `PERPLEXITY_API_KEY` for mapper `perplexity/glm-5.3-flash`. No fallbacks. OpenRouter is not part of P2.
- Model strings observed in ledger exactly match requested model IDs so far.

### Baseline health
- Process running since 12:02 UTC; at baseline 52 minutes elapsed.
- Ledger entries: 679 total; roles: 150 M1 generation, 214 M2 generation, 251 critic, 64 mapper.
- Cell files: 28; judged stems: 17; completed model jobs: 0/80.
- Job-level retries (`retry ...` lines): 0. Provider/parse invalid JSON ledger rows: 39/679 (5.7%); 38 are truncation retries, not selective re-requests.
- Mean ledger latency: 108.7 s/call; mean completion tokens: 2508. Throughput over first 52 min: about 13.1 total ledger calls/minute including parallel workers, or about 786/hour.
- Ledger-reported cost is 0.0 because provider telemetry is returning no positive cost field; spend therefore cannot be inferred from the current ledger without external pricing.

### Protection decision
No follow-up API job has started. Because P2 already saturates the same Adaption provider/key with 24 workers, any additional Adaption probe can degrade P2. The throughput measurement for registration will first use P2's observed telemetry and explicitly document this deviation from the requested throwaway-probe method unless a separate safe provider/route is verified before 19:15 IST.
