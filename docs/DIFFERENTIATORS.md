# What ANOMLUME implements that closest competitors (deep-loglizer, ADF, AI-Ops) do not CENTRALLY document
CAVEAT: from public docs only; not yet independently verified. Never claim "nobody has this" — claim "integrated, measured, local".

| # | Feature | Strength | Cost | Plan |
|---|---|---|---|---|
| D1 | Per-event explainability (context, actual event, top-5 predictions, P(actual), NLL, threshold, raw lines) | High (product-visible) | Low: falls out of the model | MVP |
| D2 | Evidence lineage: raw line->template->LSTM evidence->doc passage->claim; deterministic citation check; abstention | Highest | Medium | MVP |
| D3 | Calibrated threshold with stated FPR from held-out NORMAL data; honest FP/FN browser | High | Low | MVP |
| D4 | Order-matters proof: ordered vs shuffled; LSTM vs Isolation Forest, reported honestly | High (interview) | Low | MVP |
| D5 | Fully local desktop workflow: no Docker/Kafka/cloud, LLM optional | Medium | already in design | MVP |
| D6 | Sequence Replay Lab (edit/remove/insert/reorder events, re-score) | High wow, cheap (inference only) | Low-Med | Alpha recommends PROMOTE to MVP (stretch in blueprint) |
| D7 | Model Lab experiment registry + cross-dataset runs with documented protocol caveats | Medium-High | Medium | MVP (HDFS), others later |
| D8 | Analyst feedback -> reviewed eval set -> versioned recalibration (no silent retrain) | Medium | Med-High | Stretch |
| D9 | Live tail / OpenTelemetry | Low for 30d | High | Stretch/cut |
