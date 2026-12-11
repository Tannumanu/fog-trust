# Limitations, Threats to Validity, and Responsible-Use Boundaries

## 1. Scientific & Methodological Threats to Validity

*(For the complete Phase 7 four-axis threat taxonomy — Internal, External, Construct, and Statistical Conclusion Validity mapped across all 12 threat dimensions and `CE-01`–`CE-36` — see [THREATS_TO_VALIDITY.md](THREATS_TO_VALIDITY.md).)*

1. **Sample Size ($n = 22$ Participants):**  
   While FoG-STAR is richly annotated, 22 individuals provide limited statistical power for broad population claims. All participant-level 95% bootstrap confidence intervals and paired Wilcoxon signed-rank comparisons must be interpreted cautiously.
2. **Structured Laboratory Protocol vs. Free-Living Gait:**  
   Recordings capture seven scripted mobility tasks in a clinical/lab environment. Real-world daily living introduces unscripted movements, sensor re-wearing offsets, and environmental interference that are absent here.
3. **Window-Labelling & Event-Matching Sensitivity:**  
   Window-level labels depend on the chosen `fog_fraction_threshold` (default `0.25`, checked at `0.10` and `0.50`), and episode-level metrics depend on `merge_gap_seconds`, `min_episode_seconds`, and `max_uncertain_bridge_ms`. Sensitivity checks must accompany headline claims.
4. **Protocol Difference vs. Original FoG-STAR Reference:**  
   The FoG-STAR authors' published 1D-CNN reference used an 11-train / 5-validation / 6-test split. FoG-Trust evaluates under Leave-One-Subject-Out (LOSO) cross-validation; numerical differences reflect both architecture and split protocol and must be reported transparently.
5. **Simulated vs. Natural Missingness:**  
   Synthetic BLE burst stress tests approximate empirical gap dynamics but remain artificial corruptions. Natural and simulated results must never be pooled or conflated.

## 2. Responsible-Use & Clinical Disclaimer

> **FoG-Trust is an educational and retrospective research prototype for analyzing public wearable-sensor datasets.**  
> It is **not** a medical device, diagnostic system, treatment selector, fall-prevention tool, or live patient-monitoring service. Predictions and abstention states produced by this software must never be used to make healthcare or safety decisions. Performance on a public laboratory dataset does not establish real-world or clinical effectiveness.
