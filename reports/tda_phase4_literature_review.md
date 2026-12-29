# Phase 4 — Literature Review: TDA for Political-Event-Aware CSE Forecasting

## Scope and evidence standard

This review connects financial time-series prediction, delay-coordinate embeddings, Vietoris–Rips persistent homology, Betti-curve features, and persistence stability to the CSE NewsPredict project. It distinguishes established publications from the two author-supplied Peradeniya abstracts and from the project's own implementation and validation. The abstracts are cited as abstracts, not treated as independently verified full studies. This is a focused review, not a systematic review of all related work.

## 1. Financial time-series prediction using machine learning

Financial forecasting research spans conventional statistical models, event-study methods, and machine-learning approaches. Event studies provide a framework for examining price responses around dated information [2], while machine-learning comparisons in empirical asset pricing show how flexible models can capture nonlinearities and interactions in financial data [8]. These findings motivate testing multiple model families, but they do not establish that a given model or feature set will improve forecasts for the Colombo Stock Exchange (CSE), a particular prediction horizon, or an event-aware dataset.

Topological data analysis (TDA) has also been applied to financial time series. Gidea and Katz study sliding-window topological summaries of U.S. market-index data around the dot-com and 2007–2009 financial crises, using persistence landscapes to examine changes associated with crashes [10]. This is relevant precedent for extracting topological summaries from financial series, but it differs from the present research question: it is not an evaluation of Sri Lankan political-event features in a multi-stock, walk-forward forecasting design.

The CSE NewsPredict project provides the base forecasting and political-event context. The TDA extension is an additional feature experiment; it does not replace the base project's event-study analysis or imply that earlier model results should be attributed to TDA.

## 2. Takens delay-coordinate embedding

Takens' delay-coordinate construction maps a scalar sequence into vectors made from lagged observations [3]. For a return sequence \(r_t\), a delay vector can be written as

\[
X_t = (r_t,\; r_{t-\tau},\; \ldots,\; r_{t-(d-1)\tau}),
\]

where \(d\) is the embedding dimension and \(\tau\) is the delay. The mapping turns a segment of a time series into a point cloud on which geometric and topological summaries can be computed. Takens' result has assumptions about the underlying dynamical system and observation map; using a delay embedding in an empirical pipeline does not, by itself, prove that the underlying financial attractor has been reconstructed.

Both supplied Peradeniya abstracts describe return-series embeddings. The financial-pipeline abstract specifies \(d=2\) and \(\tau=1\) [13]. The CSE implementation likewise uses \(d=2\), \(\tau=1\), and 60 consecutive one-session log returns per window. It rejects windows crossing a missing CSE session so that successive observations in an input window are genuinely consecutive. These are implementation settings, not general values prescribed by Takens' theorem or by the abstracts.

## 3. Vietoris–Rips persistent homology

Persistent homology tracks topological features across a scale parameter rather than selecting a single distance threshold. In a Vietoris–Rips filtration, simplices are formed from point-cloud distances as the filtration scale increases; homology classes that persist over a wider range of scales can be distinguished from short-lived classes [4, 11]. This gives a way to summarize loop-like structure in embedded return windows through first-homology (\(H_1\)) birth–death pairs.

The supplied abstracts describe this broad pipeline: log returns, delay embedding, Vietoris–Rips \(H_1\), then a numerical representation for machine learning [12, 13]. The CSE extension follows that family of methods but uses its own explicit, fold-specific filtration grids. Each grid is fitted from that fold's purged training rows; it is not fitted using validation or locked-test values. The H1 computation uses the same configured filtration cutoff for feature construction and the stability audit.

## 4. H1 persistence and Betti-curve vectorization

A persistence diagram records the birth and death scales of homology classes. A Betti curve is a scale-indexed count of classes alive at each scale. Sampling or integrating that curve on a fixed grid transforms a variable-length persistence summary into a fixed-length feature vector suitable for standard regression models. This is one vectorization choice; persistence landscapes are a different functional representation, discussed by Bubenik [6] and used in the financial-crash analysis of Gidea and Katz [10]. These representations should not be treated as interchangeable without an explicit mathematical mapping.

The supplied abstracts report Betti-curve vectorization [12, 13]. The CSE implementation adds 32 fixed-grid Betti features to the existing 73-feature set, producing a 105-feature augmented set. The filtration grid is learned from training data separately for each walk-forward fold. This distinction matters for both reproducibility and leakage prevention: a grid estimated from all dates could encode scale information from future validation or test periods.

The second supplied abstract reports an 80/20 evaluation on five international indices over 1927–2026 and says Random Forest achieved the best overall mean squared error among the compared regressors [13]. The supplied page does not identify a publication venue or year, and the full paper was not provided. Its dataset, split design, target scales, and reported metric therefore cannot be independently checked or directly compared with the CSE experiment.

## 5. Stability of TDA features

Stability results for persistence diagrams relate perturbations in input data or functions to changes in the resulting diagrams under specified metrics and assumptions [5, 9]. They provide theoretical motivation for robustness analysis, but a general diagram-stability result does not automatically establish a bound for every discretized feature map or for a downstream forecast.

The 2026 Congress abstract states a Betti-curve \(L_1\) bound of \(2n\epsilon\sqrt{d}\) and describes a three-proposition derivation [12]. The supplied one-page abstract does not include that proof or fully specify the pair-count convention, diagram metric, treatment of intervals truncated at the filtration endpoint, and normalization needed to verify that its constant applies to the CSE implementation.

For the implemented delay embedding, a coordinate-wise return perturbation bounded by \(\epsilon\) in \(L_\infty\) moves an embedded point by at most \(\sqrt{d}\epsilon\) in Euclidean norm; a pairwise distance can consequently change by at most \(\delta_R=2\sqrt{d}\epsilon\). If \(M\) bars are matched and \(U,U'\) are unmatched on the two sides, matched pairs contribute at most \(2\delta_R\) each, while every unmatched bar contributes at most \(2\delta_R\) through its diagonal match. Thus the diagram-level \(L_1\) bound is \(2\delta_R(M+U+U')=2\delta_R(|D|+|D'|-M)\leq4N\delta_R\), for \(N=\max(|D|,|D'|)\). The fixed-bin feature bound is therefore \(8N\sqrt{d}\epsilon\); the earlier \(4N\sqrt{d}\epsilon\) aggregation omitted the possibility of unmatched bars on both sides. This implementation-specific bound is not asserted to be the same bound as the abstract's \(2n\epsilon\sqrt{d}\).

The Phase 3 numerical audit tested 1,000 training windows per fold (5,000 total) using the fold-specific grids. All sampled checks passed. This finite audit supports the implementation checks under the stated setup; it is not a proof of a general theorem, does not verify the abstract's derivation, and does not bound changes in model predictions or forecast errors. See `reports/tda_phase3_stability_report.md` for assumptions, derivation, and audit details.

## 6. Research gap: political-event-aware CSE forecasting

The reviewed sources establish relevant components: machine learning for financial prediction [8], delay-coordinate embeddings [3], persistent homology [4, 11], persistence-based functional representations [6], stability theory [5, 9], and prior TDA analysis of financial market series [10]. The two supplied abstracts specifically describe Betti-curve pipelines for financial data [12, 13]. They do not, on the evidence available in those documents, establish a study combining verified Sri Lankan political events, CSE stock-level forecasting, TDA features, and leakage-aware chronological validation.

The project addresses that combination by comparing its existing 73-feature model with a 105-feature version that adds TDA features. The Phase 2 experiment evaluated four model families across five walk-forward validation folds on 37,347 common validation stock-date rows. It excluded the locked 2024–2025 test partition from TDA model comparison and selection. The results are mixed: they do not show consistent predictive improvement from adding TDA across models and metrics. In particular, all four models have negative pooled out-of-sample \(R^2\) relative to their fold training-mean baseline; isolated metric differences should therefore not be presented as evidence of general TDA benefit. The results and their limitations are documented in `reports/tda_phase2_comparison.md`.

Accordingly, the defensible contribution is an empirical, leakage-controlled evaluation of whether these TDA features add value in this specific political-event-aware CSE forecasting pipeline—not a claim that TDA generally improves financial forecasting or that this is the first TDA application to finance. The gap statement is limited to the sources reviewed here and should be broadened only after a systematic database search.

## References

[1] E. F. Fama, “Efficient Capital Markets: A Review of Theory and Empirical Work,” *The Journal of Finance*, vol. 25, no. 2, pp. 383–417, 1970.

[2] A. C. MacKinlay, “Event Studies in Economics and Finance,” *Journal of Economic Literature*, vol. 35, no. 1, pp. 13–39, 1997.

[3] F. Takens, “Detecting Strange Attractors in Turbulence,” in *Dynamical Systems and Turbulence, Warwick 1980*, Lecture Notes in Mathematics, vol. 898, pp. 366–381, 1981.

[4] H. Edelsbrunner, D. Letscher, and A. Zomorodian, “Topological Persistence and Simplification,” *Discrete & Computational Geometry*, vol. 28, no. 4, pp. 511–533, 2002. doi: 10.1007/s00454-002-2885-2.

[5] F. Chazal, V. de Silva, M. Glisse, and S. Oudot, *The Structure and Stability of Persistence Modules*. Springer, 2016. doi: 10.1007/978-3-319-42545-0.

[6] P. Bubenik, “Statistical Topological Data Analysis Using Persistence Landscapes,” *Journal of Machine Learning Research*, vol. 16, pp. 77–102, 2015.

[7] F. X. Diebold and R. S. Mariano, “Comparing Predictive Accuracy,” *Journal of Business & Economic Statistics*, vol. 13, no. 3, pp. 253–263, 1995.

[8] S. Gu, B. Kelly, and D. Xiu, “Empirical Asset Pricing via Machine Learning,” *The Review of Financial Studies*, vol. 33, no. 5, pp. 2223–2273, 2020. doi: 10.1093/rfs/hhaa009.

[9] D. Cohen-Steiner, H. Edelsbrunner, and J. Harer, “Stability of Persistence Diagrams,” *Discrete & Computational Geometry*, vol. 37, no. 1, pp. 103–120, 2007. doi: 10.1007/s00454-006-1276-5.

[10] M. Gidea and Y. Katz, “Topological Data Analysis of Financial Time Series: Landscapes of Crashes,” *Physica A: Statistical Mechanics and its Applications*, vol. 491, pp. 820–834, 2018. doi: 10.1016/j.physa.2017.09.028.

[11] R. Ghrist, “Barcodes: The Persistent Topology of Data,” *Bulletin of the American Mathematical Society*, vol. 45, no. 1, pp. 61–75, 2008. doi: 10.1090/S0273-0979-07-01191-3.

[12] D. G. J. N. Dinanjalee, J. K. Ratnayake, and A. K. Amarasinghe, “A Stability Results for Topological Data Analysis Integrating Predictive Models in Time Series,” abstract no. 56, Mathematics, *Proceedings of the Postgraduate Institute of Science Research Congress*, Sri Lanka, 24–25 September 2026. Author-supplied abstract.

[13] D. G. J. N. Dinanjalee, J. K. Ratnayake, S. Abeysundara, and A. K. Amarasinghe, “A Topological Data Analysis Assisted Machine Learning Pipeline for Analysing Financial Time Series,” author-supplied abstract; publication venue and year are not stated in the supplied document.

## Citation and integration notes

- Citation numbering is local to this standalone report. During Phase 7, merge these sources with the paper's existing bibliography, remove duplicates, and renumber citations consistently throughout the DOCX.
- Do not describe either supplied abstract as a peer-reviewed full paper unless its publication record is independently established.
- The final paper still needs its Phase 2/3 results sections updated; this Phase 4 review is intentionally standalone and does not revise those sections.
