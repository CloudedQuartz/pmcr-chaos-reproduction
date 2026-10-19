# Preserved v2 device-alias harness abort

The separately authorized v2 workflow (`experimental-clip1-pilot-v2/`) stopped at its first class-3 zero-update gate, before decomposition/adjudication or optimizer activity. It exited normally with `stopped_failed_gate`, zero attempted/completed updates, 15.212665511 seconds and all nine final integrity checks true. No replay or matched pilot ran in this attempt.

Its message, `fixed preflight transport collapsed or lost native graph`, was misleading. Saved transport evidence is:

- device `xpu:0`, `requires_grad: true`;
- minimum 0.00184915610589087, maximum 0.013995598070323467;
- marginal residual 2.037733793258667e-6, versus the unchanged 1e-3 limit.

The added predicate compared this concrete device against `controller.device = torch.device('xpu')`. PyTorch device equality distinguishes `xpu` from `xpu:0`. Consequently the device-alias comparison—not transport collapse or a missing gradient graph—caused the stop.

The correction compares transport against the model parameter's actual device, preserving real device-mismatch rejection and all other predicates. Three CPU behavioral tests compile and execute the actual comparison AST: they accept the correct indexed device under an unindexed request and reject CPU, other-XPU-index and CUDA mismatches. The nine existing v2 integration controls and twelve numerical controls also pass after the correction; fresh Pyright reports zero errors.

The entire v2 implementation/report remains unchanged and is pinned by the fresh v3 attempt. V3 is an exclusive derivation with a recorded replacement manifest; it changes the harness device comparison and strengthens aggregate resource accounting only. Production and diagnostic arithmetic, recipe, initialization, objective, gradients and numerical tolerances are unchanged.

Aggregate caps remain 216 physical updates, 1,800 accelerator seconds and 4 GiB across v2/v3. V3 permits at most 1,700 seconds, leaving over 84 seconds after v2's recorded runtime for setup/finalization. Every storage check and bounded JSON publication includes the v2 artifact bytes and reserves final-report headroom.

Evidence:

- `experimental-clip1-pilot-v2/experimental_report.json`
- frozen v2 driver SHA256 `e1dd0d0205313176b000ad29f52d5ccd7bb98418c150d771ee4a1438f2e05a0d`
- `experimental-clip1-pilot-v3/derivation.json`
- v3 source archive SHA256 `98f2c895494bb9cf885149990c01c8476ccd2c2e97864164a2880c722d546667`
- v3 exact source-manifest SHA256 `647e4654028af6c047a4466652dc22067c790837d068e4030bb05b857e398b74`

This establishes a corrected harness defect, not an adjudicated native decomposition, a trained-model repair or a completed reproduction. Those outcomes must come from the v3 saved report.
