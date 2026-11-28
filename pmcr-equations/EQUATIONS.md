# Equation-to-function and assumption map

Reference: [PMCR arXiv v1](https://arxiv.org/html/2406.05054v1), Sections III-B–D.
This is independent equation code, not an import or copy of the previous project.
The baseline is the pinned author SSL-ALPNet source (see README).

| Paper | Implementation | Fixed operation / explicit completion |
|---|---|---|
| 1 | `pcm.equation_1`, SVD helper | Raw query/support foreground cross-product, paired economy SVD, largest `min(16, available dimensions)` components; no epsilon-based rank removal |
| 2 | `pcm.equation_2` | Original features projected onto paired U/Vh bases |
| 3 | `pcm.equation_3_attention` | Support sigmoid QK/sqrt(d) attention, sum of values |
| 4 | `pcm.equation_4_attention` | Query sigmoid attention, same rule |
| 5 | `pcm.equation_5_attention` | Joint attention over concatenated support/query tokens |
| 6 | `transport.entropy_transport_objective`, explicit solver callback | Printed cost-plus-positive-entropy versus prescribed standard cost-minus-entropy algorithm are distinct tracks |
| 7 | `pcm.equation_7`, normalizer callback | Unit-mass, nonnegative marginals of raw prototype/pixel similarities; no automatic repair |
| 8 | `pcm.equation_8`, `PaperPCM.forward` | Raw enhanced similarity and `W*=Mb*T`; W* is NOT itself a transport plan |
| 9 | `pcm.equation_9` | Raw squared-Frobenius sum; original prototype reference remains live |
| 10 | `crr.pixel_affinity` | `exp(-squared Euclidean distance)`, no temperature |
| 11 | `crr.slic_centroids` | Five weighted-mean updates; evaluate `Z/sum(Z)` by an algebraically equivalent column softmax of log Z to avoid underflow |
| 12 | `crr.equation_12` | `(Ws1 Ba)^T (Ws2 Ba)`, no graph-edge softmax |
| 13 | `crr.equation_13` | `Ba + softmax((E Ba^T Wg)^T)*Ba`; softmax axis callback is explicit |
| 14 | `crr.equation_14` | Broadcast channel/spatial branch sum, explicit softmax axis, multiply learned base kernel, convolve query |
| 15 | `losses.categorical_mean_ce` | Spatial-mean categorical CE divided by C; binary CE/2 is correct |
| 16 | `losses.dice_loss` | Global sum over all classes and pixels, no foreground-only replacement or smoothing |
| 17 | `losses.pmcr_objective`, `factory.make_loss` | CE/C + 0.5 BE + Dice; PCM/DCL enabled only in the requested ablation cells |

`model.PMCR` composes these branches with the actual author `FewShotSeg`.
It encodes the author's concatenated support/query batch once. PCM contributes a
training loss; CRR changes query features before the original ALP classifier.
The author's classifier and prototype-alignment code are not reimplemented.

## Swapping an ambiguity

`pcm.PaperPCM` requires named/callable arguments for `normalizer`,
`head_initializer`, `svd_fn`, `transport_solver`, and `transport_for_loss`.
All nine Q/K/V projections are independent trainable, bias-free weights. A custom
normalizer receives an S-by-N matrix and must return a valid length-S probability
vector. A custom solver receives `(cost, row, col, mu)` and must return a feasible
plan; it may not silently change the objective, mu, or marginals.

CRR exposes `centroid_initializer`, separate Eq.13/Eq.14 softmax sites via
`softmax_axis_hook`, `base_kernel_init`, `linear_initializer`, and the
node-projection helper. Numerical
and protocol parameters that the paper does not fix must be recorded separately.
The variable-size Na-to-kernel mapping uses a named capacity-prefix weight-sharing
completion, not an author-verified policy. Other policies remain uncovered.

`factory.py` binds registered names to these actual helper functions. The registry
is importable without Torch and enumerates combinations without executing them.
The example JSON files are **declared choices, not recommended winners** and are
not claimed to be the authors' implementation.

## Genuine constraints, not tuning switches

- Keep sigmoid, raw products, unit mass, mu=0.1, squared-sum Eq.9, lambda_BE=0.5,
  and lambda_Dice=1 in the full GT objective.
- Seeds are explicitly described as uniform within the masked foreground. The
  precise stochastic/spatial realization is a completion; feature-space farthest
  seeds are exposed only as an adaptation, not silently called paper-literal.
- The paper specifies five memory centroids per class. Random replacement and
  small-set warm-up behavior are explicit helpers. The clean factory uses random
  selection, not the standalone memory utility's deterministic fallback.
- `N_q`, relation dimension `D_s`, kernel shape/padding, mask downsampling,
  descriptor-count resolution, variable-bag parameter sharing and lifecycle
  require declared protocol choices. `N_q=16` is NOT deduced from PCM's S=16.
- Native versus explicit CPU64 work arrays are numerical policies. No code-level
  model-device fallback, hidden detached basis, feature normalization or floor is
  added. Native delegates to PyTorch, whose internal operation-level fallback is
  not ruled out; it is not a guarantee of native-XPU SVD. CPU64 and fixed-SVD-bases
  choices are labelled separately.

## Eq.6 capability boundary

- `log_sinkhorn`: the standard convex cost-minus-entropy track; returns only a
  converged plan and checks marginal residuals after dtype cast-back.
- `exact_literal_2x2`: enumerate feasible interval endpoints and minimize the
  printed positive-entropy objective.
- `literal_uniform_assignment`: for square EXACTLY uniform marginals, every
  transport-polytope vertex is a permutation/S and has the same entropy. Minimum
  cost assignment therefore gives a global printed-objective minimum, including
  S=16. The uniform-marginal assumption is checked, not manufactured.
- General nonuniform S16 printed-objective optimization remains unsupported.
  Concave minimization is not replaced by a linear program or ordinary Sinkhorn.
- The literal vertex solvers expose fixed-plan semantics only. An unrolled
  request is rejected instead of quietly returning a zero solver gradient.

Unsupported cases cannot support the conclusion that an interpretation fails.

## Protocol and evaluation boundary

The runner consumes explicit episode manifests, not a newly invented default
CHAOS sampler. Original upstream preprocessing/training/evaluation scripts remain
available, unchanged; this build does not claim to modernize their full Sacred /
notebook environment or verify their sampling parity.

The execution CLI requires disjoint `train_classes`/`novel_classes` as well as
patient roles. The reusable low-level runner enforces semantic roles whenever
present; its generic fixture-only tests may omit them. GT episodes use distinct
training patients and semantic organ IDs 1..4. SSL
pseudo-episodes may use one source patient; they do not populate CRR memory.
Upstream SSL has weighted query CE plus its alignment loss, not Eq.17's Dice.

Evaluation is frozen and volume-based: each query slice declares its P=3 partition
and uses exactly ONE corresponding support slice. It is not a three-shot forward
or a best-support selection. Patient/organ TP/FP/FN are summed before volume Dice;
patient-macro and pooled-count metrics are distinguished. Query partition labels
are supplied by the frozen manifest and their construction must be documented.
The CLI passes the author's validation classifier mode explicitly:
`isval=True`, `val_wsize=2` by default from the pinned upstream configuration,
recorded as `validation_window` in the execution protocol. Training uses the
original training pooling mode. No test-time fine-tuning is silently added.

The CLI seeds component initialization by named role so toggling PCM does not
change CRR's initial weights (and vice versa). This is a declared experimental RNG
protocol, not a new initializer distribution. Evaluation has a separately explicit
frozen seed. Episode streams are not silently recycled: repeat behavior must be
explicitly declared in the manifest.

## Permissible conclusions

A run identifies its selected helpers, protocol, module/loss factors, seed, source
hashes and data-manifest hash. This is more specific than an interpretation ID:
the same helper reading can appear in different ablation cells.

No existing experiment is automatically credited to this new implementation.
A candidate can be **unexecuted**, **unsupported**, **input-invalid**, **numerically
failed**, **completed**, or **logically excluded with a recorded proof**. An
implementation bug is not evidence against the paper. A fixed-budget score is
not a proof of asymptotic failure. The registry does not cover every conceivable
reasonable completion, and its untested interactions remain untested.
