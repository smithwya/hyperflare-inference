# Personal Fork Verification and Upstream Policy

This repository (`smithwya/hyperflare-inference`) is a personal fork operating on a single-GPU NVIDIA DGX Spark (`SM121`, unified memory) host.

## Hardware verification boundaries

Single-GPU execution cannot run verification checks that require multiple GPUs or discrete-GPU memory tiers:

- Live multi-GPU collective execution (`flare run` on a multi-GPU core) required by [docs/design-review.md](design-review.md#testing-hierarchy) for changes under `helios/src/execution/{threaded,parallel,roce}*`.
- Multi-GPU tensor-parallel CUDA tests (`FLARE_RUN_TP_CUDA_TESTS=1` with `CUDA_VISIBLE_DEVICES=0,1`).
- Discrete-GPU Level-1 VMM sleep tests (unified-memory integrated GPUs reject Level-1 host-backup sleep and support Level-2 sleep only).

Single-GPU verification on this host covers CPU crate suites, `pytest`, single-GPU CUDA tests (`FLARE_RUN_CUDA_TESTS=1` with `CUDA_VISIBLE_DEVICES=0`, excluding discrete-only Level-1 sleep tests), and single-GPU `flare run` serving qualification.

## Upstream contribution restriction

Any commit, branch, or merge on this fork that relies on a single-GPU waiver or conflicts with an upstream verification or design-review requirement in [docs/design-review.md](design-review.md) is strictly **fork-only**:

- Do not open an upstream pull request to `NVIDIA/hyperflare-inference` from a fork-only branch or commit.
- Do not port a fork-only commit upstream unless all required upstream verification (including live multi-GPU collective execution when applicable) is completed and any required upstream owner approval from Luke Alonso (`lalonso@gmail.com`) is obtained.

## Commit signing and upstream merges

Keep [docs/design-review.md](design-review.md) and `.githooks/commit-msg` unmodified so upstream syncs stay conflict-free and upstream commit-signing rules remain intact.

- Agents must never attach `Audit-Attestation:` or `Design-Signed-Off-By:` trailers when any rule in [docs/design-review.md](design-review.md) is unverified or waived for this fork.
- Fork-only merges that incorporate unmodified upstream multi-GPU changes (such as incoming `NVIDIA/main` commits to `helios/src/execution/parallel.rs`) or personal fixes requiring a single-GPU waiver are committed directly by the fork owner rather than agent-signed.
- Personal fixes that stay within single-GPU-verifiable paths follow the standard audit and signing flow in [docs/design-review.md](design-review.md).
