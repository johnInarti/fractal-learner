# fractal-learner

[Español](README.md)

A **deterministic** training engine for the CPU, written in Rust with no dependencies. The same training run produces the same trajectory, byte for byte, on any machine and with any number of threads. It is phase F1 of FractalAI's Verifiable Learning Chain. The chain itself is still in design and not built. Status: pre-pilot.

## Check it yourself (≈3 min including the build, rustc 1.97.1)

```
cargo build --release && ./target/release/fractal-learner train --preset athena --corpus data/dominio-publico.txt \
  --holdout 30000 --eval-batches 2 --steps 30 --threads 4 --out runs/athena && \
cmp runs/athena/trayectoria.tsv referencia-dominio-publico/athena/trayectoria.tsv
```

If `cmp` prints nothing, your trajectory is identical to ours.

Whether it matches or not, please tell us with the "Re-execution report" form (Issues → New issue). Include your CPU, OS and rustc version. We most want to hear about mismatches.

Every report goes into the public re-execution registry under the reporter's name. We only count a run as matching when we can check it.

Independent reproductions so far: **0**. Yours would be the first.

The corpus is public domain: the first 299,897 bytes of Don Quixote (Project Gutenberg #2000). Its provenance and SHA-256 are in `data/DOMINIO-PUBLICO.md`.

## Prior art

We did not invent the technique. Bit-reproducible training was published earlier, and at larger scale:
- Gensyn: Verde (arXiv:2502.19405) and OPEN-1B (arXiv:2609.17380);
- Microsoft: RepDL (arXiv:2510.09180).

This repository is a minimal engine that anyone can build and verify without special infrastructure.

## What it guarantees, and how

| Rule | Where |
|---|---|
| No system libm | `src/det.rs` has its own exp, ln, sqrt and tanh, built only from IEEE `+ - * /`. |
| No FMA, no fast-math | rustc neither contracts `a*b+c` nor reassociates, and that is the guarantee. `det::entorno_ok()` is a smoke test (FMA, and subnormals flushed to zero) that runs on every step. |
| A non-finite result has no root | NaN bits depend on architecture and compiler, so `Model::step` returns an error, the same error everywhere. |
| Every root records the engine that made it | `ENGINE_VERSION` and the dot-product mode go into `model_root`, `state_root` and `job_id`. |
| Reductions in a fixed order | `det::dot` is either sequential, or 8 lanes summed in a tree fixed by the code. |
| Threads change nothing | In `src/par.rs` each output has a single owner thread, and no accumulator is shared. |

## What a training run commits to

- `model_root`: a content root of the weights (Merkle per tensor, leaves of 2^18 f32).
- `state_root`: the weights, the AdamW moments and the step counter. This is what you need to re-execute the next step.
- `trayectoria_root`: SHA-256(tag ‖ number of states ‖ Merkle of the `state_root` of steps 0..=N). The trainer publishes it BEFORE learning which steps will be audited. The Fiat-Shamir sampling belongs to F2.
- `job_id`: configuration, corpus, holdout split and steps. The thread count is not part of it.

`trayectoria.tsv` and `compromiso.txt` are deterministic and are compared byte for byte across machines.
`resumen.txt` and `tiempos.tsv` hold what does depend on the machine.

## Verify one step

```
fractal-learner verify --preset P --ckpt ckpt_K.bin --corpus C --holdout H --from <state_root K> --expect <state_root K+1>
```

**Both roots are required.** Checking only the arrival root is not enough. A low bit flipped in an Adam moment can be absorbed by rounding and still give the same next state. We saw this once while writing the tests, and the current test checks that the starting root always changes.

The configuration comes from the verifier (`--preset`), never from the checkpoint. A checkpoint with another learning rate, another batch size or another engine version is rejected.

## Presets

| Preset | Shape | Parameters | Use |
|---|---|---|---|
| `sonda` | d=64, 2 layers, sequential dot product | 118 K | Reproduces the F1 probe bit for bit (`compat_sonda`) |
| `mini` | d=96, 2 layers, 8 lanes | 252 K | Tests |
| `athena` | d=512, 4 layers, 4 heads, V=16,384, T=64, B=8 | 21.0 M | The shape of ATHENA in production |

The data in this phase are bytes. The `athena` preset has the real tensors and the real cost, but not the BPE tokenizer or the production corpus. That data work comes later.

## Limits, stated plainly

- A change in `det.rs`, in the order of a loop or in a constant changes every hash. That makes it a new engine version, and the references must be regenerated.
- Determinism has been measured on Apple M5 Pro, Intel Xeon, AMD EPYC and ARM Neoverse (runs 43940091602 and 43954504503 of the source repository). It has not been measured with any compiler other than rustc 1.97.1.
- CPU only. This engine has no GPU path.

## F1 gate on the real engine

The gate compares two trajectories byte for byte with `referencia-dominio-publico/` on Intel x86 and ARM Neoverse. It was designed to run on every push to the source repository, but that repository's GitHub Actions have not started since late November 2026, so today it does not run automatically:
- ATHENA's shape: 21.0 M parameters, 30 steps;
- `mini`: 300 steps.

The same gate also re-executes one step against the roots produced on the other architecture.

The references change whenever the root format changes. The latest confirmation on real x86 is recorded in `F2-RESULTADOS.md`.

Not measured: the BPE tokenizer and production corpus, more than 30 steps at ATHENA's shape, rustc versions other than 1.97.1, and GPU.
