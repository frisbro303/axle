import VersoManual
import Axle
import AxleManual.Diagrams

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open AxleManual.Dia

#doc (Manual) "Architecture" =>

%%%
tag := "architecture"
%%%

Axle is one Lean library, `Axle`, in layers. Each layer only imports the ones below it, and each
idea lives in exactly one place. (It is one library rather than one per layer because the backend
must be precompiled so that `#eval` can call into PJRT, and Lake cannot precompile one library
whose modules a second one re-exports.)

# Layers

```diagram (cssScale := "0.075")
col [
  row [box `prog "Program\nmeaning · jit · grad · vmap" user,
       box `la "LinearAlgebra\ncertified factorizations" proven],
  row [box `der "Derivative\njvp · vjp · reverse mode" proven,
       box `bat "Program core\nExpr · compile · batch" proven,
       box `be "Backend\nStableHLO · PJRT" trusted],
  box `term "Term\nprograms · meaning · error · certify" proven,
  box `op "Operation\nOp · meaning · rounding · majorant" proven,
  row [box `ten "Tensor\nShape · Index · Value" math,
       box `rnd "Rounding\nFloat32 model · γₙ · sums" trusted]]
|> arrows [(`prog, `der, ""), (`prog, `bat, ""), (`prog, `be, ""), (`la, `prog, ""),
           (`der, `term, ""), (`bat, `term, ""), (`be, `term, ""),
           (`term, `op, ""), (`op, `ten, ""), (`op, `rnd, "")]
```

An arrow means "is built on". Amber marks what contains trusted assumptions: the rounding model
(`FloatSemantics`) and the StableHLO printer; everything else is proven.

:::table +header
*
  * Directory
  * What it holds
  * Key definitions and theorems
*
  * `Axle/Tensor`
  * Shapes of any rank, positions, exact values; bridges to Mathlib matrices, vectors, reals
  * `Shape`, `Index`, `Value`, `Index.equivFin`
*
  * `Axle/Rounding`
  * The `Float32` rounding model (trusted assumptions) and rounded-sum bounds
  * `RoundingModel`, `FloatSemantics`, `gamma`, `FlSum.error`
*
  * `Axle/Operation`
  * The operations: each one's meaning, rounding rule with proven bound, certificate law
  * `Op`, `Op.meaning`, `Op.rounding`, `Rounding`, `Op.majorant`, `Op.certLaw`
*
  * `Axle/Term`
  * Programs, their meaning, renaming, the error and certificate theorems
  * `Term`, `Term.meaning`, `Term.Allowed`, `Term.error`, `Term.certify`
*
  * `Axle/Derivative`
  * Each operation's derivative and gradient program; reverse mode, proven
  * `Derivative`, `Op.derivative`, `Op.rule`, `Term.revK`, `gradTerm_correct`
*
  * `Axle/Backend`
  * The StableHLO printer (trusted) and the PJRT runner
  * `Backend.emitOp`, `Backend.toModule`, `Term.run`, `Tensor`
*
  * `Axle/Program`
  * What users write and its guarantees
  * `Expr`, `Expr.compile`, `meaning`, `jit`, `grad`, `vmap`, `compileFn_meaning`
*
  * `Axle/LinearAlgebra`
  * XLA's factorizations, with certificates
  * `qrCertified`, `choleskyCertified`, `eighCertified`, `certifyRun`
*
  * `c/`
  * The PJRT C bridge (trusted)
  * `axle_pjrt_run`
:::

# Modules

The module graph, foundations at the bottom. An arrow from `A` to `B` means `A` imports `B`
(arrows implied by transitivity are omitted).

```diagram (cssScale := "0.06")
col (gap := 30) [
  group "Program (user-facing)" (row (gap := 16) [box `pT "Tensor" user (mono := true), box `pM "Meaning" user (mono := true),
    box `pG "Gradient" user (mono := true), box `pV "Vmap" user (mono := true), box `laC "LinearAlgebra.Certified" proven (mono := true)]),
  row (gap := 40) [
    group "Derivative" (col (gap := 14) [
      row (gap := 12) [box `dGr "Gradient" proven (mono := true), box `dRe "Reverse" proven (mono := true)],
      row (gap := 12) [box `dAc "Accumulate" proven (mono := true), box `dTa "Table" proven (mono := true)],
      row (gap := 12) [box `dCh "Cholesky" proven (mono := true), box `dQR "QR" proven (mono := true) (dashed := true)],
      row (gap := 12) [box `dSo "Solve" proven (mono := true), box `dSt "Structural" proven (mono := true)],
      row (gap := 12) [box `dLi "Linear" proven (mono := true), box `dEl "Elementwise" proven (mono := true), box `dRu "Rule" proven (mono := true)]]),
    col (gap := 18) [
      group "Program core" (col (gap := 14) [box `pB "Batch" proven (mono := true), box `pC "Compile" proven (mono := true), box `pE "Expr" proven (mono := true)]),
      group "Backend" (col (gap := 14) [box `bR "Run" trusted (mono := true), box `bS "StableHLO" trusted (mono := true)])]],
  group "Term" (row (gap := 16) [box `tC "Certificate" proven (mono := true), box `tF "Float" proven (mono := true),
    box `tR "Rename" proven (mono := true), box `tM "Meaning" proven (mono := true), box `tT "Term" proven (mono := true)]),
  group "Operation" (col (gap := 14) [
    row (gap := 16) [box `oMa "Majorant" proven (mono := true), box `oTa "Table" proven (mono := true)],
    row (gap := 10) [box `oEl "Elementwise" proven (mono := true), box `oCo "Contract" proven (mono := true),
      box `oSt "Structural" proven (mono := true), box `oCn "Constant" proven (mono := true), box `oFa "Factorization" proven (mono := true)],
    row (gap := 16) [box `oRo "Rounding" proven (mono := true), box `oOp "Op" proven (mono := true)]]),
  row (gap := 40) [group "Tensor" (box `sh "Shape" math (mono := true)),
    group "Rounding" (row (gap := 16) [box `rS "Sums" trusted (mono := true), box `rM "Model" trusted (mono := true)])]]
|> arrows [
  (`pM, `pT, ""), (`pG, `pT, ""), (`pV, `pT, ""), (`laC, `pT, ""), (`pG, `dGr, ""), (`pV, `pB, ""),
  (`pT, `pC, ""), (`pT, `bR, ""), (`laC, `tC, ""),
  (`dGr, `dRe, ""), (`dRe, `dAc, ""), (`dRe, `dTa, ""), (`dRe, `pC, ""), (`dTa, `dCh, ""),
  (`dQR, `dCh, ""), (`dCh, `dSo, ""), (`dSo, `dSt, ""), (`dSt, `dLi, ""), (`dLi, `dEl, ""),
  (`dEl, `dRu, ""), (`dAc, `dRu, ""), (`dAc, `tR, ""), (`dRu, `tM, ""),
  (`pB, `pC, ""), (`pC, `pE, ""), (`pE, `tM, ""), (`pC, `tR, ""),
  (`bR, `bS, ""), (`bS, `tT, ""), (`bS, `rM, ""),
  (`tC, `tF, ""), (`tC, `oMa, ""), (`tF, `tM, ""), (`tR, `tM, ""), (`tM, `tT, ""), (`tT, `oTa, ""),
  (`oMa, `oTa, ""), (`oTa, `oEl, ""), (`oTa, `oCo, ""), (`oTa, `oSt, ""), (`oTa, `oCn, ""), (`oTa, `oFa, ""),
  (`oEl, `oRo, ""), (`oCo, `oRo, ""), (`oSt, `oRo, ""), (`oCn, `oRo, ""), (`oFa, `oOp, ""),
  (`oRo, `oOp, ""), (`oRo, `rS, ""), (`oOp, `sh, ""), (`rS, `rM, "")]
```

`Derivative/QR` (dashed) is work in progress: it is not yet part of `Op.derivative`.

# One operation, many tables

The central design rule: *everything about an operation is given by one `match` per aspect, over
the constructors of `Op`*. Adding a constructor makes the build fail at every table until the new
operation is given an entry, so nothing can be forgotten.

```diagram (cssScale := "0.07")
col (gap := 40) [
  box `op "constructor of Op\n(Operation/Op.lean)" proven (mono := false),
  row (gap := 18) [
    box `m "Op.meaning\nOp.rounding\n(Operation/Table)" proven,
    box `e "emitOp\n(Backend/StableHLO)" trusted,
    box `c "Op.checkable\nOp.majorant · Op.amp\nOp.certLaw\n(Operation/Majorant)" proven,
    box `d "Op.derivative\nOp.rule\n(Derivative/Table)" proven,
    box `b "Op.batchRule\nbatchRule_meaning\n(Program/Batch)" proven,
    box `s "Op.smoothEverywhere\n(Program/Gradient)" proven]]
|> arrows [(`op, `m, ""), (`op, `e, ""), (`op, `c, ""), (`op, `d, ""), (`op, `b, ""), (`op, `s, "")]
```

Each table entry carries its own proof obligation: a rounding rule comes with its `law`, a
derivative with its `jvpLaw` and `adjoint`, a gradient rule with `rule_meaning`, a batched form
with `batchRule_meaning`, a certificate entry with `certLaw`. Only `emitOp` is trusted.

Most new functionality should not be a new operation at all, but a *program* built from existing
operations: it needs no new trust and inherits every theorem (meaning, error bounds,
certificates, gradients, batching).

# Build targets

:::table +header
*
  * Target
  * What it does
*
  * `lake build` (library `Axle`)
  * Builds and checks every proof
*
  * `lake build Tests`
  * Runs every operation, gradient and certified factorization on the PJRT plugin named by `AXLE_PJRT_PLUGIN`; fails the build when a result is outside what its theorem allows
*
  * `lake build Examples`
  * Small end-to-end examples (matrix product, gradient, certified QR)
*
  * `lake build Bench`
  * Certified QR at larger sizes, with timings
*
  * `docs/`: `lake exe axle-manual`
  * This manual (Verso); `lake build Axle:docs` for doc-gen4 API pages
:::
