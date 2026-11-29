import Axle.Reify.Reify

/-! # `@[jit]`

`@[jit] def f … := …` declares `f`, an ordinary Mathlib function of real numbers, vectors and
matrices, and compiles it for XLA. Besides `f` itself, it declares

* `f.traced`, the traced program the reifier builds from `f`;
* `f.run_computes`, the theorem that `f.traced` computes `f`, which Lean's kernel checks;
* `f.run`, which runs `f.traced` on XLA (by `jitReified`, so what runs computes `f`);
* `f.stablehlo`, the StableHLO module `f.run` runs.

Lean cannot run a function of real numbers itself, so `f` is declared without compiling it for
Lean's runtime: `f.run` is how it runs. -/

namespace Axle.Reify

open Lean Elab Command Meta Term

/-- `@[jit]`: compile a function of real numbers, vectors and matrices for XLA. -/
syntax (name := jitAttr) "jit" : attr

/-- `@[jit] def f …`: `f`, and `f.traced`, `f.run_computes`, `f.run` and `f.stablehlo`. -/
@[command_elab Lean.Parser.Command.declaration]
def elabJitDecl : CommandElab := fun stx => do
  let mods := stx[0]
  let attrsOpt := mods[1]
  if attrsOpt.isNone then throwUnsupportedSyntax
  let attrs := attrsOpt[0]
  let insts := attrs[1].getSepArgs
  let isJit (a : Syntax) := a[1].getKind == ``jitAttr
  unless insts.any isJit do throwUnsupportedSyntax
  let decl := stx[1]
  unless decl.getKind == ``Lean.Parser.Command.definition do
    throwErrorAt decl "`@[jit]` applies to definitions"
  let rest := insts.filter (!isJit ·)
  let attrsOpt' := if rest.isEmpty then mkNullNode
    else mkNullNode #[attrs.setArg 1 (mkNullNode (mkSepArray rest (mkAtom ",")))]
  let nc := mkNullNode #[mkNode ``Lean.Parser.Command.noncomputable #[mkAtom "noncomputable"]]
  let errors := fun (log : MessageLog) => (log.toList.filter (·.severity == .error)).length
  let before := errors (← get).messages
  elabCommand (stx.setArg 0 ((mods.setArg 1 attrsOpt').setArg 4 nc))
  if errors (← get).messages > before then return
  let declName := (← getCurrNamespace) ++ decl[1][0].getId
  let name (s : Name) := declName ++ s
  liftTermElabM do
    let (tf, g, pf) ← reifyFn (← mkConstWithLevelParams declName)
    addAndCompile <| .defnDecl {
      name := name `traced, levelParams := [], type := ← inferType tf, value := tf,
      hints := .abbrev, safety := .safe }
    addDocStringCore (name `traced) s!"The traced program of `{declName}`, built by `@[jit]`."
    let spec ← mkEq (← mkAppM ``meaning #[mkConst (name `traced)]) g
    addDecl <| .thmDecl { name := name `run_computes, levelParams := [], type := spec, value := pf }
    addDocStringCore (name `run_computes)
      s!"`{declName}.traced` computes `{declName}`: checked by Lean's kernel when `@[jit]` declares it."
  let root (s : Name) := mkIdent (`_root_ ++ name s)
  let ft := mkIdent `ft
  elabCommand (← `(
    /-- Run on XLA: the StableHLO of the traced program, which computes the function. -/
    def $(root `run) {$ft : _root_.Axle.StableHLO.FloatType} [_root_.Axle.RunsIn $ft] :=
      _root_.Axle.jitReified (ft := $ft) $(root `traced) _ $(root `run_computes)))
  elabCommand (← `(
    /-- The StableHLO module that `run` runs. -/
    def $(root `stablehlo) {$ft : _root_.Axle.StableHLO.FloatType} [_root_.Axle.RunsIn $ft] : String :=
      _root_.Axle.stablehloReified (ft := $ft) $(root `traced) _ $(root `run_computes)))

end Axle.Reify
