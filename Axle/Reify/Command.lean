import Axle.Reify.Reify

/-! # `@[jit]`

`@[jit] def f … := …` declares `f`, an ordinary Mathlib function of real numbers, vectors and
matrices, and compiles it for XLA. Besides `f` itself, it declares

* `f.program`, the program the reifier builds from `f`;
* `f.run_computes`, the theorem that `f.program` computes `f`, which Lean's kernel checks;
* `f.run_spec`, the theorem that what `f.run` returns is `f`, given that XLA computes the
  primitives (`XlaComputes`, in `Axle/Trusted/Xla.lean`);
* `f.compiles`, the theorem that `f.program` compiles in every float type, so `f.run` does not fail
  before reaching XLA;
* `f.run`, which runs `f.program` on XLA (`Program.run`, which runs the StableHLO that
  `Program.compile_meaning` proves computes the program);
* `f.stablehlo`, the StableHLO module `f.run` runs.

Lean cannot run a function of real numbers itself, so `f` is declared without compiling it for
Lean's runtime: `f.run` is how it runs. -/

namespace Axle.Reify

open Lean Elab Command Meta Term

/-- `@[jit]` compiles a function of real numbers, vectors and matrices for XLA. -/
syntax (name := jitAttr) "jit" : attr

/-- Whether the declaration `stx` has the attribute `@[jit]`. -/
private def hasJit (stx : Syntax) : Bool :=
  let attrsOpt := stx[0][1]
  !attrsOpt.isNone && attrsOpt[0][1].getSepArgs.any (·[1].getKind == ``jitAttr)

/-- `@[jit] def f …`, with `tactic` the proofs of `differentiable_by`, if any: `f`, and
`f.program`, `f.run_computes`, `f.run_spec`, `f.compiles`, `f.run` and
`f.stablehlo`. -/
private def jitDecl (stx : Syntax) (tactic : Option Syntax) : CommandElabM Unit := do
  let mods := stx[0]
  let attrs := mods[1][0]
  let insts := attrs[1].getSepArgs
  let isJit (a : Syntax) := a[1].getKind == ``jitAttr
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
    let (P, g, pf) ← reifyFn (← mkConstWithLevelParams declName) tactic
    let pTy ← inferType P
    addAndCompile <| .defnDecl {
      name := name `program, levelParams := [], type := pTy, value := P,
      hints := .abbrev, safety := .safe }
    addDocStringCore (name `program) s!"The program `@[jit]` built from `{declName}`."
    let spec ← mkEq (mkApp3 (mkConst ``Program.meaning) (pTy.getArg! 0) (pTy.getArg! 1)
      (mkConst (name `program))) g
    try addDecl <| .thmDecl { name := name `run_computes, levelParams := [], type := spec, value := pf }
    catch ex => internal m!"Lean's kernel rejected it:{indentD ex.toMessageData}"
    addDocStringCore (name `run_computes)
      s!"`{declName}.program` computes `{declName}`: checked by Lean's kernel when `@[jit]` declares it."
    let ftTy := Lean.mkConst ``StableHLO.FloatType
    let (ins, out, prog) := (pTy.getArg! 0, pTy.getArg! 1, Lean.mkConst (name `program))
    let bound := mkApp3 (Lean.mkConst ``Program.Bound) ins out prog
    unless (← kernelWhnf bound).isConstOf ``Bool.true do
      throwError "`@[jit]` built a program for `{declName}` that does not compile: it has a loop of 2³¹ steps or more"
    let xlaTy := Lean.mkConst ``StableHLO.XlaComputes
    let runSpec ← withLocalDeclD `h xlaTy fun h => withLocalDeclD `ft ftTy fun ft => do
      let lhs := mkApp4 (Lean.mkConst ``Program.xla) ins out ft prog
      mkForallFVars #[h, ft] (← mkEq lhs g)
    let runSpecPf ← withLocalDeclD `h xlaTy fun h => withLocalDeclD `ft ftTy fun ft => do
      let xlaEq := mkAppN (Lean.mkConst ``Program.xla_eq) #[ins, out, h, ft, prog]
      mkLambdaFVars #[h, ft] (← mkEqTrans xlaEq (Lean.mkConst (name `run_computes)))
    try addDecl <| .thmDecl { name := name `run_spec, levelParams := [], type := runSpec, value := runSpecPf }
    catch ex => internal m!"the proof that what runs computes the program failed:{indentD ex.toMessageData}"
    addDocStringCore (name `run_spec)
      s!"**What runs computes `{declName}`**: in every float type, what `{declName}.run` returns is `{declName}`, on exact values, given that XLA computes the primitives (`XlaComputes`)."
    let boundPf ← mkExpectedTypeHint (← mkEqRefl (Lean.mkConst ``Bool.true)) (← mkEq bound (Lean.mkConst ``Bool.true))
    let compilesPf := mkApp4 (Lean.mkConst ``Program.compile_isSome) ins out prog boundPf
    let compilesPf ← withLocalDeclD `ft ftTy fun ft => do mkLambdaFVars #[ft] (mkApp compilesPf ft)
    let compilesTy ← inferType compilesPf
    let compilesName := name `compiles
    try addDecl <| .thmDecl { name := compilesName, levelParams := [], type := compilesTy, value := compilesPf }
    catch ex => internal m!"Lean's kernel rejected that the program compiles:{indentD ex.toMessageData}"
    addDocStringCore compilesName
      s!"**`{declName}` compiles**: in every float type, `{declName}.program` compiles to StableHLO, so `{declName}.run` runs it rather than failing. Lean's kernel checks it by evaluating the program once."
  let root (s : Name) := mkIdent (`_root_ ++ name s)
  let ft := mkIdent `ft
  let run := root `run
  let modules := root `modules
  elabCommand (← `(
    /-- The program's StableHLO modules, printed once. -/
    def $modules : _root_.Axle.Modules := _root_.Axle.Program.modules $(root `program)))
  elabCommand (← `(
    /-- Run on XLA: the StableHLO the program compiles to, which computes the function, printed
    once (`modules`). It is `Program.run` of the program (`run_eq`). -/
    def $run {$ft : _root_.Axle.StableHLO.FloatType} [_root_.Axle.RunsIn $ft] :=
      _root_.Axle.Program.runModule (ft := $ft) $(root `program) (($modules).get $ft)))
  elabCommand (← `(
    /-- `run` runs the program, `Program.run`. -/
    theorem $(root `run_eq) {$ft : _root_.Axle.StableHLO.FloatType} [_root_.Axle.RunsIn $ft] :
        $run (ft := $ft) = _root_.Axle.Program.run (ft := $ft) $(root `program) :=
      _root_.Axle.Program.runModule_modules $(root `program)))
  elabCommand (← `(
    /-- The StableHLO module that `run` runs. -/
    def $(root `stablehlo) {$ft : _root_.Axle.StableHLO.FloatType} [_root_.Axle.RunsIn $ft] :
        String :=
      _root_.Axle.Program.stablehlo (ft := $ft) $(root `program)))

/-- `@[jit] def f …`: `f`, and `f.program`, `f.run_computes`, `f.run_spec`,
`f.compiles`, `f.run` and `f.stablehlo`. -/
@[command_elab Lean.Parser.Command.declaration]
private def elabJitDecl : CommandElab := fun stx => do
  unless hasJit stx do throwUnsupportedSyntax
  jitDecl stx none

/-- Where `f` takes `∇` of a function with `|x|`, `Real.sqrt x` or `x / y`, `tac` proves that `x`,
or `y`, is never zero, for the goals `positivity` does not prove. -/
syntax (name := jitDifferentiable) declModifiers "def " declId optDeclSig declVal
  "differentiable_by " Lean.Parser.Tactic.tacticSeq : command

@[command_elab jitDifferentiable, inherit_doc jitDifferentiable]
private def elabJitDifferentiable : CommandElab := fun stx => do
  let decl := mkNode ``Lean.Parser.Command.declaration
    #[stx[0], mkNode ``Lean.Parser.Command.definition #[stx[1], stx[2], stx[3], stx[4], mkNullNode]]
  unless hasJit decl do
    throwErrorAt stx "`differentiable_by` is for definitions marked `@[jit]`"
  jitDecl decl (some stx[6])

end Axle.Reify
