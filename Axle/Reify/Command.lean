import Axle.Reify.Reify

/-! # `@[jit]`

`@[jit] def f … := …` declares `f`, an ordinary Mathlib function of real numbers, vectors and
matrices, and compiles it for XLA. Besides `f` itself, it declares

* `f.program`, the program the reifier builds from `f`;
* `f.run_computes`, the theorem that `f.program` computes `f`, which Lean's kernel checks;
* `f.run_spec`, the theorem that what `f.run` returns is `f`, which rests on Axle's axioms
  (`Axle/Trusted/Axioms.lean`);
* `f.compiles`, the theorem that `f.program` compiles in every float type, so `f.run` does not fail
  before reaching XLA;
* `f.run`, which runs `f.program` on XLA (`Program.run`, which runs the StableHLO that
  `Program.compile_meaning` proves computes the program);
* `f.stablehlo`, the StableHLO module `f.run` runs.

Lean cannot run a function of real numbers itself, so `f` is declared without compiling it for
Lean's runtime: `f.run` is how it runs. -/

namespace Axle.Reify

open Lean Elab Command Meta Term

/-- The axiom about a kind of operation, which proves that the kind is `OK`. -/
def kindAxiom (k : Name) : MetaM Name := do
  let table : List (Name × Name) :=
    [(``StableHLO.OpKind.constant, ``StableHLO.spec_constant),
     (``StableHLO.OpKind.iota, ``StableHLO.spec_iota),
     (``StableHLO.OpKind.negate, ``StableHLO.spec_negate),
     (``StableHLO.OpKind.abs, ``StableHLO.spec_abs),
     (``StableHLO.OpKind.sqrt, ``StableHLO.spec_sqrt),
     (``StableHLO.OpKind.exponential, ``StableHLO.spec_exponential),
     (``StableHLO.OpKind.sign, ``StableHLO.spec_sign),
     (``StableHLO.OpKind.add, ``StableHLO.spec_add),
     (``StableHLO.OpKind.subtract, ``StableHLO.spec_subtract),
     (``StableHLO.OpKind.multiply, ``StableHLO.spec_multiply),
     (``StableHLO.OpKind.divide, ``StableHLO.spec_divide),
     (``StableHLO.OpKind.compareEq, ``StableHLO.spec_compare_eq),
     (``StableHLO.OpKind.select, ``StableHLO.spec_select),
     (``StableHLO.OpKind.broadcast, ``StableHLO.spec_broadcast),
     (``StableHLO.OpKind.dotGeneral, ``StableHLO.spec_dotGeneral),
     (``StableHLO.OpKind.transpose, ``StableHLO.spec_transpose),
     (``StableHLO.OpKind.dynamicSlice, ``StableHLO.spec_dynamicSlice),
     (``StableHLO.OpKind.reshape, ``StableHLO.spec_reshape)]
  let some ax := table.lookup k | throwError "no axiom for the kind {k}"
  return ax

/-- `e` in weak head normal form, by Lean's kernel, which shares what it computes. Unfolding a
program in the elaborator recomputes every shared part, at a cost that grows exponentially with the
`let`s of a gradient. -/
def kernelWhnf (e : Lean.Expr) : MetaM Lean.Expr := do
  match Kernel.whnf (← getEnv) (← getLCtx) e with
  | .ok e => return e
  | .error ex => throwError "Lean's kernel failed to evaluate {e}: {ex.toMessageData {}}"

/-- The kinds in `ks` as the bits of a number, bit `i` for the `i`-th kind, so that the kernel
computes them as one literal. -/
def kindsMask (ks : List StableHLO.OpKind) : Nat :=
  ks.foldl (fun m k => m ||| (1 <<< k.ctorIdx)) 0

/-- The kinds in the list `ks`, as the names of their constructors, computed by the kernel. -/
def listKinds (ks : Lean.Expr) : MetaM (List Name) := do
  let .lit (.natVal m) ← kernelWhnf (mkApp (Lean.mkConst ``kindsMask) ks)
    | throwError "the kinds of a program did not evaluate to a number"
  let ctors := (← getConstInfoInduct ``StableHLO.OpKind).ctors
  return (ctors.zipIdx.filter fun (_, i) => m.testBit i).map (·.1)

/-- A proof that the kinds `ks` are `OK` (`KindsOK`), from their axioms only. -/
def kindsOKProof : List Name → MetaM Lean.Expr
  | [] => return Lean.mkConst ``KindsOK.nil
  | k :: ks => do
    let ksE ← mkListLit (Lean.mkConst ``StableHLO.OpKind) (ks.map Lean.mkConst)
    return mkApp4 (Lean.mkConst ``KindsOK.cons) (Lean.mkConst k) ksE
      (Lean.mkConst (← kindAxiom k)) (← kindsOKProof ks)

/-- `@[jit]` compiles a function of real numbers, vectors and matrices for XLA. -/
syntax (name := jitAttr) "jit" : attr

/-- Whether the declaration `stx` has the attribute `@[jit]`. -/
def hasJit (stx : Syntax) : Bool :=
  let attrsOpt := stx[0][1]
  !attrsOpt.isNone && attrsOpt[0][1].getSepArgs.any (·[1].getKind == ``jitAttr)

/-- `@[jit] def f …`, with `tactic` the proofs of `differentiable_by`, if any: `f`, and
`f.program`, `f.run_computes`, `f.run_spec`, `f.compiles`, `f.run` and `f.stablehlo`. -/
def jitDecl (stx : Syntax) (tactic : Option Syntax) : CommandElabM Unit := do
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
    let runSpec ← withLocalDeclD `ft ftTy fun ft => do
      let lhs := mkApp4 (Lean.mkConst ``Program.xla) (pTy.getArg! 0) (pTy.getArg! 1) ft (Lean.mkConst (name `program))
      mkForallFVars #[ft] (← mkEq lhs g)
    let runSpecPf ← withLocalDeclD `ft ftTy fun ft => do
      let (ins, out, prog) := (pTy.getArg! 0, pTy.getArg! 1, Lean.mkConst (name `program))
      let xlaEq ← try
          let body := mkApp3 (Lean.mkConst ``Program.body) ins out prog
          let ctx ← mkAppM ``List.map #[Lean.mkConst ``Kind.tensor, ins]
          let kindsE := mkApp3 (Lean.mkConst ``Body.kinds) ctx out body
          let ks ← listKinds kindsE
          let ksE ← mkListLit (Lean.mkConst ``StableHLO.OpKind) (ks.map Lean.mkConst)
          let hd ← kindsOKProof ks
          let containsE ← withLocalDeclD `k (Lean.mkConst ``StableHLO.OpKind) fun k => do
            mkLambdaFVars #[k] (← mkAppM ``List.contains #[ksE, k])
          let allE ← mkAppM ``List.all #[kindsE, containsE]
          let hall ← mkExpectedTypeHint (← mkEqRefl (Lean.mkConst ``Bool.true))
            (← mkEq allE (Lean.mkConst ``Bool.true))
          let hk ← mkAppM ``KindsOK.of_all #[hd, hall]
          pure (mkAppN (Lean.mkConst ``Program.xla_eq_kinds) #[ins, out, ft, prog, hk])
        catch ex => internal m!"the proof that XLA computes the program, from the axioms of its operations, failed:{indentD ex.toMessageData}"
      mkLambdaFVars #[ft] (← mkEqTrans xlaEq (Lean.mkConst (name `run_computes)))
    addDecl <| .thmDecl { name := name `run_spec, levelParams := [], type := runSpec, value := runSpecPf }
    addDocStringCore (name `run_spec)
      s!"**What runs computes `{declName}`**: in every float type, what `{declName}.run` returns is `{declName}`, on exact values. It rests on Axle's axioms, which `#print axioms` lists."
    let compilesPf := mkApp4 (Lean.mkConst ``Program.compile_isSome) (pTy.getArg! 0) (pTy.getArg! 1)
      (Lean.mkConst (name `program)) (← mkEqRefl (Lean.mkConst ``Bool.true))
    let compilesPf ← withLocalDeclD `ft ftTy fun ft => do mkLambdaFVars #[ft] (mkApp compilesPf ft)
    let compilesTy ← inferType compilesPf
    let compilesName := name `compiles
    try addDecl <| .thmDecl { name := compilesName, levelParams := [], type := compilesTy, value := compilesPf }
    catch _ => throwError "`@[jit]` built a program for `{declName}` that does not compile: it has a loop of 2³¹ steps or more"
    addDocStringCore compilesName
      s!"**`{declName}` compiles**: in every float type, `{declName}.program` compiles to StableHLO, so `{declName}.run` runs it rather than failing."
  let root (s : Name) := mkIdent (`_root_ ++ name s)
  let ft := mkIdent `ft
  elabCommand (← `(
    /-- Run on XLA: the StableHLO the program compiles to, which computes the function. -/
    def $(root `run) {$ft : _root_.Axle.StableHLO.FloatType} [_root_.Axle.RunsIn $ft] :=
      _root_.Axle.Program.run (ft := $ft) $(root `program)))
  elabCommand (← `(
    /-- The StableHLO module that `run` runs. -/
    def $(root `stablehlo) {$ft : _root_.Axle.StableHLO.FloatType} [_root_.Axle.RunsIn $ft] :
        String :=
      _root_.Axle.Program.stablehlo (ft := $ft) $(root `program)))

/-- `@[jit] def f …`: `f`, and `f.program`, `f.run_computes`, `f.run_spec`, `f.compiles`, `f.run`
and `f.stablehlo`. -/
@[command_elab Lean.Parser.Command.declaration]
def elabJitDecl : CommandElab := fun stx => do
  unless hasJit stx do throwUnsupportedSyntax
  jitDecl stx none

/-- Where `f` takes `∇` of a function with `|x|`, `Real.sqrt x` or `x / y`, `tac` proves that `x`,
or `y`, is never zero, for the goals `positivity` does not prove. -/
syntax (name := jitDifferentiable) declModifiers "def " declId optDeclSig declVal
  "differentiable_by " Lean.Parser.Tactic.tacticSeq : command

@[command_elab jitDifferentiable, inherit_doc jitDifferentiable]
def elabJitDifferentiable : CommandElab := fun stx => do
  let decl := mkNode ``Lean.Parser.Command.declaration
    #[stx[0], mkNode ``Lean.Parser.Command.definition #[stx[1], stx[2], stx[3], stx[4], mkNullNode]]
  unless hasJit decl do
    throwErrorAt stx "`differentiable_by` is for definitions marked `@[jit]`"
  jitDecl decl (some stx[6])

end Axle.Reify
