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

/-- The axiom about the operation `o` of a compiled program: what it says `o` computes. -/
def opAxiom (o : Lean.Expr) : MetaM Lean.Expr := do
  let args := o.getAppArgs
  let fn (f : Lean.Expr) (table : List (Name × Name)) : MetaM Name := do
    let some ax := table.lookup f.constName! | throwError "no axiom for {f}"
    return ax
  match o.getAppFn.constName! with
  | ``StableHLO.Op.constant => return mkAppN (Lean.mkConst ``StableHLO.spec_constant) args
  | ``StableHLO.Op.iota => return mkAppN (Lean.mkConst ``StableHLO.spec_iota) args
  | ``StableHLO.Op.unary =>
    let ax ← fn args[0]! [(``StableHLO.UnaryFn.negate, ``StableHLO.spec_negate),
      (``StableHLO.UnaryFn.abs, ``StableHLO.spec_abs), (``StableHLO.UnaryFn.sqrt, ``StableHLO.spec_sqrt),
      (``StableHLO.UnaryFn.exponential, ``StableHLO.spec_exponential),
      (``StableHLO.UnaryFn.sign, ``StableHLO.spec_sign)]
    return mkAppN (Lean.mkConst ax) (args.extract 1 args.size)
  | ``StableHLO.Op.binary =>
    let ax ← fn args[0]! [(``StableHLO.BinaryFn.add, ``StableHLO.spec_add),
      (``StableHLO.BinaryFn.subtract, ``StableHLO.spec_subtract),
      (``StableHLO.BinaryFn.multiply, ``StableHLO.spec_multiply),
      (``StableHLO.BinaryFn.divide, ``StableHLO.spec_divide)]
    return mkAppN (Lean.mkConst ax) (args.extract 1 args.size)
  | ``StableHLO.Op.compare =>
    let ax ← fn args[0]! [(``StableHLO.CompareDir.eq, ``StableHLO.spec_compare_eq)]
    return mkAppN (Lean.mkConst ax) (args.extract 1 args.size)
  | ``StableHLO.Op.select => return mkAppN (Lean.mkConst ``StableHLO.spec_select) args
  | ``StableHLO.Op.broadcast => return mkAppN (Lean.mkConst ``StableHLO.spec_broadcast) args
  | ``StableHLO.Op.dotGeneral => return mkAppN (Lean.mkConst ``StableHLO.spec_dotGeneral) args
  | ``StableHLO.Op.transpose => return mkAppN (Lean.mkConst ``StableHLO.spec_transpose) args
  | ``StableHLO.Op.dynamicSlice => return mkAppN (Lean.mkConst ``StableHLO.spec_dynamicSlice) args
  | ``StableHLO.Op.reshape => return mkAppN (Lean.mkConst ``StableHLO.spec_reshape) args
  | c => throwError "no axiom for the operation {c}"

/-- A proof that each operation of the compiled program `p` computes its meaning (`Prog.SpecOK`),
from the axioms about those operations only. -/
def specOKProof : Nat → Lean.Expr → MetaM Lean.Expr
  | 0, _ => throwError "a compiled program too long to prove"
  | fuel + 1, p => do
  if p.isAppOf ``StableHLO.Prog.ret then return Lean.mkConst ``True.intro
  if p.isAppOf ``StableHLO.Prog.op then
    let args := p.getAppArgs
    let ha ← opAxiom args[4]!
    let hb ← specOKProof fuel args[6]!
    return mkApp4 (Lean.mkConst ``And.intro) (← inferType ha) (← inferType hb) ha hb
  if p.isAppOf ``StableHLO.Prog.loop then
    let args := p.getAppArgs
    let hs ← specOKProof fuel args[5]!
    let hb ← specOKProof fuel args[6]!
    return mkApp4 (Lean.mkConst ``And.intro) (← inferType hs) (← inferType hb) hs hb
  throwError "not a compiled program: {p}"

/-- `@[jit]` compiles a function of real numbers, vectors and matrices for XLA. -/
syntax (name := jitAttr) "jit" : attr

/-- `@[jit] def f …`: `f`, and `f.program`, `f.run_computes`, `f.run_spec`, `f.compiles`, `f.run`
and `f.stablehlo`. -/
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
    let (P, g, pf) ← reifyFn (← mkConstWithLevelParams declName)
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
      let generic := mkApp4 (Lean.mkConst ``Program.xla_eq) ins out ft prog
      let xlaEq ← try
          let compiled := mkApp4 (Lean.mkConst ``Program.compile) ins out ft prog
          let red ← withTransparency .all <| Meta.reduce compiled (skipTypes := false)
          unless red.isAppOfArity ``Option.some 2 do throwError "did not compile"
          let p := red.appArg!
          let hs ← specOKProof 1000000 p
          let hp ← mkExpectedTypeHint (← mkEqRefl compiled) (← mkEq compiled red)
          pure (mkAppN (Lean.mkConst ``Program.xla_eq_of) #[ins, out, ft, prog, p, hp, hs])
        catch _ => pure generic
      mkLambdaFVars #[ft] (← mkEqTrans xlaEq (Lean.mkConst (name `run_computes)))
    addDecl <| .thmDecl { name := name `run_spec, levelParams := [], type := runSpec, value := runSpecPf }
    addDocStringCore (name `run_spec)
      s!"**What runs computes `{declName}`**: in every float type, what `{declName}.run` returns is `{declName}`, on exact values. It rests on Axle's axioms, which `#print axioms` lists."
    let bound := mkApp3 (Lean.mkConst ``Program.Bound) (pTy.getArg! 0) (pTy.getArg! 1)
      (Lean.mkConst (name `program))
    unless ← withTransparency .all (isDefEq bound (Lean.mkConst ``Bool.true)) do
      throwError "`@[jit]` built a program for `{declName}` that does not compile: it reads a name it never binds, or has a loop of 2³¹ steps or more"
    let compilesPf := mkApp4 (Lean.mkConst ``Program.compile_isSome) (pTy.getArg! 0) (pTy.getArg! 1)
      (Lean.mkConst (name `program)) (← mkEqRefl (Lean.mkConst ``Bool.true))
    let compilesPf ← withLocalDeclD `ft ftTy fun ft => do mkLambdaFVars #[ft] (mkApp compilesPf ft)
    let compilesTy ← inferType compilesPf
    let compilesName := name `compiles
    addDecl <| .thmDecl { name := compilesName, levelParams := [], type := compilesTy, value := compilesPf }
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

end Axle.Reify
