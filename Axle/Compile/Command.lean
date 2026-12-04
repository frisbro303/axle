import Axle.Compile.Read
import Axle.Tensor

/-! # `@[axle]`, compiling a function

`@[axle] def f … := …` declares `f`, an ordinary Mathlib function of real numbers, vectors and
matrices, and compiles it for XLA. Besides `f` itself, it declares

* `f.hlo`, `f` as a term of StableHLO's primitives (`Axle/Trusted/Primitives.lean`);
* `f.hlo_eq`, the theorem that `f.hlo` is `f`, which Lean's kernel checks;
* `f.stablehlo`, the StableHLO module `f.hlo` lowers to (`Axle/Trusted/Lower.lean`), in each float
  type;
* `f.run`, which runs it on XLA.

That `f.run` computes `f.hlo` is Axle's assumption: each primitive lowers to a StableHLO operation
that computes it. -/

namespace Axle.Compile

open Lean Elab Command Meta Term

/-- `@[axle]` compiles a function of real numbers, vectors and matrices for XLA. -/
syntax (name := axleAttr) "axle" : attr

/-- Whether the declaration `stx` has the attribute `@[axle]`. -/
private def hasAxle (stx : Syntax) : Bool :=
  let attrsOpt := stx[0][1]
  !attrsOpt.isNone && attrsOpt[0][1].getSepArgs.any (·[1].getKind == ``axleAttr)

/-- `@[axle] def f …`: `f`, and `f.hlo`, `f.hlo_eq`, `f.stablehlo` and `f.run`. -/
@[command_elab Lean.Parser.Command.declaration]
private def elabAxleDecl : CommandElab := fun stx => do
  unless hasAxle stx do throwUnsupportedSyntax
  let mods := stx[0]
  let attrs := mods[1][0]
  let rest := attrs[1].getSepArgs.filter (·[1].getKind != ``axleAttr)
  let decl := stx[1]
  unless decl.getKind == ``Lean.Parser.Command.definition do
    throwErrorAt decl "`@[axle]` applies to definitions"
  let attrsOpt' := if rest.isEmpty then mkNullNode
    else mkNullNode #[attrs.setArg 1 (mkNullNode (mkSepArray rest (mkAtom ",")))]
  let nc := mkNullNode #[mkNode ``Lean.Parser.Command.noncomputable #[mkAtom "noncomputable"]]
  let errors := fun (log : MessageLog) => (log.toList.filter (·.severity == .error)).length
  let before := errors (← get).messages
  elabCommand (stx.setArg 0 ((mods.setArg 1 attrsOpt').setArg 4 nc))
  if errors (← get).messages > before then return
  let declName := (← getCurrNamespace) ++ decl[1][0].getId
  let name (s : Name) := declName ++ s
  let (ins, out, m32, m64) ← liftTermElabM do
    let f ← mkConstWithLevelParams declName
    let (ins, out, p, pf) ← readFn f
    let ty ← inferType f
    addDecl <| .defnDecl {
      name := name `hlo, levelParams := [], type := ty, value := p,
      hints := .abbrev, safety := .safe }
    addDocStringCore (name `hlo) s!"`{declName}` as a term of StableHLO's primitives."
    let eqTy ← mkEq (mkConst (name `hlo)) f
    try addDecl <| .thmDecl { name := name `hlo_eq, levelParams := [], type := eqTy, value := pf }
    catch ex => internal m!"Lean's kernel rejected it:{indentD ex.toMessageData}"
    addDocStringCore (name `hlo_eq) s!"`{declName}.hlo` is `{declName}`, checked by Lean's kernel."
    return (ins, out, ← HLO.lowerModule .f32 ins out p, ← HLO.lowerModule .f64 ins out p)
  let root (s : Name) := mkIdent (`_root_ ++ name s)
  let ft := mkIdent `ft
  elabCommand (← `(
    /-- The StableHLO module of the function, in each float type. -/
    def $(root `stablehlo) : _root_.Axle.HLO.FloatType → String
      | .f32 => $(Syntax.mkStrLit m32)
      | .f64 => $(Syntax.mkStrLit m64)))
  let xs := (List.range ins.length).toArray.map fun j => mkIdent (Name.mkSimple s!"x{j}")
  let binders ← (xs.zip ins.toArray).mapM fun (x, s) =>
    `(Lean.Parser.Term.bracketedBinderF| ($x : _root_.Axle.Tensor $(quote s) $ft))
  let tuple ← xs.foldrM (fun x acc => `(($x, $acc))) (← `(()))
  elabCommand (← `(
    /-- Run the function on XLA, in the float type of its tensors. -/
    def $(root `run) {$ft : _root_.Axle.HLO.FloatType} [_root_.Axle.RunsIn $ft] $binders* :
        IO (_root_.Axle.Tensor $(quote out) $ft) :=
      _root_.Axle.runModule (ins := $(quote ins)) $(quote out) $ft ($(root `stablehlo) $ft) $tuple))

end Axle.Compile
