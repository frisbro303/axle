import Axle.Reify.Run
import Axle.Reify.Notation
import Axle.Reify.Grad

/-! # The reifier

`@[jit]` compiles a Mathlib function `f` of real numbers, vectors `Fin n → ℝ` and matrices
`Matrix (Fin m) (Fin n) ℝ`. The reifier walks `f`'s term and builds a traced program, one rule per
construct, together with a proof, assembled from the lemmas of `Axle.Reify.View`, that the traced
program is `f`. It does not search: each construct has one rule, tried in a fixed order, and a
construct without one is an error naming it. The reifier is not trusted: Lean's kernel checks the
proof it builds.

Inside `fun i j => …` and `∑ j, …`, terms depend on index variables. Such a term is reified as a
tensor over its indices: `M i j` is `M`, `M j i` its transpose, `v j` a vector repeated along `i`,
an expression without indices a number repeated, and arithmetic is entrywise. -/

namespace Axle.Reify

open Lean Meta Elab Term

/-- A name the program reads, with the Mathlib term it stands for and a proof that its value,
viewed, is that term. -/
structure Leaf where
  /-- The Mathlib term. -/
  term : Lean.Expr
  /-- The name (an `Ident`). -/
  name : Lean.Expr
  /-- Its proof, for the environment it was bound in; it holds in every later one. -/
  proof : Lean.Expr

/-- Where the reifier is: the environment of the program's names, and the names in scope. -/
structure Ctx where
  /-- The environment (`NEnv`). -/
  ρ : Lean.Expr
  /-- The names in scope. -/
  leaves : Array Leaf
  /-- Whether to inline `let` and squares rather than share them, as inside `∇`, whose backward
  pass is proven for programs without shared values. -/
  inline : Bool := false
  /-- The loop counters in scope: the variable, its name, and the number of steps. -/
  counters : Array (Lean.Expr × Lean.Expr × Nat) := #[]

/-- A reified term: its shape, the traced program, and the proof that the program's value,
viewed, is the term. -/
structure R where
  /-- The shape. -/
  dims : List Nat
  /-- The traced program. -/
  e : Lean.Expr
  /-- The proof. -/
  pf : Lean.Expr

/-- The reifier's monad: the context, and the next free local name. -/
abbrev M := ReaderT Ctx (StateRefT Nat TermElabM)

/-- A shape as a term. -/
def shapeE (ds : List Nat) : Lean.Expr := toExpr ds

/-- `view ((e.eval ρ)) = X`. -/
def viewEq (ρ : Lean.Expr) (ds : List Nat) (e X : Lean.Expr) : MetaM Lean.Expr := do
  let s := shapeE ds
  mkEq (mkApp2 (mkConst ``Value.view) s (mkApp3 (mkConst ``Axle.Expr.eval) ρ s e)) X

/-- The dimensions of a type: `ℝ`, `Fin n → …`, or `Matrix (Fin m) (Fin n) ℝ`. -/
def dimsOf (ty : Lean.Expr) (fuel : Nat := 8) : MetaM (Option (List Nat)) := do
  match fuel with
  | 0 => return none
  | fuel + 1 =>
  let ty ← whnfR (← instantiateMVars ty)
  if ty.isConstOf ``Real then return some []
  if ty.isAppOfArity ``Matrix 3 then
    let args := ty.getAppArgs
    let some m ← finDim args[0]! | return none
    let some n ← finDim args[1]! | return none
    unless (← whnfR args[2]!).isConstOf ``Real do return none
    return some [m, n]
  if let .forallE _ dom body _ := ty then
    if body.hasLooseBVars then return none
    let some d ← finDim dom | return none
    let some ds ← dimsOf body fuel | return none
    return some (d :: ds)
  return none
where
  finDim (t : Lean.Expr) : MetaM (Option Nat) := do
    let t ← whnfR t
    unless t.isAppOfArity ``Fin 1 do return none
    evalNat (t.getArg! 0) |>.run

/-- The dimensions of a term's type, or an error. -/
def dimsOfTerm (t : Lean.Expr) : MetaM (List Nat) := do
  let ty ← inferType t
  match ← dimsOf ty with
  | some ds => return ds
  | none => throwError "Axle cannot compile a term of type{indentExpr ty}\nonly real numbers, vectors `Fin n → ℝ` and matrices `Matrix (Fin m) (Fin n) ℝ` are supported"

/-- A proof `h : view (e.eval ρ) = A`, restated as `view (e.eval ρ) = X` for a term `X` that is
`A` by definition. -/
def restate (ds : List Nat) (e pf X : Lean.Expr) : M Lean.Expr := do
  let ty ← viewEq (← read).ρ ds e X
  mkExpectedTypeHint pf ty

/-- A numeral: `0`, `1`, `n`, or a decimal such as `0.5`. -/
def reifyNumeral (b : Lean.Expr) : M (Option R) := do
  let ρ := (← read).ρ
  unless (← whnfR (← inferType b)).isConstOf ``Real do return none
  if b.isAppOfArity ``OfNat.ofNat 3 then
    let some n ← (evalNat (b.getArg! 1)).run | return none
    let (q, pf) ← match n with
      | 0 => pure (← mkAppOptM ``OfNat.ofNat #[mkConst ``Rat, mkRawNatLit 0, none],
          mkApp (mkConst ``cst_zero) ρ)
      | 1 => pure (← mkAppOptM ``OfNat.ofNat #[mkConst ``Rat, mkRawNatLit 1, none],
          mkApp (mkConst ``cst_one) ρ)
      | _ => do
        let pf ← mkAppOptM ``cst_nat #[ρ, mkRawNatLit n, none]
        pure (← mkAppOptM ``OfNat.ofNat #[mkConst ``Rat, mkRawNatLit n, none], pf)
    let e := mkApp (mkConst ``cst) q
    return some ⟨[], e, ← restate [] e pf b⟩
  if b.isAppOfArity ``OfScientific.ofScientific 5 then
    let (m, sgn, ex) := (b.getArg! 2, b.getArg! 3, b.getArg! 4)
    let q ← mkAppOptM ``OfScientific.ofScientific #[mkConst ``Rat, none, m, sgn, ex]
    let e := mkApp (mkConst ``cst) q
    let pf := mkApp4 (mkConst ``cst_sci) ρ m sgn ex
    return some ⟨[], e, ← restate [] e pf b⟩
  return none

/-- The traced program of an entrywise function of one tensor. -/
def unFn? (t : Lean.Expr) : Option (Name × Lean.Expr) :=
  if t.isAppOfArity ``Real.exp 1 then some (``StableHLO.UnaryFn.exponential, t.getArg! 0)
  else if t.isAppOfArity ``Real.sqrt 1 then some (``StableHLO.UnaryFn.sqrt, t.getArg! 0)
  else if t.isAppOfArity ``abs 4 then some (``StableHLO.UnaryFn.abs, t.getArg! 3)
  else if t.isAppOfArity ``Neg.neg 3 then some (``StableHLO.UnaryFn.negate, t.getArg! 2)
  else none

/-- The traced program of an entrywise function of two tensors. -/
def binFn? (t : Lean.Expr) : Option (Name × Lean.Expr × Lean.Expr) :=
  if t.isAppOfArity ``HAdd.hAdd 6 then some (``StableHLO.BinaryFn.add, t.getArg! 4, t.getArg! 5)
  else if t.isAppOfArity ``HSub.hSub 6 then some (``StableHLO.BinaryFn.subtract, t.getArg! 4, t.getArg! 5)
  else if t.isAppOfArity ``HMul.hMul 6 then some (``StableHLO.BinaryFn.multiply, t.getArg! 4, t.getArg! 5)
  else if t.isAppOfArity ``HDiv.hDiv 6 then some (``StableHLO.BinaryFn.divide, t.getArg! 4, t.getArg! 5)
  else none

/-- Whether a constant may be unfolded: one of the user's, not Lean's or Mathlib's. -/
def unfoldable (c : Name) : MetaM Bool := do
  if c == ``Axle.normSq then return true
  let env ← getEnv
  match env.getModuleIdxFor? c with
  | none => return true
  | some idx =>
    let mod := env.header.moduleNames[idx.toNat]!
    let root := mod.getRoot
    return !([`Init, `Std, `Lean, `Mathlib, `Batteries, `Aesop, `Qq, `Axle].contains root)

/-- `fun Γ => b`. -/
def lam (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : MetaM Lean.Expr :=
  mkLambdaFVars (Γ.map (·.1)) b

/-- A fresh local name. -/
def freshName : M Lean.Expr := do
  let k ← modifyGet fun k => (k, k + 1)
  return mkApp (mkConst ``Ident.local) (mkNatLit k)

/-- Unfold one of the user's definitions at the head of `t`. -/
def unfold? (t : Lean.Expr) : M (Option Lean.Expr) := do
  let .const c _ := t.getAppFn | return none
  unless ← unfoldable c do return none
  let some t' ← unfoldDefinition? t | return none
  return some t'.headBeta

mutual

/-- Reify `b`, a real number depending on the index variables `Γ`, as a tensor over `Γ`. -/
def reify (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M R := do
  match fuel with
  | 0 => throwError "Axle cannot compile a term this deep"
  | fuel + 1 =>
  let b ← instantiateMVars b
  let ds := Γ.toList.map (·.2)
  let target ← lam Γ b
  if !Γ.isEmpty && !Γ.any (fun (i, _) => b.containsFVar i.fvarId!) then
    let r ← reifyClosed fuel b
    match ds with
    | [n] =>
      let e := mkApp2 (mkConst ``bc1) (mkNatLit n) r.e
      let pf ← mkAppOptM ``bc1_view #[(← read).ρ, mkNatLit n, r.e, b, r.pf]
      return ⟨ds, e, ← restate ds e pf target⟩
    | [m, n] =>
      let e := mkApp3 (mkConst ``bc2) (mkNatLit m) (mkNatLit n) r.e
      let pf ← mkAppOptM ``bc2_view #[(← read).ρ, mkNatLit m, mkNatLit n, r.e, b, r.pf]
      return ⟨ds, e, ← restate ds e pf target⟩
    | _ => throwError "Axle supports at most two index variables"
  if Γ.isEmpty then
    if let some r ← reifyStructural fuel b then return r
  if let some r ← reifyNumeral b then return r
  if b.isAppOfArity ``HPow.hPow 6 then
    if (← evalNat (b.getArg! 5) |>.run) == some 2 then
      let r ← reify fuel Γ (b.getArg! 4)
      if (← read).inline then
        let e := mkApp4 (mkConst ``bin) (shapeE ds) (mkConst ``StableHLO.BinaryFn.multiply) r.e r.e
        let pf ← mkAppM ``square_dup_view #[(← read).ρ, r.e, ← lam Γ (b.getArg! 4), r.pf]
        return ⟨ds, e, ← restate ds e pf target⟩
      let k ← freshName
      let e := mkApp3 (mkConst ``sq) (shapeE ds) k r.e
      let pf ← mkAppM ``square_view #[(← read).ρ, k, r.e, ← lam Γ (b.getArg! 4), r.pf]
      return ⟨ds, e, ← restate ds e pf target⟩
  if let some (f, x) := unFn? b then
    let r ← reify fuel Γ x
    let s := shapeE ds
    let e := mkApp3 (mkConst ``un) s (mkConst f) r.e
    let pf ← mkAppM ``unary_view #[(← read).ρ, mkConst f, r.e, ← lam Γ x, r.pf]
    return ⟨ds, e, ← restate ds e pf target⟩
  if let some (f, x, y) := binFn? b then
    let rx ← reify fuel Γ x
    let ry ← reify fuel Γ y
    let s := shapeE ds
    let e := mkApp4 (mkConst ``bin) s (mkConst f) rx.e ry.e
    let pf ← mkAppM ``binary_view
      #[(← read).ρ, mkConst f, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
    return ⟨ds, e, ← restate ds e pf target⟩
  if b.isAppOfArity ``Finset.sum 5 then
    let body := b.getArg! 4
    let idxTy ← whnfR (b.getArg! 0)
    let some k ← (if idxTy.isAppOfArity ``Fin 1 then evalNat (idxTy.getArg! 0) |>.run
      else pure none) | throwError "Axle supports sums over `Fin n` only:{indentExpr b}"
    unless (b.getArg! 3).isAppOf ``Finset.univ do
      throwError "Axle supports sums over all of `Fin n` only:{indentExpr b}"
    return ← withLocalDeclD `j idxTy fun j => do
      let r ← reify fuel (Γ.push (j, k)) (body.beta #[j]).headBeta
      match ds with
      | [] =>
        let e := mkApp2 (mkConst ``sum0) (mkNatLit k) r.e
        let pf ← mkAppM ``sum0_view #[(← read).ρ, r.e, ← lam #[(j, k)] (body.beta #[j]), r.pf]
        return ⟨ds, e, ← restate ds e pf target⟩
      | [m] =>
        let e := mkApp3 (mkConst ``sum1) (mkNatLit m) (mkNatLit k) r.e
        let pf ← mkAppM ``sum1_view
          #[(← read).ρ, r.e, ← lam (Γ.push (j, k)) (body.beta #[j]), r.pf]
        return ⟨ds, e, ← restate ds e pf target⟩
      | _ => throwError "Axle supports at most two index variables"
  if let some r ← reifyIndexed fuel Γ b then return r
  if let some b' ← unfold? b then return ← reify fuel Γ b'
  throwError "Axle cannot compile{indentExpr b}"

/-- `T i j …`, a tensor without index variables applied to index variables. -/
def reifyIndexed (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M (Option R) := do
  match fuel with
  | 0 => throwError "Axle cannot compile a term this deep"
  | fuel + 1 =>
  let args := b.getAppArgs
  let k := (args.reverse.takeWhile fun a => Γ.any fun (i, _) => a == i).size
  if k == 0 then return none
  let T := mkAppN b.getAppFn (args.extract 0 (args.size - k))
  if Γ.any fun (i, _) => T.containsFVar i.fvarId! then return none
  let idx := (args.extract (args.size - k) args.size).toList.map fun a =>
    (Γ.findIdx? fun (i, _) => a == i).getD 0
  let ds := Γ.toList.map (·.2)
  let target ← lam Γ b
  let r ← reifyClosed fuel T
  let ρ := (← read).ρ
  match ds.length, idx with
  | 1, [0] | 2, [0, 1] => return some ⟨ds, r.e, ← restate ds r.e r.pf target⟩
  | 2, [1, 0] =>
    let e := mkApp3 (mkConst ``tr) (mkNatLit r.dims[0]!) (mkNatLit r.dims[1]!) r.e
    let pf ← mkAppM ``transpose_view #[ρ, r.e, T, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  | 2, [1] =>
    let e := mkApp3 (mkConst ``rows) (mkNatLit ds[0]!) (mkNatLit ds[1]!) r.e
    let pf ← mkAppOptM ``rows_view #[ρ, mkNatLit ds[0]!, none, r.e, T, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  | 2, [0] =>
    let e := mkApp3 (mkConst ``cols) (mkNatLit ds[0]!) (mkNatLit ds[1]!) r.e
    let pf ← mkAppOptM ``cols_view #[ρ, none, mkNatLit ds[1]!, r.e, T, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  | _, _ => throwError "Axle supports `M i j`, `M j i`, `v i` and `v j` for index variables `i`, `j` only:{indentExpr b}"

/-- Reify a term without index variables: a real number, vector or matrix. -/
def reifyClosed (fuel : Nat) (t : Lean.Expr) : M R := do
  match fuel with
  | 0 => throwError "Axle cannot compile a term this deep"
  | fuel + 1 =>
  if let some r ← reifyStructural fuel t then return r
  let ds ← dimsOfTerm t
  if ds.isEmpty then return ← reify fuel #[] t
  let t' ← if t.isAppOfArity ``DFunLike.coe 6 && (t.getArg! 4).isConstOf ``Matrix.of
    then pure (t.getArg! 5) else pure t
  let finTy (d : Nat) := mkApp (mkConst ``Fin) (mkNatLit d)
  let opened : M R := match ds with
    | [n] => withLocalDeclD `i (finTy n) fun i => do
      let r ← reify fuel #[(i, n)] (mkApp t' i).headBeta
      return ⟨r.dims, r.e, ← restate r.dims r.e r.pf t⟩
    | [m, n] => withLocalDeclD `i (finTy m) fun i => withLocalDeclD `j (finTy n) fun j => do
      let r ← reify fuel #[(i, m), (j, n)] (mkApp2 t' i j).headBeta
      return ⟨r.dims, r.e, ← restate r.dims r.e r.pf t⟩
    | _ => throwError "Axle supports vectors and matrices only:{indentExpr t}"
  if t'.isLambda || t'.isFVar || t'.isApp then
    if let some t'' ← unfold? t' then return ← reifyClosed fuel t''
    if t'.isLambda then return ← opened
  throwError "Axle cannot compile{indentExpr t}"

/-- The constructs on whole tensors: names, `let`, and Mathlib's operations on vectors and
matrices. -/
def reifyStructural (fuel : Nat) (t : Lean.Expr) : M (Option R) := do
  match fuel with
  | 0 => throwError "Axle cannot compile a term this deep"
  | fuel + 1 =>
  let ctx ← read
  let ρ := ctx.ρ
  for leaf in ctx.leaves do
    if leaf.term == t then
      let ds ← dimsOfTerm t
      let e := mkApp2 (mkConst ``Axle.Expr.arg) (shapeE ds) leaf.name
      return some ⟨ds, e, ← restate ds e leaf.proof t⟩
  if t.isApp then
    let c := t.appArg!
    if let some (_, k, m) := ctx.counters.find? fun (i, _, _) => i == c then
      let T := t.appFn!
      unless T.containsFVar c.fvarId! do
        let rT ← reifyClosed fuel T
        let d :: rest := rT.dims
          | throwError "Axle cannot compile{indentExpr t}"
        unless d == m do
          throwError "Axle reads entry `{c}` of an array at a loop counter only if the array has as many entries as the loop has steps:{indentExpr t}"
        let e := mkApp4 (mkConst ``Axle.Expr.index) (mkNatLit d) (shapeE rest) rT.e k
        let iv := mkApp2 (mkConst ``Fin.val) (mkNatLit m) c
        let hk ← mkExpectedTypeHint (← mkEqRefl iv) (← mkEq (mkApp2 (mkConst ``NEnv.ctr) ρ k) iv)
        let pf := mkAppN (mkConst ``index_view) #[ρ, mkNatLit d, shapeE rest, rT.e, k, T, c, rT.pf, hk]
        return some ⟨rest, e, ← restate rest e pf t⟩
  if t.isAppOfArity ``Fin.foldl 4 || t.isAppOfArity ``Nat.iterate 4 then
    let isFold := t.isAppOfArity ``Fin.foldl 4
    let (nE, f, x0) := if isFold then (t.getArg! 1, t.getArg! 2, t.getArg! 3)
      else (t.getArg! 2, t.getArg! 1, t.getArg! 3)
    let some n ← (evalNat nE).run
      | throwError "Axle needs the number of steps of a loop to be a number:{indentExpr t}"
    let r0 ← reifyClosed fuel x0
    let s := shapeE r0.dims
    let k ← freshName
    let (step, hstep) ← withLocalDeclD `u (mkApp (mkConst ``Value) s) fun u =>
      withLocalDeclD `i (mkApp (mkConst ``Fin) (mkNatLit n)) fun i => do
        let x := mkApp2 (mkConst ``Value.view) s u
        let ρc := mkApp3 (mkConst ``NEnv.setCtr) ρ k (mkApp2 (mkConst ``Fin.val) (mkNatLit n) i)
        let ρ' := mkApp4 (mkConst ``NEnv.set) ρc s k u
        let leaf : Leaf := ⟨x, k, ← mkEqRefl x⟩
        let body := if isFold then (mkApp2 f x i).headBeta else (mkApp f x).headBeta
        let ctr := (i, k, n)
        let rb ← withReader
          (fun c => { c with ρ := ρ', leaves := c.leaves.push leaf, counters := c.counters.push ctr })
          (reifyClosed fuel body)
        unless rb.dims == r0.dims do
          throwError "Axle needs each step of a loop to keep the shape of its state:{indentExpr t}"
        if rb.e.containsFVar u.fvarId! || rb.e.containsFVar i.fvarId! then
          throwError "Axle cannot compile{indentExpr t}"
        return (rb.e, ← mkLambdaFVars #[u, i] rb.pf)
    let e := mkApp5 (mkConst ``Axle.Expr.loop) s (mkNatLit n) k r0.e step
    let rule := if isFold then ``loop_view else ``iterate_view
    let pf := mkAppN (mkConst rule) #[ρ, s, mkNatLit n, k, r0.e, step, x0, f, r0.pf, hstep]
    return some ⟨r0.dims, e, ← restate r0.dims e pf t⟩
  if let .letE _ _ v body _ := t then
    if ctx.inline then
      let r ← reifyClosed fuel (body.instantiate1 v)
      return some ⟨r.dims, r.e, ← restate r.dims r.e r.pf t⟩
  if let .letE n ty v body _ := t then
    let rv ← reifyClosed fuel v
    let name ← freshName
    let ρ' := mkApp4 (mkConst ``NEnv.set) ρ (shapeE rv.dims) name
      (mkApp3 (mkConst ``Axle.Expr.eval) ρ (shapeE rv.dims) rv.e)
    let argE := mkApp2 (mkConst ``Axle.Expr.arg) (shapeE rv.dims) name
    return some (← withLocalDeclD n ty fun y => do
      let hyTy ← viewEq ρ' rv.dims argE y
      withLocalDeclD `h hyTy fun hy => do
        let rb ← withReader (fun c => { c with ρ := ρ', leaves := c.leaves.push ⟨y, name, hy⟩ })
          (reifyClosed fuel (body.instantiate1 y))
        let hv ← mkExpectedTypeHint rv.pf (← viewEq ρ' rv.dims argE v)
        let pfB := (← mkLambdaFVars #[y, hy] rb.pf).beta #[v, hv]
        let e := mkApp5 (mkConst ``Axle.Expr.share) (shapeE rb.dims) (shapeE rv.dims) name rv.e rb.e
        let pf ← mkAppM ``share_view #[ρ, name, rv.e, rb.e, body.instantiate1 v, pfB]
        return ⟨rb.dims, e, ← restate rb.dims e pf t⟩)
  if t.isAppOfArity ``Axle.nabla 3 then
    let φ := t.getArg! 1
    let x := t.getArg! 2
    let rx ← reifyClosed fuel x
    let [n] := rx.dims | throwError "Axle supports `∇` of functions of a vector only:{indentExpr t}"
    let k ← freshName
    let vecTy := mkApp (mkConst ``Value) (shapeE [n])
    let (b, hb) ← withLocalDeclD `u vecTy fun u => do
      let w := mkApp2 (mkConst ``Value.view) (shapeE [n]) u
      let ρu := mkApp4 (mkConst ``NEnv.set) ρ (shapeE [n]) k u
      let leaf : Leaf := ⟨w, k, ← mkEqRefl w⟩
      let rb ← withReader (fun c => { c with ρ := ρu, leaves := c.leaves.push leaf, inline := true })
        (reifyClosed fuel (mkApp φ w).headBeta)
      unless rb.dims.isEmpty do
        throwError "Axle supports `∇` of functions to real numbers only:{indentExpr t}"
      if rb.e.containsFVar u.fvarId! then
        throwError "Axle cannot differentiate{indentExpr t}"
      return (rb.e, ← mkLambdaFVars #[u] rb.pf)
    let gradable := mkApp2 (mkConst ``Gradable) (shapeE []) b
    let gv ← withTransparency .all <| whnf gradable
    unless gv.isConstOf ``Bool.true do
      throwError "Axle can differentiate only functions without `|·|`, `Real.sqrt`, division by a non-constant, or loops:{indentExpr t}"
    let hg ← mkExpectedTypeHint (← mkEqRefl (mkConst ``Bool.true))
      (← mkEq gradable (mkConst ``Bool.true))
    let e := mkApp4 (mkConst ``gradE) (mkNatLit n) k rx.e b
    let pf := mkAppN (mkConst ``grad_view) #[ρ, mkNatLit n, k, rx.e, b, x, φ, rx.pf, hb, hg]
    return some ⟨[n], e, ← restate [n] e pf t⟩
  let some ds ← dimsOf (← inferType t) | return none
  if ds.isEmpty then
    if t.isAppOfArity ``dotProduct 7 then
      let rv ← reifyClosed fuel (t.getArg! 5)
      let rw ← reifyClosed fuel (t.getArg! 6)
      let e := mkApp3 (mkConst ``dt) (mkNatLit rv.dims[0]!) rv.e rw.e
      let pf ← mkAppM ``dot_view #[ρ, rv.e, rw.e, t.getArg! 5, t.getArg! 6, rv.pf, rw.pf]
      return some ⟨[], e, ← restate [] e pf t⟩
    return none
  let tyHead := (← whnfR (← inferType t)).getAppFn
  let isMatrix := tyHead.isConstOf ``Matrix
  let isZero ← if t.isAppOfArity ``OfNat.ofNat 3 then
      pure ((← evalNat (t.getArg! 1) |>.run) == some 0)
    else pure (t.isAppOfArity ``Zero.zero 2)
  if isZero then
    let zero := mkApp (mkConst ``cst) (← mkAppOptM ``OfNat.ofNat #[mkConst ``Rat, mkRawNatLit 0, none])
    let pz := mkApp (mkConst ``cst_zero) ρ
    let zR ← mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none]
    match ds with
    | [n] =>
      let e := mkApp2 (mkConst ``bc1) (mkNatLit n) zero
      let pf ← mkAppOptM ``bc1_view #[ρ, mkNatLit n, zero, zR, pz]
      return some ⟨ds, e, ← restate ds e pf t⟩
    | [m, n] =>
      let e := mkApp3 (mkConst ``bc2) (mkNatLit m) (mkNatLit n) zero
      let pf ← mkAppOptM ``bc2_view #[ρ, mkNatLit m, mkNatLit n, zero, zR, pz]
      return some ⟨ds, e, ← restate ds e pf t⟩
    | _ => pure ()
  let matVec ← if t.isAppOfArity ``HMul.hMul 6 && !isMatrix then
      pure ((← whnfR (t.getArg! 0)).getAppFn.isConstOf ``Matrix)
    else pure false
  if matVec then
    let ra ← reifyClosed fuel (t.getArg! 4)
    let rv ← reifyClosed fuel (t.getArg! 5)
    let e := mkApp4 (mkConst ``mv) (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!) ra.e rv.e
    let pf ← mkAppM ``mulVec_view #[ρ, ra.e, rv.e, t.getArg! 4, t.getArg! 5, ra.pf, rv.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``HMul.hMul 6 && isMatrix then
    let ra ← reifyClosed fuel (t.getArg! 4)
    let rb ← reifyClosed fuel (t.getArg! 5)
    let e := mkApp5 (mkConst ``mm) (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!)
      (mkNatLit rb.dims[1]!) ra.e rb.e
    let pf ← mkAppM ``matmul_view #[ρ, ra.e, rb.e, t.getArg! 4, t.getArg! 5, ra.pf, rb.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``HSMul.hSMul 6 then
    let rc ← reifyClosed fuel (t.getArg! 4)
    let rv ← reifyClosed fuel (t.getArg! 5)
    let bc ← match ds with
      | [n] => pure (mkApp2 (mkConst ``bc1) (mkNatLit n) rc.e,
          ← mkAppOptM ``bc1_view #[ρ, mkNatLit n, rc.e, t.getArg! 4, rc.pf])
      | [m, n] => pure (mkApp3 (mkConst ``bc2) (mkNatLit m) (mkNatLit n) rc.e,
          ← mkAppOptM ``bc2_view #[ρ, mkNatLit m, mkNatLit n, rc.e, t.getArg! 4, rc.pf])
      | _ => throwError "Axle cannot compile{indentExpr t}"
    let e := mkApp4 (mkConst ``bin) (shapeE ds) (mkConst ``StableHLO.BinaryFn.multiply) bc.1 rv.e
    let pf ← mkAppM ``binary_view
      #[ρ, mkConst ``StableHLO.BinaryFn.multiply, bc.1, rv.e, ← inferType bc.2 >>= fun ty => pure (ty.getArg! 2), t.getArg! 5, bc.2, rv.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if let some (f, x, y) := binFn? t then
    let rx ← reifyClosed fuel x
    let ry ← reifyClosed fuel y
    let e := mkApp4 (mkConst ``bin) (shapeE ds) (mkConst f) rx.e ry.e
    let pf ← mkAppM ``binary_view #[ρ, mkConst f, rx.e, ry.e, x, y, rx.pf, ry.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Neg.neg 3 then
    let rx ← reifyClosed fuel (t.getArg! 2)
    let e := mkApp3 (mkConst ``un) (shapeE ds) (mkConst ``StableHLO.UnaryFn.negate) rx.e
    let pf ← mkAppM ``unary_view #[ρ, mkConst ``StableHLO.UnaryFn.negate, rx.e, t.getArg! 2, rx.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Matrix.transpose 4 then
    let ra ← reifyClosed fuel (t.getArg! 3)
    let e := mkApp3 (mkConst ``tr) (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!) ra.e
    let pf ← mkAppM ``transpose_view #[ρ, ra.e, t.getArg! 3, ra.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Matrix.mulVec 7 then
    let ra ← reifyClosed fuel (t.getArg! 5)
    let rv ← reifyClosed fuel (t.getArg! 6)
    let e := mkApp4 (mkConst ``mv) (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!) ra.e rv.e
    let pf ← mkAppM ``mulVec_view #[ρ, ra.e, rv.e, t.getArg! 5, t.getArg! 6, ra.pf, rv.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  let isOne ← if t.isAppOfArity ``OfNat.ofNat 3 then
      pure ((← evalNat (t.getArg! 1) |>.run) == some 1)
    else pure (t.isAppOfArity ``One.one 2)
  if isMatrix && isOne then
    match ds with
    | [m, n] =>
      unless m == n do return none
      let e := mkApp (mkConst ``Reify.eye) (mkNatLit n)
      let pf := mkApp2 (mkConst ``eye_view) ρ (mkNatLit n)
      return some ⟨ds, e, ← restate ds e pf t⟩
    | _ => return none
  return none

end

/-- `Values ins`, component by component: `xs.1`, `xs.2.1`, … -/
def components (xs : Lean.Expr) : List (List Nat) → List Lean.Expr
  | [] => []
  | s :: rest =>
    let fst := mkApp3 (mkConst ``Prod.fst [Level.zero, Level.zero])
      (mkApp (mkConst ``Value) (shapeE s)) (mkApp (mkConst ``Values) (toExpr rest)) xs
    let snd := mkApp3 (mkConst ``Prod.snd [Level.zero, Level.zero])
      (mkApp (mkConst ``Value) (shapeE s)) (mkApp (mkConst ``Values) (toExpr rest)) xs
    fst :: components snd rest

/-- The shapes of a function's arguments, as many as are tensors, and of its result. -/
def arity (ty : Lean.Expr) (acc : List (List Nat)) (fuel : Nat := 64) :
    MetaM (List (List Nat) × List Nat) := do
  match fuel with
  | 0 => throwError "Axle cannot compile a function of so many arguments"
  | fuel + 1 =>
  let ty ← whnfR ty
  if let .forallE _ dom body _ := ty then
    if !body.hasLooseBVars then
      if let some ds ← dimsOf dom then
        return ← arity body (acc ++ [ds]) fuel
  match ← dimsOf ty with
  | some out => return (acc, out)
  | none => throwError "Axle cannot compile a function to{indentExpr ty}"

/-- Bind each input's view, `x := xs.1.view`, under the name of the function's parameter, so that
messages show the user's names. -/
def withViews {α : Type} : List (Name × Lean.Expr) → Array Lean.Expr →
    (Array Lean.Expr → TermElabM α) → TermElabM α
  | [], acc, k => k acc
  | (n, v) :: rest, acc, k => do
    withLetDecl n (← inferType v) v fun x => withViews rest (acc.push x) k

/-- Reify the function `f`: its traced program `tf`, its meaning on exact values `g`, and a
proof of `meaning tf = g`. -/
def reifyFn (f : Lean.Expr) : TermElabM (Lean.Expr × Lean.Expr × Lean.Expr) := do
  let (ins, out) ← arity (← inferType f) []
  let insE : Lean.Expr := toExpr ins
  let valuesTy := mkApp (mkConst ``Values) insE
  let names ← forallBoundedTelescope (← inferType f) ins.length fun xs _ =>
    xs.toList.mapM fun x => x.fvarId!.getUserName
  withLocalDeclD `xs valuesTy fun xs => do
    let comps := components xs ins
    let views := (comps.zip ins).map fun (c, s) => mkApp2 (mkConst ``Value.view) (shapeE s) c
    let ρ := mkApp3 (mkConst ``inputEnv) insE (mkNatLit 0) xs
    withViews (names.zip views) #[] fun params => do
    let body := (mkAppN f params).headBeta
    let leaves ← (params.zip (List.range ins.length).toArray).mapM fun (term, k) => do
      let name := mkApp (mkConst ``Ident.input) (mkNatLit k)
      return ({ term, name, proof := ← mkEqRefl term } : Leaf)
    let r ← (reifyClosed 100000 body).run { ρ, leaves } |>.run' 0
    let tf ← ins.foldr (fun s acc => do
        let tracer := mkApp (mkConst ``Tracer) (shapeE s)
        return Lean.mkLambda `x .default tracer (← acc))
      (pure r.e)
    let B ← mkLambdaFVars #[xs] (← mkLetFVars params body)
    let h ← mkLambdaFVars #[xs] (← mkLetFVars params r.pf)
    let pf ← mkAppOptM ``meaning_eq #[← inferType tf, insE, shapeE out, none, tf, B, h]
    let g ← mkAppOptM ``ValueFn.curry #[mkApp (mkConst ``Value) (shapeE out), insE,
      ← withLocalDeclD `ys valuesTy fun ys => do
        mkLambdaFVars #[ys] (mkApp2 (mkConst ``Value.ofView) (shapeE out) (B.beta #[ys]))]
    return (tf, g, pf)

end Axle.Reify
