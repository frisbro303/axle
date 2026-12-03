import Axle.Reify.Structural
import Axle.Reify.Indexed

/-! # The reifier

`@[jit]` compiles a Mathlib function `f` of real numbers, vectors `Fin n → ℝ` and matrices
`Matrix (Fin m) (Fin n) ℝ`. The reifier walks `f`'s term and builds a program, one rule per
construct, together with a proof, assembled from the lemmas of `Axle.Reify.Rules`, that the
program is `f`. It does not search: each construct has one rule, tried in a fixed order, and a
construct without one is an error naming it. The reifier is not trusted: Lean's kernel checks the
proof it builds.

Inside `fun i j => …` and `∑ j, …`, terms depend on index variables. Such a term is reified as a
tensor over its indices: `M i j` is `M`, `M j i` its transpose, `v j` a vector repeated along `i`,
an expression without indices a number repeated, and arithmetic is entrywise. -/

namespace Axle.Reify

open Lean Meta Elab Term

mutual

/-- Reify `b`, a real number depending on the index variables `Γ`, as a tensor over `Γ`. -/
def reify (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M Reified := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a term this deep"
  | fuel + 1 =>
  let b ← instantiateMVars b
  let rec' : Rec := ⟨reifyClosed fuel, reify fuel, reifyAny fuel⟩
  let ds := Γ.toList.map (·.2)
  if !Γ.isEmpty && !Γ.any (fun (i, _) => b.containsFVar i.fvarId!) then
    let r ← reifyClosed fuel b
    let e := mkApp3 (mkConst ``broadcastScalar) (← ctxE) (shapeE ds) r.e
    let pf := mkAppN (mkConst ``broadcastScalar_view) #[← ctxE, (← read).ρ, shapeE ds, r.e, b, r.pf]
    return ⟨ds, e, ← restate ds e pf (← lam Γ b)⟩
  if Γ.isEmpty then
    if let some r ← reifyStructural fuel b then return r
  if let some r ← reifyNumeral b then return r
  if let some r ← scalarRule rec' Γ b then return r
  if let some r ← indexedRule rec' Γ b then return r
  if let some r ← appliedRule rec' Γ b then return r
  if let some r ← batchedDotRule rec' Γ b then return r
  if let some b' ← unfold? b then return ← reify fuel Γ b'
  unsupported m!"Axle cannot compile{indentExpr b}"

/-- A term of any shape under the index variables `Γ`. -/
def reifyAny (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M Reified := do
  match ← dimsOf (← inferType b) with
  | some [] => reify fuel Γ b
  | some bd => reifyT fuel Γ b bd
  | none => discard <| dimsOfTerm b; unsupported m!"Axle cannot compile{indentExpr b}"

/-- **A tensor-valued term `b` under the index variables `Γ`**, such as the body of `⊞ b => A b * B b`.
It is a tensor of shape `ds ++ bd`, for the dimensions `ds` of `Γ` and `bd` of `b`. A term without
index variables is repeated over them. A product, a matrix times a vector or a transpose of such
terms is one batched operation, with the index variables as its batch dimensions (`batchedRule`).
`⊞` opens its binder as one more index variable. Anything else is read entry by entry. -/
def reifyT (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) (bd : List Nat) : M Reified := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a term this deep"
  | fuel + 1 =>
  let b ← instantiateMVars b
  let rec' : Rec := ⟨reifyClosed fuel, reify fuel, reifyAny fuel⟩
  let ds := Γ.toList.map (·.2)
  let all := ds ++ bd
  let target ← lam Γ b
  if !Γ.isEmpty && !Γ.any (fun (i, _) => b.containsFVar i.fvarId!) then
    let r ← reifyClosed fuel b
    let e := mkApp4 (mkConst ``broadcast) (← ctxE) (shapeE ds) (shapeE r.dims) r.e
    let pf := mkAppN (mkConst ``broadcast_view) #[← ctxE, (← read).ρ, shapeE ds, shapeE r.dims, r.e, b, r.pf]
    return ⟨all, e, ← restate all e pf target⟩
  if !Γ.isEmpty then
    if let some r ← batchedRule rec' Γ b bd then return r
  let b' := if b.isAppOfArity ``DFunLike.coe 6 && (b.getArg! 4).isConstOf ``Matrix.of
    then b.getArg! 5 else b
  if let .lam n ty body _ := b' then
    if let d :: rest := bd then
      if Γ.isEmpty && needsVmap body then return ← batchRule rec' b d rest
      return ← withLocalDeclD n ty fun i => do
        let r ← reifyAny fuel (Γ.push (i, d)) (body.instantiate1 i)
        return ⟨all, r.e, ← restate all r.e r.pf target⟩
  if let some b'' ← unfold? b then return ← reifyAny fuel Γ b''
  if Γ.isEmpty then
    if let some r ← reifyStructural fuel b then return r
    unsupported m!"Axle cannot compile{indentExpr b}"
  withIndices bd Γ fun Γ' => do
    let idx := (Γ'.extract Γ.size Γ'.size).map (·.1)
    let r ← reify fuel Γ' (mkAppN b' idx).headBeta
    return ⟨all, r.e, ← restate all r.e r.pf target⟩

/-- Reify a term without index variables: a real number, or a tensor of any rank. -/
def reifyClosed (fuel : Nat) (t : Lean.Expr) : M Reified := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a term this deep"
  | fuel + 1 =>
  if let some r ← reifyStructural fuel t then return r
  let ds ← dimsOfTerm t
  if ds.isEmpty then return ← reify fuel #[] t
  let t' ← if t.isAppOfArity ``DFunLike.coe 6 && (t.getArg! 4).isConstOf ``Matrix.of
    then pure (t.getArg! 5) else pure t
  if let some t'' ← unfold? t' then return ← reifyClosed fuel t''
  if t'.isLambda then return ← reifyT fuel #[] t ds
  unsupported m!"Axle cannot compile{indentExpr t}"

/-- The constructs on whole tensors: names, entries at loop counters, loops, `let`, `∇`, `jvp`, and
Mathlib's operations on vectors and matrices (`Axle/Reify/Structural.lean`). -/
def reifyStructural (fuel : Nat) (t : Lean.Expr) : M (Option Reified) := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a term this deep"
  | fuel + 1 =>
  let rec' : Rec := ⟨reifyClosed fuel, reify fuel, reifyAny fuel⟩
  if let some r ← leafRule t then return r
  if let some r ← counterRule rec' t then return r
  if let some r ← loopRule rec' t then return r
  if let some r ← letRule rec' t then return r
  if t.isAppOfArity ``Axle.nabla 5 then return some (← reifyNabla t rec')
  if t.isAppOfArity ``Axle.jvp 9 then return some (← reifyJvp t rec')
  wholeRule rec' t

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

/-- The shapes of a function's results: one tensor, or a tuple `A × B × …` of tensors. -/
def resultsOf (ty : Lean.Expr) : Nat → MetaM (Option (List (List Nat)))
  | 0 => return none
  | fuel + 1 => do
    let ty ← whnfR ty
    if ty.isAppOfArity ``Prod 2 then
      let some ds ← dimsOf (ty.getArg! 0) | return none
      let some rest ← resultsOf (ty.getArg! 1) fuel | return none
      return some (ds :: rest)
    return (← dimsOf ty).map ([·])

/-- The components of the tuple `t` of `n` results, `(a, b, …)`. -/
def components? (t : Lean.Expr) : Nat → Option (List Lean.Expr)
  | 0 => none
  | 1 => some [t]
  | n + 1 =>
    if t.isAppOfArity ``Prod.mk 4 then (components? (t.getArg! 3) n).map (t.getArg! 2 :: ·)
    else none

/-- **The body of a program with the results `outs`**, from the term `t`: each component of the
tuple `t` reified, after the `let`s in front of it, which every result may read. Returns the body,
its results in the user's terms, and a proof that the body computes them. -/
def reifyBody (outs : List (List Nat)) : Nat → Lean.Expr → M (Lean.Expr × Lean.Expr × Lean.Expr)
  | 0, _ => unsupported m!"Axle cannot compile a term this deep"
  | fuel + 1, t => do
    let Γ ← ctxE
    let ρ := (← read).ρ
    let outsE : Lean.Expr := toExpr outs
    if outs.length > 1 then
      if let .letE n ty v body _ := t then
        let rv ← reifyClosed fuel v
        let value := mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ (shapeE rv.dims) rv.e
        let (inner, res, pfB) ← withLocalDeclD n ty fun y =>
          withVar (kindT rv.dims) value fun d => do
            let Γ' ← ctxE
            let ρ' := (← read).ρ
            let argE := mkApp3 (mkConst ``Axle.Expr.var) Γ' (shapeE rv.dims) (← idxAt d)
            withLocalDeclD `h (← viewEq Γ' ρ' rv.dims argE y) fun hy => do
              let before ← recorded
              let (inner, res, pf) ← withReader (fun c => { c with leaves := c.leaves.push ⟨y, d, hy⟩ })
                (reifyBody outs fuel (body.instantiate1 y))
              let hv ← mkExpectedTypeHint rv.pf (← viewEq Γ' ρ' rv.dims argE v)
              substConds before #[y, hy] #[v, hv]
              return (inner, res.replaceFVar y v, (← mkLambdaFVars #[y, hy] pf).beta #[v, hv])
        let b := mkAppN (mkConst ``Body.share) #[Γ, outsE, shapeE rv.dims, rv.e, inner]
        let pf := mkAppN (mkConst ``body_share) #[Γ, ρ, shapeE rv.dims, outsE, rv.e, inner, res, pfB]
        return (b, res, pf)
    let some comps := components? t outs.length
      | match ← unfold? t with
        | some t' => reifyBody outs fuel t'
        | none => unsupported m!"Axle compiles a function with several results when it is a tuple of them, after `let`s:{indentExpr t}"
    let rs ← comps.mapM fun c => reifyClosed fuel c
    let mut es := mkApp (mkConst ``Exprs.nil) Γ
    let mut res := Lean.mkConst ``Unit.unit
    let mut pf := mkApp2 (mkConst ``body_ret_nil) Γ ρ
    let mut rest : List (List Nat) := []
    for ((r, c), ds) in ((rs.zip comps).zip outs).reverse do
      let X := c
      let es' := mkAppN (mkConst ``Exprs.cons) #[Γ, shapeE ds, toExpr rest, r.e, es]
      pf := mkAppN (mkConst ``body_ret_cons)
        #[Γ, ρ, shapeE ds, toExpr rest, r.e, es, X, res, r.pf, pf]
      res ← mkAppM ``Prod.mk #[mkApp2 (mkConst ``Value.ofView) (shapeE ds) X, res]
      es := es'
      rest := ds :: rest
    return (mkApp3 (mkConst ``Body.ret) Γ outsE es, res, pf)

/-- The shapes of a function's arguments, as many as are tensors, and of its results. -/
def arity (ty : Lean.Expr) (acc : List (List Nat)) (fuel : Nat := 64) :
    MetaM (List (List Nat) × List (List Nat)) := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a function of so many arguments"
  | fuel + 1 =>
  let ty ← whnfR ty
  if let .forallE _ dom body _ := ty then
    if !body.hasLooseBVars then
      if let some ds ← dimsOf dom then
        return ← arity body (acc ++ [ds]) fuel
  match ← resultsOf ty fuel with
  | some outs => return (acc, outs)
  | none => unsupported m!"Axle cannot compile a function to{indentExpr ty}"

/-- Bind each input's view, `x := xs.1.view`, under the name of the function's parameter, so that
messages show the user's names. -/
def withViews {α : Type} : List (Name × Lean.Expr) → Array Lean.Expr →
    (Array Lean.Expr → TermElabM α) → TermElabM α
  | [], acc, k => k acc
  | (n, v) :: rest, acc, k => do
    withLetDecl n (← inferType v) v fun x => withViews rest (acc.push x) k

/-- Reify the function `f`: its program `P`, the function `g` on values that is `f`, with its results
read through `Value.view`, and a proof of `P.meaning = g`. `tactic` is the user's `differentiable_by`. -/
def reifyFn (f : Lean.Expr) (tactic : Option Syntax := none) :
    TermElabM (Lean.Expr × Lean.Expr × Lean.Expr) := do
  let (ins, outs) ← arity (← inferType f) []
  let outsE : Lean.Expr := toExpr outs
  let insE : Lean.Expr := toExpr ins
  let valuesTy := mkApp (mkConst ``Values) insE
  let names ← forallBoundedTelescope (← inferType f) ins.length fun xs _ =>
    xs.toList.mapM fun x => x.fvarId!.getUserName
  withLocalDeclD `xs valuesTy fun xs => do
    let comps := components xs ins
    let views := (comps.zip ins).map fun (c, s) => mkApp2 (mkConst ``Value.view) (shapeE s) c
    let kinds := ins.map kindT
    let ρ ← mkExpectedTypeHint (mkApp2 (mkConst ``inputEnv) insE xs)
      (mkApp (mkConst ``Env) (ctxOf kinds))
    withViews (names.zip views) #[] fun params => do
    let body := (mkAppN f params).headBeta
    let leaves ← (params.zip (List.range ins.length).toArray).mapM fun (term, k) => do
      return ({ term, depth := ins.length - 1 - k, proof := ← mkEqRefl term } : Leaf)
    let start : Context := { kinds := kinds.reverse.toArray, ρ, leaves, tactic }
    let (b, res, h) ← try (reifyBody outs 100000 body).run start |>.run' {}
      catch ex => match ex with
        | .error .. => if isAxleError ex then throw ex else internal ex.toMessageData
        | _ => throw ex
    let P := mkApp3 (mkConst ``Program.mk) insE outsE b
    let B ← mkLambdaFVars #[xs] (← mkLetFVars params res)
    let h ← mkLambdaFVars #[xs] (← mkLetFVars params h)
    let pf := mkAppN (mkConst ``meaning_eq) #[insE, outsE, P, B, h]
    let g ← mkAppOptM ``ValueFn.curry #[mkApp (mkConst ``Values) outsE, insE,
      ← withLocalDeclD `ys valuesTy fun ys => do mkLambdaFVars #[ys] (B.beta #[ys])]
    return (P, g, pf)

end Axle.Reify
