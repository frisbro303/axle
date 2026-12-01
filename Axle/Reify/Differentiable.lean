import Axle.Reify.Monad

/-! # Differentiability inside `∇`

Inside `∇`, every `|x|` and `Real.sqrt x` needs `x ≠ 0`, and every `x / y` needs `y ≠ 0`, for the
function's operations to be differentiable at their inputs (`DiffAt`). The rules for them record
these as goals in the user's terms (`recordCond`). At `∇` (`reifyNabla`) the goals are proven by
`positivity` or the user's `differentiable_by` (`proveConds`), and `DiffAt` is assembled from them,
operation by operation (`diffAtProof`). -/

namespace Axle.Reify

open Lean Meta Elab Term

/-- `∀ i j …, X i j … ≠ 0`, for `X` of dimensions `ds`: the statement `View.AllNe X` unfolds to,
with names `i`, `j`, … for the indices. -/
def allNeGoal (ds : List Nat) (X : Lean.Expr) (depth : Nat := 0) : MetaM Lean.Expr :=
  match ds with
  | [] => do
    let zero ← mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none]
    mkAppM ``Ne #[X, zero]
  | d :: ds => do
    let name := Name.mkSimple (String.singleton (Char.ofNat ('i'.toNat + depth)))
    withLocalDeclD name (mkApp (mkConst ``Fin) (mkNatLit d)) fun i => do
      mkForallFVars #[i] (← allNeGoal ds (mkApp X i).headBeta (depth + 1))

/-- Inside `∇`, record that `arg`, the program for the user's term `X` of dimensions `ds`, is never
zero, which `imp`, applied to a proof of it, turns into the operation's condition. -/
def recordCond (ds : List Nat) (arg X imp : Lean.Expr) : M Unit := do
  unless (← read).inGrad do return
  let goal ← allNeGoal ds X
  let c : Cond := { goal, ρ := (← read).ρ, arg, imp }
  modify fun st => { st with conds := st.conds.push c }

/-- Inside `∇`, for `|X|` or `Real.sqrt X` with `X` reified as `r`, record that `X` must be
nonzero. -/
def recordUnary (f : Name) (ds : List Nat) (X : Lean.Expr) (r : R) : M Unit := do
  unless f == ``StableHLO.UnaryFn.abs || f == ``StableHLO.UnaryFn.sqrt do return
  recordCond ds r.e X (mkAppN (mkConst ``unary_differentiableAt)
    #[(← read).ρ, mkConst f, shapeE ds, r.e, X, r.pf])

/-- Inside `∇`, for `x / Y` with `x` and `Y` reified as `rx` and `ry`, record that `Y` must be
nonzero. -/
def recordDivide (f : Name) (ds : List Nat) (Y : Lean.Expr) (rx ry : R) : M Unit := do
  unless f == ``StableHLO.BinaryFn.divide do return
  recordCond ds ry.e Y (mkAppN (mkConst ``divide_differentiableAt)
    #[(← read).ρ, shapeE ds, rx.e, ry.e, Y, ry.pf])

/-- The arguments of an operation, `Exprs.cons a (Exprs.cons b …)`, as a list. -/
def exprsList (xs : Lean.Expr) : Nat → MetaM (List Lean.Expr)
  | 0 => return []
  | fuel + 1 => do
    let xs ← whnf xs
    if xs.isAppOfArity ``Axle.Exprs.cons 4 then
      return xs.getArg! 2 :: (← exprsList (xs.getArg! 3) fuel)
    return []

/-- **A proof that the program `e` is differentiable at its inputs in `ρ`** (`DiffAt`), operation
by operation. `found` holds the proven conditions of the operations that need one, `|·|`,
`Real.sqrt` and division. -/
def diffAtProof (found : Array (Cond × Lean.Expr)) (ρ e : Lean.Expr) : Nat → MetaM Lean.Expr
  | 0 => throwError "a program too deep to differentiate"
  | fuel + 1 => do
    let e ← whnf e
    let args := e.getAppArgs
    let lookup (a : Lean.Expr) : MetaM Lean.Expr := do
      for (c, pf) in found do
        if c.arg == a && (c.ρ == ρ || (← isDefEq c.ρ ρ)) then return pf
      throwError "an operation without its condition"
    match e.getAppFn.constName? with
    | some ``Axle.Expr.arg => return mkAppN (mkConst ``diffAt_arg) #[ρ, args[0]!, args[1]!]
    | some ``Axle.Expr.share =>
      let (s, t, b, v, body) := (args[0]!, args[1]!, args[2]!, args[3]!, args[4]!)
      let hv ← diffAtProof found ρ v fuel
      let ρ' := mkApp4 (mkConst ``NEnv.set) ρ t b (mkApp3 (mkConst ``Axle.Expr.eval) ρ t v)
      let hb ← diffAtProof found ρ' body fuel
      return mkAppN (mkConst ``diffAt_share) #[ρ, s, t, b, v, body, hv, hb]
    | some ``Axle.Expr.op =>
      let (t, o) := (args[1]!, ← whnf args[2]!)
      let oa := o.getAppArgs
      let ops ← exprsList args[3]! 3
      let rec' (a : Lean.Expr) := diffAtProof found ρ a fuel
      match o.getAppFn.constName?, ops with
      | some ``FOp.const, _ | some ``FOp.eye, _ => return mkAppN (mkConst ``diffAt_nullary) #[ρ, t, o]
      | some ``FOp.unary, [a] =>
        let f ← whnf oa[0]!
        if f.isConstOf ``StableHLO.UnaryFn.negate || f.isConstOf ``StableHLO.UnaryFn.exponential then
          return mkAppN (mkConst ``diffAt_unary_total)
            #[ρ, oa[0]!, oa[1]!, a, ← rec' a, ← mkEqRefl (mkConst ``Bool.true)]
        return mkAppN (mkConst ``diffAt_unary) #[ρ, oa[0]!, oa[1]!, a, ← rec' a, ← lookup a]
      | some ``FOp.binary, [a, b] =>
        let f ← whnf oa[0]!
        if f.isConstOf ``StableHLO.BinaryFn.divide then
          return mkAppN (mkConst ``diffAt_binary)
            #[ρ, oa[0]!, oa[1]!, a, b, ← rec' a, ← rec' b, ← lookup b]
        return mkAppN (mkConst ``diffAt_binary_total)
          #[ρ, oa[0]!, oa[1]!, a, b, ← rec' a, ← rec' b, ← mkEqRefl (mkConst ``Bool.true)]
      | some ``FOp.broadcast, [a] =>
        return mkAppN (mkConst ``diffAt_broadcast) #[ρ, oa[0]!, oa[1]!, a, ← rec' a]
      | some ``FOp.contract, [a, b] =>
        return mkAppN (mkConst ``diffAt_contract)
          #[ρ, oa[0]!, oa[1]!, oa[2]!, oa[3]!, a, b, ← rec' a, ← rec' b]
      | some ``FOp.transpose, [a] =>
        return mkAppN (mkConst ``diffAt_transpose) #[ρ, oa[0]!, oa[1]!, oa[2]!, a, ← rec' a]
      | some ``FOp.sum, [a] =>
        return mkAppN (mkConst ``diffAt_sum) #[ρ, oa[0]!, oa[1]!, a, ← rec' a]
      | some ``FOp.reshape, [a] =>
        return mkAppN (mkConst ``diffAt_reshape) #[ρ, oa[0]!, oa[1]!, oa[2]!, a, ← rec' a]
      | _, _ => throwError "an operation that cannot be differentiated"
    | _ => throwError "a program that cannot be differentiated"

/-- Prove each condition's goal by `positivity`, or else by the user's `differentiable_by` tactic,
with `w`, the variable of `∇`, in place of its view `view`. Returns the conditions with proofs of
what they imply, and the goals neither proves, as messages. -/
def proveConds (conds : Array Cond) (view : Lean.Expr) (wName : Name) (wTy : Lean.Expr) :
    M (Array (Cond × Lean.Expr) × Array MessageData) := do
  let tactic := (← read).tactic
  let pos ← `(tactic| (intros; positivity))
  let mut found := #[]
  let mut left := #[]
  for c in conds do
    let attempt (g : Lean.Expr) (t : Syntax) : TermElabM (Option Lean.Expr) := do
      let m ← mkFreshExprSyntheticOpaqueMVar g
      let saved ← saveState
      try
        let rest ← Tactic.run m.mvarId! (Tactic.evalTactic t)
        if rest.isEmpty then return some (← instantiateMVars m)
        saved.restore
        return none
      catch _ =>
        saved.restore
        return none
    let result ← withLocalDeclD wName wTy fun w => do
      let g := (← kabstract c.goal view).instantiate1 w
      let p ← match ← attempt g pos with
        | some p => pure (some p)
        | none => match tactic with
          | some t => attempt g t
          | none => pure none
      match p with
      | some p => return Sum.inl (← mkLambdaFVars #[w] p)
      | none => return Sum.inr (← addMessageContext (indentExpr g))
    match result with
    | .inl p => found := found.push (c, mkApp c.imp (p.beta #[view]))
    | .inr msg => left := left.push msg
  return (found, left)

/-- In the conditions recorded since the first `before`, the local variables `xs` replaced by
`vs`, when leaving their scope. -/
def substConds (before : Nat) (xs vs : Array Lean.Expr) : M Unit := do
  let conds ← (← get).conds.mapIdxM fun j c => do
    if j < before then return c
    let subst (x : Lean.Expr) : MetaM Lean.Expr := do
      return (← mkLambdaFVars xs x).beta vs
    return { c with goal := ← subst c.goal, imp := ← subst c.imp }
  modify fun st => { st with conds }

/-- For `∇` in the term `t`, with respect to `k : sx`, of the program `b` in the environment `ρu`
where `k` is the value whose view `w` is the variable `wName : wTy`: check that `b` can be
differentiated, prove the conditions recorded inside it, and prove that `b` is differentiable at
its inputs (`DiffAt ρu b`). -/
def gradDiffAt (t : Lean.Expr) (sx : List Nat) (k ρu b w : Lean.Expr) (wName : Name)
    (wTy : Lean.Expr) : M Lean.Expr := do
  let gv ← withTransparency .all <| whnf (mkApp3 (mkConst ``gradCheck) (shapeE sx) k b)
  unless gv.isConstOf ``Bool.true do
    unsupported m!"Axle cannot differentiate a function with a loop:{indentExpr t}"
  let (found, left) ← proveConds (← get).conds w wName wTy
  unless left.isEmpty do
    let goals := left.foldl (fun m g => m ++ g) MessageData.nil
    unsupported m!"Axle differentiates `|x|` and `Real.sqrt x` where `x ≠ 0`, and `x / y` where `y ≠ 0`. For{indentExpr t}\n`positivity` did not prove{goals}\n\nProve it with `differentiable_by` after the definition."
  let hd ← try diffAtProof found ρu b 100000
    catch _ => unsupported m!"Axle cannot differentiate{indentExpr t}"
  mkExpectedTypeHint hd (mkApp3 (mkConst ``DiffAt) ρu (shapeE []) b)

/-- `∇ φ x`, the term `t`, with `rec` the reifier's recursive calls: the backward pass of `φ`'s program, proven to
compute the gradient (`grad_view`), once `φ`'s operations are proven differentiable at their
inputs (`gradDiffAt`). -/
def reifyNabla (t : Lean.Expr) (rec : Rec) : M R := do
  let ρ := (← read).ρ
  let φ := t.getArg! 3
  let x := t.getArg! 4
  let rx ← rec.closed x
  let sx := rx.dims
  let k ← freshName
  let vecTy := mkApp (mkConst ``Value) (shapeE sx)
  let (wName, wTy) ← match φ with
    | .lam n ty _ _ => pure (n, ty)
    | _ => do pure (`x, (← whnf (← inferType φ)).bindingDomain!)
  let saved := (← get).conds
  modify fun st => { st with conds := #[] }
  let (b, hb, hd) ← withLocalDeclD `u vecTy fun u => do
    let w := mkApp2 (mkConst ``Value.view) (shapeE sx) u
    let ρu := mkApp4 (mkConst ``NEnv.set) ρ (shapeE sx) k u
    let leaf : Leaf := ⟨w, k, ← mkEqRefl w⟩
    let rb ← withReader (fun c => { c with ρ := ρu, leaves := c.leaves.push leaf, inGrad := true })
      (rec.closed (mkApp φ w).headBeta)
    unless rb.dims.isEmpty do
      unsupported m!"Axle supports `∇` of functions to real numbers only:{indentExpr t}"
    if rb.e.containsFVar u.fvarId! then
      unsupported m!"Axle cannot differentiate{indentExpr t}"
    let hd ← gradDiffAt t sx k ρu rb.e w wName wTy
    return (rb.e, ← mkLambdaFVars #[u] rb.pf, ← mkLambdaFVars #[u] hd)
  modify fun st => { st with conds := saved }
  let gradable := mkApp3 (mkConst ``gradCheck) (shapeE sx) k b
  let hg ← mkExpectedTypeHint (← mkEqRefl (mkConst ``Bool.true))
    (← mkEq gradable (mkConst ``Bool.true))
  let e := mkApp4 (mkConst ``gradE) (shapeE sx) k rx.e b
  let hdA := hd.beta #[mkApp3 (mkConst ``Axle.Expr.eval) ρ (shapeE sx) rx.e]
  let pf := mkAppN (mkConst ``grad_view) #[ρ, shapeE sx, k, rx.e, b, x, φ, rx.pf, hb, hg, hdA]
  return ⟨sx, e, ← restate sx e pf t⟩

end Axle.Reify
