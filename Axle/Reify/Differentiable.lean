import Axle.Reify.Monad

/-! # Differentiability inside `∇`

Inside `∇`, every `|x|` and `Real.sqrt x` needs `x ≠ 0`, and every `x / y` needs `y ≠ 0`, for the
function's operations to be differentiable at their inputs (`DiffAt`). The rules for them record
these as goals in the user's terms (`recordCond`), and the operation's node in the program carries
the goal's position (`tagged`). At `∇` (`reifyNabla`) the goals are proven by `positivity` or the
user's `differentiable_by` (`proveConds`), and `DiffAt` is assembled operation by operation
(`diffProof`), each node giving the proof of its own condition. Nothing is looked up by comparing
terms. -/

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

/-- `∀ i j …, 0 < X i j …`, for `X` of dimensions `ds`: the statement `View.AllPos X` unfolds to. -/
def allPosGoal (ds : List Nat) (X : Lean.Expr) (depth : Nat := 0) : MetaM Lean.Expr :=
  match ds with
  | [] => do
    let zero ← mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none]
    mkAppM ``LT.lt #[zero, X]
  | d :: ds => do
    let name := Name.mkSimple (String.singleton (Char.ofNat ('i'.toNat + depth)))
    withLocalDeclD name (mkApp (mkConst ``Fin) (mkNatLit d)) fun i => do
      mkForallFVars #[i] (← allPosGoal ds (mkApp X i).headBeta (depth + 1))

/-- Inside `∇`, record the goal `goal`, which `imp`, applied to a proof of it, turns into the
condition of the operation `e`, and `smooth`, inside a nested `∇` or `jvp`, into its condition to
be smooth. Returns `e`, carrying the condition's position. -/
def recordCond (e goal imp : Lean.Expr) (smooth : Option Lean.Expr) : M Lean.Expr := do
  unless (← read).inGrad do return e
  let k := (← get).conds.size
  modify fun st => { st with conds := st.conds.push { goal, imp, smooth } }
  return tagged condKey k e

/-- Inside `∇`, for the operation `e`, `|X|` or `Real.sqrt X` with `X` reified as `r`, record that
`X` must be nonzero, or for `Real.sqrt X` inside a nested `∇` or `jvp`, positive. -/
def recordUnary (e : Lean.Expr) (f : Name) (ds : List Nat) (X : Lean.Expr) (r : Reified) : M Lean.Expr := do
  let (Γ, ρ, smooth) := (← ctxE, (← read).ρ, (← read).smooth)
  if f == ``StableHLO.UnaryFn.abs then
    let smoothPf := if smooth then
      some (mkAppN (mkConst ``abs_smooth) #[Γ, ρ, shapeE ds, r.e, X, r.pf]) else none
    recordCond e (← allNeGoal ds X) (mkAppN (mkConst ``unary_differentiableAt)
      #[Γ, ρ, mkConst f, shapeE ds, r.e, X, r.pf]) smoothPf
  else if f == ``StableHLO.UnaryFn.sqrt then
    if smooth then
      recordCond e (← allPosGoal ds X)
        (mkAppN (mkConst ``sqrt_differentiableAt) #[Γ, ρ, shapeE ds, r.e, X, r.pf])
        (some (mkAppN (mkConst ``sqrt_smooth) #[Γ, ρ, shapeE ds, r.e, X, r.pf]))
    else
      recordCond e (← allNeGoal ds X) (mkAppN (mkConst ``unary_differentiableAt)
        #[Γ, ρ, mkConst f, shapeE ds, r.e, X, r.pf]) none
  else return e

/-- Inside `∇`, for the operation `e`, `x / Y` with `x` and `Y` reified as `rx` and `ry`, record
that `Y` must be nonzero. -/
def recordDivide (e : Lean.Expr) (f : Name) (ds : List Nat) (Y : Lean.Expr) (rx ry : Reified) :
    M Lean.Expr := do
  unless f == ``StableHLO.BinaryFn.divide do return e
  let (Γ, ρ, smooth) := (← ctxE, (← read).ρ, (← read).smooth)
  let smoothPf := if smooth then
    some (mkAppN (mkConst ``divide_smooth) #[Γ, ρ, shapeE ds, ry.e, Y, ry.pf]) else none
  recordCond e (← allNeGoal ds Y) (mkAppN (mkConst ``divide_differentiableAt)
    #[Γ, ρ, shapeE ds, rx.e, ry.e, Y, ry.pf]) smoothPf

/-- A condition, proven: the proof of the operation's condition, and inside a nested `∇` or `jvp`,
of its condition to be smooth. -/
structure Proven where
  /-- A proof of the operation's condition. -/
  atom : Lean.Expr
  /-- A proof of its condition to be smooth, if recorded. -/
  smooth : Option Lean.Expr

/-- The arguments of an operation, `Exprs.cons a (Exprs.cons b …)`, as a list. -/
def exprsList (xs : Lean.Expr) : Nat → MetaM (List Lean.Expr)
  | 0 => return []
  | fuel + 1 => do
    let xs ← whnf xs
    if xs.isAppOfArity ``Axle.Exprs.cons 5 then
      return xs.getArg! 3 :: (← exprsList (xs.getArg! 4) fuel)
    return []

/-- **A proof that every operation of the program `e` has what `c` asks at its inputs in `ρ`**
(`DiffWith c`), operation by operation. The node of an operation that needs a condition, `|·|`,
`Real.sqrt` and division, carries the position of its condition, whose proof `cond` gives. The node
of a `∇` or `jvp` inside `e` carries the position of its proof, which `onNested` gives. A loop is an error, naming the derivative `t` that `e` is the function of. `fuel` bounds the
depth of `e`. -/
def diffWithProof (t c : Lean.Expr) (cond : Nat → MetaM Lean.Expr)
    (onNested : Nat → Lean.Expr → Lean.Expr → Lean.Expr → MetaM Lean.Expr)
    (Γ ρ e : Lean.Expr) : Nat → MetaM Lean.Expr
  | 0 => internal m!"a program deeper than Axle differentiates"
  | fuel + 1 => do
    if let some k := tagOf? nestedKey e then return ← onNested k Γ ρ e.consumeMData
    let tag := tagOf? condKey e
    let condOf : MetaM Lean.Expr := do
      let some k := tag | internal m!"an operation that needs a condition carries none"
      cond k
    let e ← whnf e.consumeMData
    let args := e.getAppArgs
    let rec' (Γ ρ a : Lean.Expr) := diffWithProof t c cond onNested Γ ρ a fuel
    match e.getAppFn.constName? with
    | some ``Axle.Expr.var => return mkAppN (mkConst ``diffWith_var) #[c, Γ, ρ, args[1]!, args[2]!]
    | some ``Axle.Expr.share =>
      let (s, t, v, body) := (args[1]!, args[2]!, args[3]!, args[4]!)
      let hv ← rec' Γ ρ v
      let k := mkApp (mkConst ``Kind.tensor) t
      let Γ' := mkApp3 (mkConst ``List.cons [Level.zero]) (mkConst ``Kind) k Γ
      let ρ' := mkApp4 (mkConst ``Env.push) Γ k (mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ t v) ρ
      let hb ← rec' Γ' ρ' body
      return mkAppN (mkConst ``diffWith_share) #[c, Γ, ρ, s, t, v, body, hv, hb]
    | some ``Axle.Expr.op =>
      let (t, o) := (args[2]!, ← whnf args[3]!)
      let oa := o.getAppArgs
      let ops ← exprsList args[4]! 3
      let rec' (a : Lean.Expr) := rec' Γ ρ a
      let yes ← mkEqRefl (mkConst ``Bool.true)
      match o.getAppFn.constName?, ops with
      | some ``FOp.const, _ | some ``FOp.eye, _ =>
        return mkAppN (mkConst ``diffWith_nullary) #[c, Γ, ρ, t, o]
      | some ``FOp.unary, [a] =>
        let f ← whnf oa[0]!
        if f.isConstOf ``StableHLO.UnaryFn.negate || f.isConstOf ``StableHLO.UnaryFn.exponential then
          return mkAppN (mkConst ``diffWith_unary_total) #[c, Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a, yes]
        return mkAppN (mkConst ``diffWith_unary) #[c, Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a, ← condOf]
      | some ``FOp.binary, [a, b] =>
        let f ← whnf oa[0]!
        if f.isConstOf ``StableHLO.BinaryFn.divide then
          return mkAppN (mkConst ``diffWith_binary)
            #[c, Γ, ρ, oa[0]!, oa[1]!, a, b, ← rec' a, ← rec' b, ← condOf]
        return mkAppN (mkConst ``diffWith_binary_total)
          #[c, Γ, ρ, oa[0]!, oa[1]!, a, b, ← rec' a, ← rec' b, yes]
      | some ``FOp.broadcast, [a] =>
        return mkAppN (mkConst ``diffWith_broadcast) #[c, Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a]
      | some ``FOp.contract, [a, b] =>
        return mkAppN (mkConst ``diffWith_contract)
          #[c, Γ, ρ, oa[0]!, oa[1]!, oa[2]!, oa[3]!, oa[4]!, oa[5]!, a, b, ← rec' a, ← rec' b]
      | some ``FOp.transpose, [a] =>
        return mkAppN (mkConst ``diffWith_transpose) #[c, Γ, ρ, oa[0]!, oa[1]!, oa[2]!, a, ← rec' a]
      | some ``FOp.sum, [a] =>
        return mkAppN (mkConst ``diffWith_sum) #[c, Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a]
      | some ``FOp.reshape, [a] =>
        return mkAppN (mkConst ``diffWith_reshape) #[c, Γ, ρ, oa[0]!, oa[1]!, oa[2]!, a, ← rec' a]
      | _, _ => internal m!"an operation the proof that a program is differentiable does not know"
    | some ``Axle.Expr.loop | some ``Axle.Expr.index =>
      unsupported m!"Axle does not differentiate through loops, by design:{indentExpr t}"
    | _ => internal m!"a program the proof that it is differentiable does not know:{indentExpr e}"

/-- **A proof that the program `e` is differentiable at its inputs in `ρ`** (`DiffAt`), or with
`smooth`, smooth (`SmoothAt`), operation by operation, from the proven conditions
`found` and the proofs `nested` for nested derivatives, which the program's nodes give the
positions of. A nested `∇` or `jvp` is smooth where its function is
(`smoothAt_gradExpr`, `smoothAt_jvpExpr`), so derivatives nest to any depth. -/
def diffProof (smooth : Bool) (found : Array Proven) (nested : Array Nested) (t Γ ρ e : Lean.Expr) :
    Nat → MetaM Lean.Expr
  | 0 => internal m!"a program deeper than Axle differentiates"
  | fuel + 1 =>
    let (c, grad, jvp) := if smooth then (``Smoothness.smooth, ``smoothAt_gradExpr, ``smoothAt_jvpExpr)
      else (``Smoothness.differentiable, ``diffAt_gradExpr, ``diffAt_jvpExpr)
    let cond (k : Nat) : MetaM Lean.Expr := do
      let some p := found[k]? | internal m!"an operation without its condition"
      if !smooth then return p.atom
      let some pt := p.smooth | internal m!"an operation without its condition to be smooth"
      return pt
    let onNested (k : Nat) (Γ ρ e : Lean.Expr) : MetaM Lean.Expr := do
      let some sc := nested[k]? | internal m!"a nested derivative without its proof"
      let rec' (a : Lean.Expr) := diffProof smooth found nested t Γ ρ a fuel
      if e.isAppOfArity ``gradExpr 4 then
        let (s, a, b) := (e.getArg! 1, e.getArg! 2, e.getArg! 3)
        return mkAppN (mkConst grad) #[Γ, ρ, s, a, b, ← rec' a,
          sc.pf.beta #[mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ s a]]
      if e.isAppOfArity ``jvpExpr 6 then
        let (s, out, a, dv, b) := (e.getArg! 1, e.getArg! 2, e.getArg! 3, e.getArg! 4, e.getArg! 5)
        return mkAppN (mkConst jvp) #[Γ, ρ, s, out, a, dv, b, ← rec' a, ← rec' dv,
          sc.pf.beta #[mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ s a]]
      internal m!"a nested derivative that is neither `∇` nor `jvp`"
    diffWithProof t (mkConst c) cond onNested Γ ρ e fuel

/-- Prove each condition's goal by `positivity`, or else by the user's `differentiable_by` tactic,
with `w`, the variable of `∇`, in place of its view `view`. Returns the conditions with proofs of
what they imply, and the goals neither proves, as messages. -/
def proveConds (conds : Array Cond) (view : Lean.Expr) (wName : Name) (wTy : Lean.Expr) :
    M (Array Proven × Array MessageData) := do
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
    | .inl p =>
      let g := p.beta #[view]
      found := found.push ⟨mkApp c.imp g, c.smooth.map (mkApp · g)⟩
    | .inr msg => left := left.push msg
  return (found, left)

/-- The numbers of conditions and of nested derivatives recorded so far. -/
def recorded : M (Nat × Nat) := return ((← get).conds.size, (← get).nested.size)

/-- In the conditions and nested derivatives recorded since `before`, the local variables `xs`
replaced by `vs`, when leaving their scope. -/
def substConds (before : Nat × Nat) (xs vs : Array Lean.Expr) : M Unit := do
  let subst (x : Lean.Expr) : MetaM Lean.Expr := do
    return (← mkLambdaFVars xs x).beta vs
  let conds ← (← get).conds.mapIdxM fun j c => do
    if j < before.1 then return c
    return { c with goal := ← subst c.goal, imp := ← subst c.imp,
                    smooth := ← c.smooth.mapM fun x => subst x }
  let nested ← (← get).nested.mapIdxM fun j sc => do
    if j < before.2 then return sc
    return { sc with pf := ← subst sc.pf }
  modify fun st => { st with conds, nested }

/-- For `∇` or `jvp` in the term `t`, of the program `b` of shape `out` with the variable
differentiated innermost, in the context `Γu` and environment `ρu`, where that variable's view `w`
is the user's variable `wName : wTy`: prove the conditions recorded inside it, and prove that `b` is
differentiable at its inputs (`DiffAt ρu b`), which also says it has no loop. -/
def gradDiffAt (t : Lean.Expr) (out : List Nat) (Γu ρu b w : Lean.Expr) (wName : Name)
    (wTy : Lean.Expr) : M (Lean.Expr × Option Lean.Expr) := do
  let (found, left) ← proveConds (← get).conds w wName wTy
  unless left.isEmpty do
    let goals := left.foldl (fun m g => m ++ g) MessageData.nil
    unsupported m!"Axle differentiates `|x|` and `Real.sqrt x` where `x ≠ 0`, and `x / y` where `y ≠ 0`. For{indentExpr t}\n`positivity` did not prove{goals}\n\nProve it with `differentiable_by` after the definition."
  let hd ← diffProof false found (← get).nested t Γu ρu b 100000
  let hd ← mkExpectedTypeHint hd (mkApp4 (mkConst ``DiffAt) Γu ρu (shapeE out) b)
  unless (← read).smooth do return (hd, none)
  let hs ← diffProof true found (← get).nested t Γu ρu b 100000
  return (hd, some (← mkExpectedTypeHint hs (mkApp4 (mkConst ``SmoothAt) Γu ρu (shapeE out) b)))

/-- `∇ φ x`, the term `t`, with `rec` the reifier's recursive calls: the backward pass of `φ`'s
program, proven to compute the gradient (`grad_view`), once `φ`'s operations are proven
differentiable at their inputs (`gradDiffAt`). -/
def reifyNabla (t : Lean.Expr) (rec : Rec) : M Reified := do
  let ρ := (← read).ρ
  let Γ ← ctxE
  let φ := t.getArg! 3
  let x := t.getArg! 4
  let rx ← rec.closed x
  let sx := rx.dims
  let vecTy := mkApp (mkConst ``Value) (shapeE sx)
  let (wName, wTy) ← match φ with
    | .lam n ty _ _ => pure (n, ty)
    | _ => do pure (`x, (← whnf (← inferType φ)).bindingDomain!)
  let saved := (← get).conds
  modify fun st => { st with conds := #[] }
  let inner := (← read).inGrad
  let (b, hb, hd, hs) ← withLocalDeclD `u vecTy fun u => do
    let w := mkApp2 (mkConst ``Value.view) (shapeE sx) u
    withVar (kindT sx) u fun depth => do
      let leaf : Leaf := ⟨w, depth, ← mkEqRefl w⟩
      let inBody (c : Context) : Context := { c with leaves := c.leaves.push leaf, inGrad := true }
      withReader (fun c => { inBody c with smooth := inner }) do
      let rb ← rec.closed (mkApp φ w).headBeta
      unless rb.dims.isEmpty do
        unsupported m!"Axle supports `∇` of functions to real numbers only:{indentExpr t}"
      if rb.e.containsFVar u.fvarId! then
        unsupported m!"Axle cannot differentiate{indentExpr t}"
      let (hd, hs) ← gradDiffAt t [] (← ctxE) (← read).ρ rb.e w wName wTy
      return (rb.e, ← mkLambdaFVars #[u] rb.pf, ← mkLambdaFVars #[u] hd,
        ← hs.mapM (mkLambdaFVars #[u] ·))
  modify fun st => { st with conds := saved }
  let node := mkApp4 (mkConst ``gradExpr) Γ (shapeE sx) rx.e b
  let e ← match hs with
    | some hs => do
      let k := (← get).nested.size
      modify fun st => { st with nested := st.nested.push ⟨hs⟩ }
      pure (tagged nestedKey k node)
    | none => pure node
  let hdA := hd.beta #[mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ (shapeE sx) rx.e]
  let pf := mkAppN (mkConst ``grad_view) #[Γ, ρ, shapeE sx, rx.e, b, x, φ, rx.pf, hb, hdA]
  return ⟨sx, e, ← restateDerivative sx e pf t⟩

/-- `jvp φ x v`, the term `t`, with `rec` the reifier's recursive calls: the tangent of `φ`'s program
along `v`, proven to compute the derivative (`jvp_view`), once `φ`'s operations are proven
differentiable at their inputs (`gradDiffAt`). -/
def reifyJvp (t : Lean.Expr) (rec : Rec) : M Reified := do
  let ρ := (← read).ρ
  let Γ ← ctxE
  let (φ, x, v) := (t.getArg! 6, t.getArg! 7, t.getArg! 8)
  let rx ← rec.closed x
  let rv ← rec.closed v
  let sx := rx.dims
  unless rv.dims == sx do unsupported m!"Axle cannot compile{indentExpr t}"
  let vecTy := mkApp (mkConst ``Value) (shapeE sx)
  let (wName, wTy) ← match φ with
    | .lam n ty _ _ => pure (n, ty)
    | _ => do pure (`x, (← whnf (← inferType φ)).bindingDomain!)
  let saved := (← get).conds
  modify fun st => { st with conds := #[] }
  let inner := (← read).inGrad
  let (b, out, hb, hd, hs) ← withLocalDeclD `u vecTy fun u => do
    let w := mkApp2 (mkConst ``Value.view) (shapeE sx) u
    withVar (kindT sx) u fun depth => do
      let leaf : Leaf := ⟨w, depth, ← mkEqRefl w⟩
      let inBody (c : Context) : Context := { c with leaves := c.leaves.push leaf, inGrad := true }
      withReader (fun c => { inBody c with smooth := inner }) do
      let rb ← rec.closed (mkApp φ w).headBeta
      if rb.e.containsFVar u.fvarId! then
        unsupported m!"Axle cannot differentiate{indentExpr t}"
      let (hd, hs) ← gradDiffAt t rb.dims (← ctxE) (← read).ρ rb.e w wName wTy
      return (rb.e, rb.dims, ← mkLambdaFVars #[u] rb.pf, ← mkLambdaFVars #[u] hd,
        ← hs.mapM (mkLambdaFVars #[u] ·))
  modify fun st => { st with conds := saved }
  let node := mkAppN (mkConst ``jvpExpr) #[Γ, shapeE sx, shapeE out, rx.e, rv.e, b]
  let e ← match hs with
    | some hs => do
      let k := (← get).nested.size
      modify fun st => { st with nested := st.nested.push ⟨hs⟩ }
      pure (tagged nestedKey k node)
    | none => pure node
  let hdA := hd.beta #[mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ (shapeE sx) rx.e]
  let pf := mkAppN (mkConst ``jvp_view)
    #[Γ, ρ, shapeE sx, shapeE out, rx.e, rv.e, b, x, v, φ, rx.pf, rv.pf, hb, hdA]
  return ⟨out, e, ← restateDerivative out e pf t⟩

end Axle.Reify
