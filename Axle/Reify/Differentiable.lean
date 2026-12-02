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

/-- Inside `∇`, record the goal `goal` about the user's term for `arg`, which `imp`, applied to a
proof of it, turns into the operation's condition, and `twice`, inside a nested `∇` or `jvp`, into
its condition to be differentiable twice over. -/
def recordCond (goal arg imp : Lean.Expr) (twice : Option Lean.Expr) : M Unit := do
  unless (← read).inGrad do return
  let c : Cond := { goal, ρ := (← read).ρ, arg, imp, twice }
  modify fun st => { st with conds := st.conds.push c }

/-- Inside `∇`, for `|X|` or `Real.sqrt X` with `X` reified as `r`, record that `X` must be
nonzero, or for `Real.sqrt X` inside a nested `∇` or `jvp`, positive. -/
def recordUnary (f : Name) (ds : List Nat) (X : Lean.Expr) (r : R) : M Unit := do
  let (Γ, ρ, strong) := (← ctxE, (← read).ρ, (← read).strong)
  if f == ``StableHLO.UnaryFn.abs then
    let twice := if strong then
      some (mkAppN (mkConst ``abs_twice) #[Γ, ρ, shapeE ds, r.e, X, r.pf]) else none
    recordCond (← allNeGoal ds X) r.e (mkAppN (mkConst ``unary_differentiableAt)
      #[Γ, ρ, mkConst f, shapeE ds, r.e, X, r.pf]) twice
  else if f == ``StableHLO.UnaryFn.sqrt then
    if strong then
      recordCond (← allPosGoal ds X) r.e
        (mkAppN (mkConst ``sqrt_differentiableAt) #[Γ, ρ, shapeE ds, r.e, X, r.pf])
        (some (mkAppN (mkConst ``sqrt_twice) #[Γ, ρ, shapeE ds, r.e, X, r.pf]))
    else
      recordCond (← allNeGoal ds X) r.e (mkAppN (mkConst ``unary_differentiableAt)
        #[Γ, ρ, mkConst f, shapeE ds, r.e, X, r.pf]) none

/-- Inside `∇`, for `x / Y` with `x` and `Y` reified as `rx` and `ry`, record that `Y` must be
nonzero. -/
def recordDivide (f : Name) (ds : List Nat) (Y : Lean.Expr) (rx ry : R) : M Unit := do
  unless f == ``StableHLO.BinaryFn.divide do return
  let (Γ, ρ, strong) := (← ctxE, (← read).ρ, (← read).strong)
  let twice := if strong then
    some (mkAppN (mkConst ``divide_twice) #[Γ, ρ, shapeE ds, ry.e, Y, ry.pf]) else none
  recordCond (← allNeGoal ds Y) ry.e (mkAppN (mkConst ``divide_differentiableAt)
    #[Γ, ρ, shapeE ds, rx.e, ry.e, Y, ry.pf]) twice

/-- The first of `xs` whose key, by `key`, is `a` in the environment `ρ`. It looks for the same
term first, and only then for one equal by definition, since telling environments apart by
definition unfolds them, at a cost that grows with every `let` they hold. -/
def findIn {α : Type} (xs : Array α) (key : α → Lean.Expr × Lean.Expr) (a ρ : Lean.Expr) :
    MetaM (Option α) := do
  let ρ ← instantiateMVars ρ
  for x in xs do
    let (k, r) := key x
    if k == a && (← instantiateMVars r) == ρ then return some x
  for x in xs do
    let (k, r) := key x
    if k == a && (← isDefEq r ρ) then return some x
  return none

/-- A condition, proven: the proof of the operation's condition, and inside a nested `∇` or `jvp`,
of its condition to be differentiable twice over. -/
structure Proven where
  /-- The condition. -/
  cond : Cond
  /-- A proof of the operation's condition. -/
  atom : Lean.Expr
  /-- A proof of its condition to be differentiable twice over, if recorded. -/
  twice : Option Lean.Expr

/-- The arguments of an operation, `Exprs.cons a (Exprs.cons b …)`, as a list. -/
def exprsList (xs : Lean.Expr) : Nat → MetaM (List Lean.Expr)
  | 0 => return []
  | fuel + 1 => do
    let xs ← whnf xs
    if xs.isAppOfArity ``Axle.Exprs.cons 5 then
      return xs.getArg! 3 :: (← exprsList (xs.getArg! 4) fuel)
    return []

/-- **A proof that the program `e` is differentiable at its inputs in `ρ`** (`DiffAt`), operation
by operation. `found` holds the proven conditions of the operations that need one, `|·|`,
`Real.sqrt` and division. -/
def diffAtProof (found : Array Proven) (seconds : Array Second) (Γ ρ e : Lean.Expr) :
    Nat → MetaM Lean.Expr
  | 0 => throwError "a program too deep to differentiate"
  | fuel + 1 => do
    let second (node : Lean.Expr) : MetaM Second := do
      let some sc ← findIn seconds (fun sc => (sc.node, sc.ρ)) node ρ
        | throwError "a nested derivative without its proof"
      return sc
    if e.isAppOfArity ``gradE 4 then
      let (s, a, b) := (e.getArg! 1, e.getArg! 2, e.getArg! 3)
      let sc ← second e
      return mkAppN (mkConst ``diffAt_gradE) #[Γ, ρ, s, a, b, ← diffAtProof found seconds Γ ρ a fuel,
        sc.pf.beta #[mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ s a]]
    if e.isAppOfArity ``jvpE 6 then
      let (s, t, a, dv, b) := (e.getArg! 1, e.getArg! 2, e.getArg! 3, e.getArg! 4, e.getArg! 5)
      let sc ← second e
      return mkAppN (mkConst ``diffAt_jvpE) #[Γ, ρ, s, t, a, dv, b,
        ← diffAtProof found seconds Γ ρ a fuel, ← diffAtProof found seconds Γ ρ dv fuel,
        sc.pf.beta #[mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ s a]]
    let e ← whnf e
    let args := e.getAppArgs
    let lookup (a : Lean.Expr) : MetaM Lean.Expr := do
      let some p ← findIn found (fun p => (p.cond.arg, p.cond.ρ)) a ρ
        | throwError "an operation without its condition"
      return p.atom
    match e.getAppFn.constName? with
    | some ``Axle.Expr.var => return mkAppN (mkConst ``diffAt_var) #[Γ, ρ, args[1]!, args[2]!]
    | some ``Axle.Expr.share =>
      let (s, t, v, body) := (args[1]!, args[2]!, args[3]!, args[4]!)
      let hv ← diffAtProof found seconds Γ ρ v fuel
      let k := mkApp (mkConst ``Kind.tensor) t
      let Γ' := mkApp3 (mkConst ``List.cons [Level.zero]) (mkConst ``Kind) k Γ
      let ρ' := mkApp4 (mkConst ``Env.push) Γ k (mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ t v) ρ
      let hb ← diffAtProof found seconds Γ' ρ' body fuel
      return mkAppN (mkConst ``diffAt_share) #[Γ, ρ, s, t, v, body, hv, hb]
    | some ``Axle.Expr.op =>
      let (t, o) := (args[2]!, ← whnf args[3]!)
      let oa := o.getAppArgs
      let ops ← exprsList args[4]! 3
      let rec' (a : Lean.Expr) := diffAtProof found seconds Γ ρ a fuel
      match o.getAppFn.constName?, ops with
      | some ``FOp.const, _ | some ``FOp.eye, _ =>
        return mkAppN (mkConst ``diffAt_nullary) #[Γ, ρ, t, o]
      | some ``FOp.unary, [a] =>
        let f ← whnf oa[0]!
        if f.isConstOf ``StableHLO.UnaryFn.negate || f.isConstOf ``StableHLO.UnaryFn.exponential then
          return mkAppN (mkConst ``diffAt_unary_total)
            #[Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a, ← mkEqRefl (mkConst ``Bool.true)]
        return mkAppN (mkConst ``diffAt_unary) #[Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a, ← lookup a]
      | some ``FOp.binary, [a, b] =>
        let f ← whnf oa[0]!
        if f.isConstOf ``StableHLO.BinaryFn.divide then
          return mkAppN (mkConst ``diffAt_binary)
            #[Γ, ρ, oa[0]!, oa[1]!, a, b, ← rec' a, ← rec' b, ← lookup b]
        return mkAppN (mkConst ``diffAt_binary_total)
          #[Γ, ρ, oa[0]!, oa[1]!, a, b, ← rec' a, ← rec' b, ← mkEqRefl (mkConst ``Bool.true)]
      | some ``FOp.broadcast, [a] =>
        return mkAppN (mkConst ``diffAt_broadcast) #[Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a]
      | some ``FOp.contract, [a, b] =>
        return mkAppN (mkConst ``diffAt_contract)
          #[Γ, ρ, oa[0]!, oa[1]!, oa[2]!, oa[3]!, a, b, ← rec' a, ← rec' b]
      | some ``FOp.transpose, [a] =>
        return mkAppN (mkConst ``diffAt_transpose) #[Γ, ρ, oa[0]!, oa[1]!, oa[2]!, a, ← rec' a]
      | some ``FOp.sum, [a] =>
        return mkAppN (mkConst ``diffAt_sum) #[Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a]
      | some ``FOp.reshape, [a] =>
        return mkAppN (mkConst ``diffAt_reshape) #[Γ, ρ, oa[0]!, oa[1]!, oa[2]!, a, ← rec' a]
      | _, _ => throwError "an operation that cannot be differentiated"
    | _ => throwError "a program that cannot be differentiated"

/-- **A proof that the program `e` is differentiable twice over in `ρ`** (`DiffAt2`), operation by
operation, from the conditions `found` proven for it. A `∇` or `jvp` inside it would need its
derivatives differentiable three times over, which Axle does not prove. -/
def diffAt2Proof (found : Array Proven) (Γ ρ e : Lean.Expr) : Nat → MetaM Lean.Expr
  | 0 => throwError "a program too deep to differentiate"
  | fuel + 1 => do
    if e.isAppOfArity ``gradE 4 || e.isAppOfArity ``jvpE 6 then
      throwError "a derivative of a derivative of a derivative"
    let e ← whnf e
    let args := e.getAppArgs
    let lookup (a : Lean.Expr) : MetaM Lean.Expr := do
      let some p ← findIn (found.filter (·.twice.isSome)) (fun p => (p.cond.arg, p.cond.ρ)) a ρ
        | throwError "an operation without its condition"
      let some t := p.twice | throwError "an operation without its condition"
      return t
    match e.getAppFn.constName? with
    | some ``Axle.Expr.var => return mkAppN (mkConst ``diffAt2_var) #[Γ, ρ, args[1]!, args[2]!]
    | some ``Axle.Expr.share =>
      let (s, t, v, body) := (args[1]!, args[2]!, args[3]!, args[4]!)
      let hv ← diffAt2Proof found Γ ρ v fuel
      let k := mkApp (mkConst ``Kind.tensor) t
      let Γ' := mkApp3 (mkConst ``List.cons [Level.zero]) (mkConst ``Kind) k Γ
      let ρ' := mkApp4 (mkConst ``Env.push) Γ k (mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ t v) ρ
      let hb ← diffAt2Proof found Γ' ρ' body fuel
      return mkAppN (mkConst ``diffAt2_share) #[Γ, ρ, s, t, v, body, hv, hb]
    | some ``Axle.Expr.op =>
      let (t, o) := (args[2]!, ← whnf args[3]!)
      let oa := o.getAppArgs
      let ops ← exprsList args[4]! 3
      let rec' (a : Lean.Expr) := diffAt2Proof found Γ ρ a fuel
      match o.getAppFn.constName?, ops with
      | some ``FOp.const, _ | some ``FOp.eye, _ =>
        return mkAppN (mkConst ``diffAt2_nullary) #[Γ, ρ, t, o]
      | some ``FOp.unary, [a] =>
        let f ← whnf oa[0]!
        if f.isConstOf ``StableHLO.UnaryFn.negate || f.isConstOf ``StableHLO.UnaryFn.exponential then
          return mkAppN (mkConst ``diffAt2_unary_total)
            #[Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a, ← mkEqRefl (mkConst ``Bool.true)]
        return mkAppN (mkConst ``diffAt2_unary) #[Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a, ← lookup a]
      | some ``FOp.binary, [a, b] =>
        let f ← whnf oa[0]!
        if f.isConstOf ``StableHLO.BinaryFn.divide then
          return mkAppN (mkConst ``diffAt2_binary)
            #[Γ, ρ, oa[0]!, oa[1]!, a, b, ← rec' a, ← rec' b, ← lookup b]
        return mkAppN (mkConst ``diffAt2_binary_total)
          #[Γ, ρ, oa[0]!, oa[1]!, a, b, ← rec' a, ← rec' b, ← mkEqRefl (mkConst ``Bool.true)]
      | some ``FOp.broadcast, [a] =>
        return mkAppN (mkConst ``diffAt2_broadcast) #[Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a]
      | some ``FOp.contract, [a, b] =>
        return mkAppN (mkConst ``diffAt2_contract)
          #[Γ, ρ, oa[0]!, oa[1]!, oa[2]!, oa[3]!, a, b, ← rec' a, ← rec' b]
      | some ``FOp.transpose, [a] =>
        return mkAppN (mkConst ``diffAt2_transpose) #[Γ, ρ, oa[0]!, oa[1]!, oa[2]!, a, ← rec' a]
      | some ``FOp.sum, [a] =>
        return mkAppN (mkConst ``diffAt2_sum) #[Γ, ρ, oa[0]!, oa[1]!, a, ← rec' a]
      | some ``FOp.reshape, [a] =>
        return mkAppN (mkConst ``diffAt2_reshape) #[Γ, ρ, oa[0]!, oa[1]!, oa[2]!, a, ← rec' a]
      | _, _ => throwError "an operation that cannot be differentiated twice"
    | _ => throwError "a program that cannot be differentiated twice"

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
      found := found.push ⟨c, mkApp c.imp g, c.twice.map (mkApp · g)⟩
    | .inr msg => left := left.push msg
  return (found, left)

/-- The numbers of conditions and of nested derivatives recorded so far. -/
def recorded : M (Nat × Nat) := return ((← get).conds.size, (← get).seconds.size)

/-- In the conditions and nested derivatives recorded since `before`, the local variables `xs`
replaced by `vs`, when leaving their scope. -/
def substConds (before : Nat × Nat) (xs vs : Array Lean.Expr) : M Unit := do
  let subst (x : Lean.Expr) : MetaM Lean.Expr := do
    return (← mkLambdaFVars xs x).beta vs
  let conds ← (← get).conds.mapIdxM fun j c => do
    if j < before.1 then return c
    return { c with goal := ← subst c.goal, imp := ← subst c.imp,
                    twice := ← c.twice.mapM fun x => subst x }
  let seconds ← (← get).seconds.mapIdxM fun j sc => do
    if j < before.2 then return sc
    return { sc with pf := ← subst sc.pf }
  modify fun st => { st with conds, seconds }

/-- For `∇` or `jvp` in the term `t`, of the program `b` of shape `out` with the variable
differentiated innermost, in the context
`Γu` and environment `ρu`, where that variable's view `w` is the user's variable `wName : wTy`:
check that `b` can be differentiated, prove the conditions recorded inside it, and prove that `b`
is differentiable at its inputs (`DiffAt ρu b`). -/
def gradDiffAt (t : Lean.Expr) (out : List Nat) (Γu ρu b w : Lean.Expr) (wName : Name)
    (wTy : Lean.Expr) : M (Lean.Expr × Option Lean.Expr) := do
  let gv ← kernelWhnf (mkApp3 (mkConst ``Supported) Γu (shapeE out) b)
  unless gv.isConstOf ``Bool.true do
    unsupported m!"Axle cannot differentiate a function with a loop:{indentExpr t}"
  let (found, left) ← proveConds (← get).conds w wName wTy
  unless left.isEmpty do
    let goals := left.foldl (fun m g => m ++ g) MessageData.nil
    unsupported m!"Axle differentiates `|x|` and `Real.sqrt x` where `x ≠ 0`, and `x / y` where `y ≠ 0`. For{indentExpr t}\n`positivity` did not prove{goals}\n\nProve it with `differentiable_by` after the definition."
  let hd ← try diffAtProof found (← get).seconds Γu ρu b 100000
    catch _ => unsupported m!"Axle cannot differentiate{indentExpr t}"
  let hd ← mkExpectedTypeHint hd (mkApp4 (mkConst ``DiffAt) Γu ρu (shapeE out) b)
  unless (← read).strong do return (hd, none)
  let hs ← try diffAt2Proof found Γu ρu b 100000
    catch _ => unsupported m!"Axle differentiates a derivative only of a function without a derivative inside:{indentExpr t}"
  return (hd, some (← mkExpectedTypeHint hs (mkApp4 (mkConst ``DiffAt2) Γu ρu (shapeE out) b)))

/-- `∇ φ x`, the term `t`, with `rec` the reifier's recursive calls: the backward pass of `φ`'s
program, proven to compute the gradient (`grad_view`), once `φ`'s operations are proven
differentiable at their inputs (`gradDiffAt`). -/
def reifyNabla (t : Lean.Expr) (rec : Rec) : M R := do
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
  let nested := (← read).inGrad
  let (b, hb, hd, hs) ← withLocalDeclD `u vecTy fun u => do
    let w := mkApp2 (mkConst ``Value.view) (shapeE sx) u
    withVar (kindT sx) u fun depth => do
      let leaf : Leaf := ⟨w, depth, ← mkEqRefl w⟩
      let inBody (c : Ctx) : Ctx := { c with leaves := c.leaves.push leaf, inGrad := true }
      withReader (fun c => { inBody c with strong := nested }) do
      let rb ← rec.closed (mkApp φ w).headBeta
      unless rb.dims.isEmpty do
        unsupported m!"Axle supports `∇` of functions to real numbers only:{indentExpr t}"
      if rb.e.containsFVar u.fvarId! then
        unsupported m!"Axle cannot differentiate{indentExpr t}"
      let (hd, hs) ← gradDiffAt t [] (← ctxE) (← read).ρ rb.e w wName wTy
      return (rb.e, ← mkLambdaFVars #[u] rb.pf, ← mkLambdaFVars #[u] hd,
        ← hs.mapM (mkLambdaFVars #[u] ·))
  modify fun st => { st with conds := saved }
  let Γu := mkApp3 (mkConst ``List.cons [Level.zero]) (mkConst ``Kind) (kindT sx) Γ
  let gradable := mkApp3 (mkConst ``Supported) Γu (shapeE []) b
  let hg ← mkExpectedTypeHint (← mkEqRefl (mkConst ``Bool.true))
    (← mkEq gradable (mkConst ``Bool.true))
  let e := mkApp4 (mkConst ``gradE) Γ (shapeE sx) rx.e b
  if let some hs := hs then
    modify fun st => { st with seconds := st.seconds.push ⟨e, ρ, hs⟩ }
  let hdA := hd.beta #[mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ (shapeE sx) rx.e]
  let pf := mkAppN (mkConst ``grad_view) #[Γ, ρ, shapeE sx, rx.e, b, x, φ, rx.pf, hb, hg, hdA]
  return ⟨sx, e, ← restateDerivative sx e pf t⟩

/-- `jvp φ x v`, the term `t`, with `rec` the reifier's recursive calls: the tangent of `φ`'s program
along `v`, proven to compute the derivative (`jvp_view`), once `φ`'s operations are proven
differentiable at their inputs (`gradDiffAt`). -/
def reifyJvp (t : Lean.Expr) (rec : Rec) : M R := do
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
  let nested := (← read).inGrad
  let (b, out, hb, hd, hs) ← withLocalDeclD `u vecTy fun u => do
    let w := mkApp2 (mkConst ``Value.view) (shapeE sx) u
    withVar (kindT sx) u fun depth => do
      let leaf : Leaf := ⟨w, depth, ← mkEqRefl w⟩
      let inBody (c : Ctx) : Ctx := { c with leaves := c.leaves.push leaf, inGrad := true }
      withReader (fun c => { inBody c with strong := nested }) do
      let rb ← rec.closed (mkApp φ w).headBeta
      if rb.e.containsFVar u.fvarId! then
        unsupported m!"Axle cannot differentiate{indentExpr t}"
      let (hd, hs) ← gradDiffAt t rb.dims (← ctxE) (← read).ρ rb.e w wName wTy
      return (rb.e, rb.dims, ← mkLambdaFVars #[u] rb.pf, ← mkLambdaFVars #[u] hd,
        ← hs.mapM (mkLambdaFVars #[u] ·))
  modify fun st => { st with conds := saved }
  let Γu := mkApp3 (mkConst ``List.cons [Level.zero]) (mkConst ``Kind) (kindT sx) Γ
  let supported := mkApp3 (mkConst ``Supported) Γu (shapeE out) b
  let hg ← mkExpectedTypeHint (← mkEqRefl (mkConst ``Bool.true))
    (← mkEq supported (mkConst ``Bool.true))
  let e := mkAppN (mkConst ``jvpE) #[Γ, shapeE sx, shapeE out, rx.e, rv.e, b]
  if let some hs := hs then
    modify fun st => { st with seconds := st.seconds.push ⟨e, ρ, hs⟩ }
  let hdA := hd.beta #[mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ (shapeE sx) rx.e]
  let pf := mkAppN (mkConst ``jvp_view)
    #[Γ, ρ, shapeE sx, shapeE out, rx.e, rv.e, b, x, v, φ, rx.pf, rv.pf, hb, hg, hdA]
  return ⟨out, e, ← restateDerivative out e pf t⟩

end Axle.Reify
