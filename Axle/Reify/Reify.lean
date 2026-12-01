import Axle.Reify.Rules
import Axle.Reify.Notation
import Axle.Reify.Gradient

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
  /-- The loop counters in scope: the variable, its name, and the number of steps. -/
  counters : Array (Lean.Expr × Lean.Expr × Nat) := #[]
  /-- Whether the term is inside `∇`, where `|·|`, `Real.sqrt` and division record what they need
  to be differentiable. -/
  inGrad : Bool := false
  /-- The user's `differentiable_by` tactic, if any. -/
  tactic : Option Syntax := none

/-- A reified term: its shape, its expression, and the proof that the expression's value,
viewed, is the term. -/
structure R where
  /-- The shape. -/
  dims : List Nat
  /-- The expression. -/
  e : Lean.Expr
  /-- The proof. -/
  pf : Lean.Expr

/-- What an operation inside `∇` needs to be differentiable at its inputs: a goal in the user's
terms, that a term is never zero, and a proof that it implies the operation's condition in
`DiffAt`. -/
structure Cond where
  /-- The goal, a proposition about the user's term. -/
  goal : Lean.Expr
  /-- The environment the operation is evaluated in. -/
  ρ : Lean.Expr
  /-- The operation's argument that must be nonzero: of `|·|` or `Real.sqrt`, or the divisor. -/
  arg : Lean.Expr
  /-- A proof that `goal` implies the condition. -/
  imp : Lean.Expr

/-- The reifier's state: the next free local name, and the conditions recorded inside `∇`. -/
structure St where
  /-- The next free local name. -/
  next : Nat := 0
  /-- The conditions recorded inside `∇`. -/
  conds : Array Cond := #[]

/-- The reifier's monad: the context, and the state. -/
abbrev M := ReaderT Ctx (StateRefT St TermElabM)

/-- Where to read what `@[jit]` compiles. -/
def functionsPage : String := "https://frisbro303.github.io/axle/functions.html"

/-- **An error in the user's definition**: a term `@[jit]` does not compile. The message names the
term, and says where to read what is supported. It is tagged, so that it is told apart from the
reifier's own errors (`internal`). -/
def unsupported {α : Type} (msg : MessageData) : MetaM α :=
  throwError MessageData.tagged `Axle.unsupported
    m!"{msg}\n\n`@[jit]` compiles the constructs listed at {functionsPage}"

/-- Whether an error is Axle's own: about the user's definition (`unsupported`) or the reifier
(`internal`). -/
def isAxleError (e : Exception) : Bool :=
  match e with
  | .error _ msg => msg.hasTag fun t => t == `Axle.unsupported || t == `Axle.internal
  | _ => false

/-- **An error in Axle itself**: the reifier built a proof that does not check. It says so, so that
the user is not left reading a kernel error about a term they never wrote. -/
def internal {α : Type} (what : MessageData) : MetaM α :=
  throwError MessageData.tagged `Axle.internal m!"`@[jit]` failed to build the proof that the program is your function: {what}\n\n\
    This is a bug in Axle, not in your definition. Please report it at \
    https://github.com/frisbro303/axle/issues"

/-- Whether the application `e` is well typed one level deep: each argument has the type its
function expects. The arguments themselves were checked when they were built. -/
def appWellTyped (e : Lean.Expr) : MetaM Bool := do
  let mut ty ← inferType e.getAppFn
  for a in e.getAppArgs do
    let .forallE _ d b _ ← whnf ty | return false
    unless ← isDefEq (← inferType a) d do return false
    ty := b.instantiate1 a
  return true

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
  /-- `n`, for the type `Fin n`. -/
  finDim (t : Lean.Expr) : MetaM (Option Nat) := do
    let t ← whnfR t
    unless t.isAppOfArity ``Fin 1 do return none
    evalNat (t.getArg! 0) |>.run

/-- The dimensions of a term's type, or an error. -/
def dimsOfTerm (t : Lean.Expr) : MetaM (List Nat) := do
  let ty ← inferType t
  match ← dimsOf ty with
  | some ds => return ds
  | none => unsupported m!"Axle cannot compile a term of type{indentExpr ty}\nonly real numbers, vectors `Fin n → ℝ` and matrices `Matrix (Fin m) (Fin n) ℝ` are supported"

/-- A proof `h : view (e.eval ρ) = A`, restated as `view (e.eval ρ) = X` for a term `X` that is
`A` by definition. It is checked here, as each rule's proof is built: that the rule's lemma is
applied to arguments of the right types, and that it is about `X`. A rule with a bug is then an
`internal` error naming the lemma and the term, not a kernel error at the end. -/
def restate (ds : List Nat) (e pf X : Lean.Expr) : M Lean.Expr := do
  let ty ← viewEq (← read).ρ ds e X
  let rule := pf.getAppFn
  unless ← appWellTyped pf do
    internal m!"the lemma `{rule}` is applied to arguments of the wrong type, compiling{indentExpr X}"
  unless ← isDefEq (← inferType pf) ty do
    internal m!"the lemma `{rule}` proves a statement about another term than{indentExpr X}"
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

/-- The operation of an entrywise function of one tensor. -/
def unFn? (t : Lean.Expr) : Option (Name × Lean.Expr) :=
  if t.isAppOfArity ``Real.exp 1 then some (``StableHLO.UnaryFn.exponential, t.getArg! 0)
  else if t.isAppOfArity ``Real.sqrt 1 then some (``StableHLO.UnaryFn.sqrt, t.getArg! 0)
  else if t.isAppOfArity ``abs 4 then some (``StableHLO.UnaryFn.abs, t.getArg! 3)
  else if t.isAppOfArity ``Neg.neg 3 then some (``StableHLO.UnaryFn.negate, t.getArg! 2)
  else none

/-- The operation of an entrywise function of two tensors. -/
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

/-- Run `k` with index variables of dimensions `ds` added to `Γ`, named `i`, `j`, `k`, …. -/
def withIndices {α : Type} : List Nat → Array (Lean.Expr × Nat) → (Array (Lean.Expr × Nat) → M α) →
    M α
  | [], Γ, k => k Γ
  | d :: ds, Γ, k => do
    let name := Name.mkSimple (String.singleton (Char.ofNat ('i'.toNat + Γ.size)))
    withLocalDeclD name (mkApp (mkConst ``Fin) (mkNatLit d)) fun i => withIndices ds (Γ.push (i, d)) k

/-- `fun Γ => b`. -/
def lam (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : MetaM Lean.Expr :=
  mkLambdaFVars (Γ.map (·.1)) b

/-- A fresh local name. -/
def freshName : M Lean.Expr := do
  let k ← modifyGet fun st => (st.next, { st with next := st.next + 1 })
  return mkApp (mkConst ``Ident.local) (mkNatLit k)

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

/-- Unfold one of the user's definitions at the head of `t`. -/
def unfold? (t : Lean.Expr) : M (Option Lean.Expr) := do
  let .const c _ := t.getAppFn | return none
  unless ← unfoldable c do return none
  let some t' ← unfoldDefinition? t | return none
  return some t'.headBeta


/-- Whether `e` has a construct the rules under `⊞` do not batch directly: `let`, a loop, or `∇`.
Such a `⊞` is compiled once for one position and batched with `Expr.vmap`. -/
def needsVmap (e : Lean.Expr) : Bool :=
  (e.find? fun x => x.isLet || x.isAppOf ``Axle.nabla || x.isAppOf ``Fin.foldl ||
    x.isAppOf ``Nat.iterate).isSome

/-- The terms `T b` in `e`, for `T` without `b`: the batched inputs of a `⊞ b`. -/
def batchedTerms (b : Lean.Expr) (e : Lean.Expr) (acc : Array Lean.Expr) : Array Lean.Expr :=
  match e with
  | .app f a =>
    if a == b && !f.containsFVar b.fvarId! then (if acc.contains e then acc else acc.push e)
    else batchedTerms b a (batchedTerms b f acc)
  | .lam _ ty body _ => batchedTerms b body (batchedTerms b ty acc)
  | .forallE _ ty body _ => batchedTerms b body (batchedTerms b ty acc)
  | .letE _ ty v body _ => batchedTerms b body (batchedTerms b v (batchedTerms b ty acc))
  | .mdata _ x => batchedTerms b x acc
  | .proj _ _ x => batchedTerms b x acc
  | _ => acc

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

/-- `∇ φ x`, the term `t`, with `rec` the reifier: the backward pass of `φ`'s program, proven to
compute the gradient (`grad_view`), once `φ`'s operations are proven differentiable at their
inputs (`gradDiffAt`). -/
def reifyNabla (t : Lean.Expr) (rec : Lean.Expr → M R) : M R := do
  let ρ := (← read).ρ
  let φ := t.getArg! 3
  let x := t.getArg! 4
  let rx ← rec x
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
      (rec (mkApp φ w).headBeta)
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

/-- `k` local declarations, each made from the ones before. -/
def withLocalDecls' {α : Type} : List (Name × (Array Lean.Expr → M Lean.Expr)) → Array Lean.Expr →
    (Array Lean.Expr → M α) → M α
  | [], acc, k => k acc
  | (n, ty) :: rest, acc, k => do
    withLocalDeclD n (← ty acc) fun x => withLocalDecls' rest (acc.push x) k

mutual

/-- Reify `b`, a real number depending on the index variables `Γ`, as a tensor over `Γ`. -/
def reify (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M R := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a term this deep"
  | fuel + 1 =>
  let b ← instantiateMVars b
  let ds := Γ.toList.map (·.2)
  let target ← lam Γ b
  if !Γ.isEmpty && !Γ.any (fun (i, _) => b.containsFVar i.fvarId!) then
    let r ← reifyClosed fuel b
    let e := mkApp2 (mkConst ``bcAll) (shapeE ds) r.e
    let pf := mkAppN (mkConst ``bcAll_view) #[(← read).ρ, shapeE ds, r.e, b, r.pf]
    return ⟨ds, e, ← restate ds e pf target⟩
  if Γ.isEmpty then
    if let some r ← reifyStructural fuel b then return r
  if let some r ← reifyNumeral b then return r
  if b.isAppOfArity ``HPow.hPow 6 then
    if (← evalNat (b.getArg! 5) |>.run) == some 2 then
      let r ← reify fuel Γ (b.getArg! 4)
      let k ← freshName
      let e := mkApp3 (mkConst ``sq) (shapeE ds) k r.e
      let pf ← mkAppM ``square_view #[(← read).ρ, k, r.e, ← lam Γ (b.getArg! 4), r.pf]
      return ⟨ds, e, ← restate ds e pf target⟩
  if let some (f, x) := unFn? b then
    let r ← reify fuel Γ x
    let s := shapeE ds
    let e := mkApp3 (mkConst ``un) s (mkConst f) r.e
    recordUnary f ds (← lam Γ x) r
    let pf ← mkAppM ``unary_view #[(← read).ρ, mkConst f, r.e, ← lam Γ x, r.pf]
    return ⟨ds, e, ← restate ds e pf target⟩
  if let some (f, x, y) := binFn? b then
    let rx ← reify fuel Γ x
    let ry ← reify fuel Γ y
    let s := shapeE ds
    let e := mkApp4 (mkConst ``bin) s (mkConst f) rx.e ry.e
    recordDivide f ds (← lam Γ y) rx ry
    let pf ← mkAppM ``binary_view
      #[(← read).ρ, mkConst f, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
    return ⟨ds, e, ← restate ds e pf target⟩
  if b.isAppOfArity ``Finset.sum 5 then
    let body := b.getArg! 4
    let idxTy ← whnfR (b.getArg! 0)
    let some k ← (if idxTy.isAppOfArity ``Fin 1 then evalNat (idxTy.getArg! 0) |>.run
      else pure none) | unsupported m!"Axle supports sums over `Fin n` only:{indentExpr b}"
    unless (b.getArg! 3).isAppOf ``Finset.univ do
      unsupported m!"Axle supports sums over all of `Fin n` only:{indentExpr b}"
    return ← withLocalDeclD `j idxTy fun j => do
      let r ← reify fuel (Γ.push (j, k)) (body.beta #[j]).headBeta
      let e := mkApp3 (mkConst ``sumAll) (shapeE ds) (mkNatLit k) r.e
      let pf := mkAppN (mkConst ``sumAll_view)
        #[(← read).ρ, shapeE ds, mkNatLit k, r.e, ← lam (Γ.push (j, k)) (body.beta #[j]), r.pf]
      return ⟨ds, e, ← restate ds e pf target⟩
  if let some r ← reifyIndexed fuel Γ b then return r
  if let some r ← reifyApplied fuel Γ b then return r
  if !Γ.isEmpty && b.isAppOfArity ``dotProduct 7 then
    let (x, y) := (b.getArg! 5, b.getArg! 6)
    if let some [n] ← dimsOf (← inferType x) then
      let rx ← reifyAny fuel Γ x
      let ry ← reifyAny fuel Γ y
      let e := mkAppN (mkConst ``bdt) #[shapeE ds, mkNatLit n, rx.e, ry.e]
      let pf ← mkAppM ``bdt_view #[(← read).ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
      return ⟨ds, e, ← restate ds e pf target⟩
  if let some b' ← unfold? b then return ← reify fuel Γ b'
  unsupported m!"Axle cannot compile{indentExpr b}"

/-- `T i j …`, a tensor without index variables applied to index variables. -/
def reifyIndexed (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M (Option R) := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a term this deep"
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
  let n := ds.length
  if idx == List.range n then return some ⟨ds, r.e, ← restate ds r.e r.pf target⟩
  if idx.length < n && idx == (List.range idx.length).map (· + (n - idx.length)) then
    let pre := shapeE (ds.take (n - idx.length))
    let e := mkApp3 (mkConst ``liftAll) pre (shapeE r.dims) r.e
    let pf := mkAppN (mkConst ``liftAll_view) #[ρ, pre, shapeE r.dims, r.e, T, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  match n, idx with
  | 2, [1, 0] =>
    let e := mkApp3 (mkConst ``tr) (mkNatLit r.dims[0]!) (mkNatLit r.dims[1]!) r.e
    let pf ← mkAppM ``transpose_view #[ρ, r.e, T, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  | 2, [0] =>
    let e := mkApp3 (mkConst ``cols) (mkNatLit ds[0]!) (mkNatLit ds[1]!) r.e
    let pf ← mkAppOptM ``cols_view #[ρ, none, mkNatLit ds[1]!, r.e, T, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  | _, _ =>
    unless idx.eraseDups.length == idx.length do
      unsupported m!"Axle reads an entry `T i j …` only with each index variable at most once{indentExpr b}"
    let missing := (List.range n).filter (!idx.contains ·)
    let dim (l : Nat) : Nat := ds[l]!
    let mut cur := missing ++ idx
    let mut e := r.e
    let mut V := T
    let mut pf := r.pf
    if !missing.isEmpty then
      let pre := shapeE (missing.map dim)
      e := mkApp3 (mkConst ``liftAll) pre (shapeE r.dims) r.e
      pf := mkAppN (mkConst ``liftAll_view) #[ρ, pre, shapeE r.dims, r.e, T, r.pf]
      V := (← inferType pf).appArg!
    let pos (l : Nat) : Nat := (cur.findIdx? (· == l)).getD 0
    let inOrder := ((List.range n).zip ((List.range n).drop 1)).takeWhile (fun (a, c) => pos a < pos c)
    let settled := if n == 0 then 0 else inOrder.length + 1
    for l in (List.range n).drop settled do
      let some p := cur.findIdx? (· == l) | unreachable!
      if p + 1 == cur.length then
        cur := cur.erase l ++ [l]
        continue
      let bS := shapeE ((cur.take p).map dim)
      let tS := shapeE ((cur.drop (p + 1)).map dim)
      let e' := mkApp4 (mkConst ``mvl) bS (mkNatLit (dim l)) tS e
      pf := mkAppN (mkConst ``mvl_view) #[ρ, bS, mkNatLit (dim l), tS, e, V, pf]
      V := (← inferType pf).appArg!
      e := e'
      cur := cur.erase l ++ [l]
    return some ⟨ds, e, ← restate ds e pf target⟩

/-- Whether the batched rules of `reifyT` know the form of `t`: a product, a matrix times a vector,
a transpose, or `⊞`. -/
def batchable (t : Lean.Expr) : Bool :=
  t.isAppOfArity ``HMul.hMul 6 || t.isAppOfArity ``Matrix.mulVec 7 ||
    t.isAppOfArity ``Matrix.transpose 4 || t.isLambda ||
    (t.isAppOfArity ``DFunLike.coe 6 && (t.getArg! 4).isConstOf ``Matrix.of)

/-- `T i j …`, a tensor-valued term `T` that depends on the index variables before `i j …`,
applied to the last of them in order, such as `(A b * B b) i j` inside `⊞ b i j`. It is `T` under
the earlier index variables. -/
def reifyApplied (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M (Option R) := do
  let args := b.getAppArgs
  let n := Γ.size
  let mut k := 0
  while k < args.size && k < n && args[args.size - 1 - k]! == Γ[n - 1 - k]!.1 do k := k + 1
  while k > 0 do
    let T := mkAppN b.getAppFn (args.extract 0 (args.size - k))
    let pre := Γ.extract 0 (n - k)
    let post := Γ.extract (n - k) n
    if batchable T && !post.any (fun (i, _) => T.containsFVar i.fvarId!) &&
        pre.any (fun (i, _) => T.containsFVar i.fvarId!) then
      if (← dimsOf (← inferType T)) == some (post.toList.map (·.2)) then
        let r ← reifyAny fuel pre T
        let ds := Γ.toList.map (·.2)
        return some ⟨ds, r.e, ← restate ds r.e r.pf (← lam Γ b)⟩
    k := k - 1
  return none

/-- A term of any shape under the index variables `Γ`. -/
def reifyAny (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M R := do
  match ← dimsOf (← inferType b) with
  | some [] => reify fuel Γ b
  | some bd => reifyT fuel Γ b bd
  | none => discard <| dimsOfTerm b; unsupported m!"Axle cannot compile{indentExpr b}"

/-- **A tensor-valued term `b` under the index variables `Γ`**, such as the body of `⊞ b => A b * B b`.
It is a tensor of shape `ds ++ bd`, for the dimensions `ds` of `Γ` and `bd` of `b`. A term without
index variables is repeated over them. A product, a matrix times a vector or a transpose of such
terms is one batched operation, with the index variables as its batch dimensions. `⊞` opens its
binder as one more index variable. Anything else is read entry by entry. -/
def reifyT (fuel : Nat) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) (bd : List Nat) : M R := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a term this deep"
  | fuel + 1 =>
  let b ← instantiateMVars b
  let ds := Γ.toList.map (·.2)
  let all := ds ++ bd
  let ρ := (← read).ρ
  let target ← lam Γ b
  let mentions := Γ.any fun (i, _) => b.containsFVar i.fvarId!
  if !Γ.isEmpty && !mentions then
    let r ← reifyClosed fuel b
    let e := mkApp3 (mkConst ``liftAll) (shapeE ds) (shapeE r.dims) r.e
    let pf := mkAppN (mkConst ``liftAll_view) #[ρ, shapeE ds, shapeE r.dims, r.e, b, r.pf]
    return ⟨all, e, ← restate all e pf target⟩
  if !Γ.isEmpty then
    let two (x y : Lean.Expr) := do
      let some dx ← dimsOf (← inferType x) | return none
      let some dy ← dimsOf (← inferType y) | return none
      return some (dx, dy)
    let mm? : Option (Lean.Expr × Lean.Expr) :=
      if b.isAppOfArity ``HMul.hMul 6 then some (b.getArg! 4, b.getArg! 5)
      else if b.isAppOfArity ``Matrix.mulVec 7 then some (b.getArg! 5, b.getArg! 6) else none
    if let some (x, y) := mm? then
      if let some (dx, dy) ← two x y then
        match dx, dy with
        | [m, k], [k', n] =>
          if k == k' then
            let rx ← reifyAny fuel Γ x
            let ry ← reifyAny fuel Γ y
            let e := mkAppN (mkConst ``bmm) #[shapeE ds, mkNatLit m, mkNatLit k, mkNatLit n, rx.e, ry.e]
            let pf ← mkAppM ``bmm_view #[ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
            return ⟨all, e, ← restate all e pf target⟩
        | [m, k], [k'] =>
          if k == k' then
            let rx ← reifyAny fuel Γ x
            let ry ← reifyAny fuel Γ y
            let e := mkAppN (mkConst ``bmv) #[shapeE ds, mkNatLit m, mkNatLit k, rx.e, ry.e]
            let pf ← mkAppM ``bmv_view #[ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
            return ⟨all, e, ← restate all e pf target⟩
        | _, _ => pure ()
    if b.isAppOfArity ``Matrix.transpose 4 then
      let x := b.getArg! 3
      if let some [m, n] ← dimsOf (← inferType x) then
        let rx ← reifyAny fuel Γ x
        let e := mkAppN (mkConst ``btr) #[shapeE ds, mkNatLit m, mkNatLit n, rx.e]
        let pf ← mkAppM ``btr_view #[ρ, shapeE ds, rx.e, ← lam Γ x, rx.pf]
        return ⟨all, e, ← restate all e pf target⟩
  let b' := if b.isAppOfArity ``DFunLike.coe 6 && (b.getArg! 4).isConstOf ``Matrix.of
    then b.getArg! 5 else b
  if let .lam n ty body _ := b' then
    if let d :: rest := bd then
      if Γ.isEmpty && needsVmap body then return ← reifyBatch fuel b d rest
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

/-- **A `⊞ b` whose body `let`, a loop or `∇` keeps from being batched rule by rule**: its body is
compiled once, for one position `b`, with each `T b` in it a fresh input, and batched with
`Expr.vmap`, with each input bound to all of `T`. `vmap_view` proves the batch is `⊞ b => body`. -/
def reifyBatch (fuel : Nat) (t : Lean.Expr) (d : Nat) (bd : List Nat) : M R := do
  let t' := if t.isAppOfArity ``DFunLike.coe 6 && (t.getArg! 4).isConstOf ``Matrix.of
    then t.getArg! 5 else t
  let .lam bn bty body _ := t' | unsupported m!"Axle cannot compile{indentExpr t}"
  let ρ0 := (← read).ρ
  withLocalDeclD bn bty fun b => do
    let bodyB := body.instantiate1 b
    let Ts := batchedTerms b bodyB #[]
    let mut ρc := ρ0
    let mut entries : Array (Lean.Expr × Lean.Expr × List Nat × R) := #[]
    for Tb in Ts do
      let T := Tb.appFn!
      let rT ← withReader (fun c => { c with ρ := ρc, inGrad := false }) (reifyClosed fuel T)
      let d' :: sT := rT.dims | unsupported m!"Axle cannot batch{indentExpr Tb}"
      unless d' == d do unsupported m!"Axle cannot batch{indentExpr Tb}"
      let k ← freshName
      entries := entries.push (Tb, k, sT, rT)
      let V := mkApp3 (mkConst ``Axle.Expr.eval) ρc (shapeE rT.dims) rT.e
      ρc := mkApp4 (mkConst ``NEnv.set) ρc (shapeE rT.dims) k V
    let ρ'' := ρc
    let pairTy ← mkAppM ``Prod #[mkConst ``Shape, mkConst ``Ident]
    let Bl ← mkListLit pairTy (← entries.toList.mapM fun (_, k, sT, _) =>
      mkAppM ``Prod.mk #[shapeE sT, k])
    let ρb := mkApp4 (mkConst ``NEnv.slice) ρ'' (mkNatLit d) Bl b
    let decls := entries.toList.flatMap fun (Tb, k, sT, _) =>
      [(`y, fun (_ : Array Lean.Expr) => inferType Tb),
       (`hy, fun (acc : Array Lean.Expr) => do
          let y := acc.back!
          mkEq (mkApp2 (mkConst ``Value.view) (shapeE sT)
            (mkApp2 (mkApp (mkConst ``NEnv.val) ρb) (shapeE sT) k)) y)]
    let (e, pfB) ← withLocalDecls' decls #[] fun xs => do
      let ys := (List.range entries.size).map fun j => xs[2 * j]!
      let hys := (List.range entries.size).map fun j => xs[2 * j + 1]!
      let mut body' := bodyB
      for ((Tb, _, _, _), y) in entries.toList.zip ys do
        body' := body'.replace fun x => if x == Tb then some y else none
      if body'.containsFVar b.fvarId! then
        unsupported m!"Axle batches a `⊞ b` only through terms `T b`, with `b` last:{indentExpr t}"
      let leaves := (entries.toList.zip (ys.zip hys)).map fun ((_, k, _, _), (y, hy)) =>
        ({ term := y, name := k, proof := hy } : Leaf)
      let r ← withReader
          (fun c => { c with ρ := ρb, leaves := c.leaves ++ leaves.toArray, inGrad := false })
        (reifyAny fuel #[] body')
      unless r.dims == bd do unsupported m!"Axle cannot batch{indentExpr t}"
      if r.e.containsFVar b.fvarId! then unsupported m!"Axle cannot batch{indentExpr t}"
      let mut pf ← mkLambdaFVars xs r.pf
      let mut args : Array Lean.Expr := #[]
      for (Tb, k, sT, rT) in entries do
        let mem ← mkDecideProof (← mkAppM ``Membership.mem #[Bl, ← mkAppM ``Prod.mk #[shapeE sT, k]])
        let full := shapeE (d :: sT)
        let V := mkApp3 (mkConst ``Axle.Expr.eval) ρ'' full rT.e
        let hval ← mkExpectedTypeHint (← mkEqRefl V)
          (← mkEq (mkApp2 (mkApp (mkConst ``NEnv.val) ρ'') full k) V)
        let hT := rT.pf
        let leafPf := mkAppN (mkConst ``slice_leaf)
          #[ρ'', mkNatLit d, Bl, shapeE sT, k, V, mem, hval, Tb.appFn!, hT, b]
        args := args.push Tb |>.push leafPf
      pf := pf.beta args
      return (r.e, ← mkLambdaFVars #[b] pf)
    let okE := mkApp3 (mkConst ``VmapOK) (mkNatLit d) (shapeE bd) e
    unless (← withTransparency .all <| whnf okE).isConstOf ``Bool.true do
      unsupported m!"Axle cannot batch{indentExpr t}"
    let hok ← mkExpectedTypeHint (← mkEqRefl (mkConst ``Bool.true)) (← mkEq okE (mkConst ``Bool.true))
    let eV := mkApp4 (mkConst ``Expr.vmap) (mkNatLit d) Bl (shapeE bd) e
    let pfV := mkAppN (mkConst ``vmap_view) #[ρ'', mkNatLit d, Bl, shapeE bd, e, hok, t, pfB]
    let mut eF := eV
    for (_, k, sT, rT) in entries.reverse do
      eF := mkApp5 (mkConst ``Axle.Expr.share) (shapeE (d :: bd)) (shapeE (d :: sT)) k rT.e eF
    return ⟨d :: bd, eF, ← restate (d :: bd) eF pfV t⟩

/-- Reify a term without index variables: a real number, or a tensor of any rank. -/
def reifyClosed (fuel : Nat) (t : Lean.Expr) : M R := do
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

/-- The constructs on whole tensors: names, `let`, and Mathlib's operations on vectors and
matrices. -/
def reifyStructural (fuel : Nat) (t : Lean.Expr) : M (Option R) := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a term this deep"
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
          | unsupported m!"Axle cannot compile{indentExpr t}"
        unless d == m do
          unsupported m!"Axle reads entry `{c}` of an array at a loop counter only if the array has as many entries as the loop has steps:{indentExpr t}"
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
      | unsupported m!"Axle needs the number of steps of a loop to be a number:{indentExpr t}"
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
        let inStep (c : Ctx) : Ctx :=
          { c with ρ := ρ', leaves := c.leaves.push leaf, counters := c.counters.push ctr }
        let rb ← withReader (fun c => { inStep c with inGrad := false }) (reifyClosed fuel body)
        unless rb.dims == r0.dims do
          unsupported m!"Axle needs each step of a loop to keep the shape of its state:{indentExpr t}"
        if rb.e.containsFVar u.fvarId! || rb.e.containsFVar i.fvarId! then
          unsupported m!"Axle cannot compile{indentExpr t}"
        return (rb.e, ← mkLambdaFVars #[u, i] rb.pf)
    let e := mkApp5 (mkConst ``Axle.Expr.loop) s (mkNatLit n) k r0.e step
    let rule := if isFold then ``loop_view else ``iterate_view
    let pf := mkAppN (mkConst rule) #[ρ, s, mkNatLit n, k, r0.e, step, x0, f, r0.pf, hstep]
    return some ⟨r0.dims, e, ← restate r0.dims e pf t⟩
  if let .letE n ty v body _ := t then
    let rv ← reifyClosed fuel v
    let name ← freshName
    let ρ' := mkApp4 (mkConst ``NEnv.set) ρ (shapeE rv.dims) name
      (mkApp3 (mkConst ``Axle.Expr.eval) ρ (shapeE rv.dims) rv.e)
    let argE := mkApp2 (mkConst ``Axle.Expr.arg) (shapeE rv.dims) name
    return some (← withLocalDeclD n ty fun y => do
      let hyTy ← viewEq ρ' rv.dims argE y
      withLocalDeclD `h hyTy fun hy => do
        let before := (← get).conds.size
        let rb ← withReader (fun c => { c with ρ := ρ', leaves := c.leaves.push ⟨y, name, hy⟩ })
          (reifyClosed fuel (body.instantiate1 y))
        let hv ← mkExpectedTypeHint rv.pf (← viewEq ρ' rv.dims argE v)
        substConds before #[y, hy] #[v, hv]
        let pfB := (← mkLambdaFVars #[y, hy] rb.pf).beta #[v, hv]
        let e := mkApp5 (mkConst ``Axle.Expr.share) (shapeE rb.dims) (shapeE rv.dims) name rv.e rb.e
        let pf ← mkAppM ``share_view #[ρ, name, rv.e, rb.e, body.instantiate1 v, pfB]
        return ⟨rb.dims, e, ← restate rb.dims e pf t⟩)
  if t.isAppOfArity ``Axle.nabla 5 then
    return some (← reifyNabla t (reifyClosed fuel))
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
    let e := mkApp2 (mkConst ``bcAll) (shapeE ds) zero
    let pf := mkAppN (mkConst ``bcAll_view) #[ρ, shapeE ds, zero, zR, pz]
    return some ⟨ds, e, ← restate ds e pf t⟩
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
    let bc := (mkApp2 (mkConst ``bcAll) (shapeE ds) rc.e,
      mkAppN (mkConst ``bcAll_view) #[ρ, shapeE ds, rc.e, t.getArg! 4, rc.pf])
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
  | 0 => unsupported m!"Axle cannot compile a function of so many arguments"
  | fuel + 1 =>
  let ty ← whnfR ty
  if let .forallE _ dom body _ := ty then
    if !body.hasLooseBVars then
      if let some ds ← dimsOf dom then
        return ← arity body (acc ++ [ds]) fuel
  match ← dimsOf ty with
  | some out => return (acc, out)
  | none => unsupported m!"Axle cannot compile a function to{indentExpr ty}"

/-- Bind each input's view, `x := xs.1.view`, under the name of the function's parameter, so that
messages show the user's names. -/
def withViews {α : Type} : List (Name × Lean.Expr) → Array Lean.Expr →
    (Array Lean.Expr → TermElabM α) → TermElabM α
  | [], acc, k => k acc
  | (n, v) :: rest, acc, k => do
    withLetDecl n (← inferType v) v fun x => withViews rest (acc.push x) k

/-- Reify the function `f`: its program `P`, the function `g` on values that is `f` read through
`Value.view`, and a proof of `P.meaning = g`. `tactic` is the user's `differentiable_by`. -/
def reifyFn (f : Lean.Expr) (tactic : Option Syntax := none) :
    TermElabM (Lean.Expr × Lean.Expr × Lean.Expr) := do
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
    let r ← try (reifyClosed 100000 body).run { ρ, leaves, tactic } |>.run' {}
      catch ex => match ex with
        | .error .. => if isAxleError ex then throw ex else internal ex.toMessageData
        | _ => throw ex
    let P := mkApp3 (mkConst ``Program.mk) insE (shapeE out) r.e
    let B ← mkLambdaFVars #[xs] (← mkLetFVars params body)
    let h ← mkLambdaFVars #[xs] (← mkLetFVars params r.pf)
    let pf := mkAppN (mkConst ``meaning_eq) #[insE, shapeE out, P, B, h]
    let g ← mkAppOptM ``ValueFn.curry #[mkApp (mkConst ``Value) (shapeE out), insE,
      ← withLocalDeclD `ys valuesTy fun ys => do
        mkLambdaFVars #[ys] (mkApp2 (mkConst ``Value.ofView) (shapeE out) (B.beta #[ys]))]
    return (P, g, pf)

end Axle.Reify
