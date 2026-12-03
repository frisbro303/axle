import Axle.Reify.Rules
import Axle.Reify.Notation
import Axle.Reify.Gradient

/-! # The reifier's monad and helpers

What every rule of the reifier uses: the context (`Context`), the state (`State`), a reified term (`Reified`),
the two kinds of error, for the user's terms (`unsupported`) and for bugs in Axle (`internal`),
reading shapes, restating proofs (`restate`), and the recursive calls a rule makes (`Rec`). -/

namespace Axle.Reify

open Lean Meta Elab Term

/-- A name the program reads, with the Mathlib term it stands for and a proof that its value,
viewed, is that term. -/
structure Leaf where
  /-- The Mathlib term. -/
  term : Lean.Expr
  /-- The variable, by its depth: its position counting from the outermost variable in scope. -/
  depth : Nat
  /-- Its proof, for the environment it was bound in. It holds in every later one, since reading a
  variable further out in a longer environment is, by definition, reading it in the shorter one. -/
  proof : Lean.Expr

/-- Where the reifier is: the variables in scope, their environment, and the names they stand for. -/
structure Context where
  /-- What each variable in scope holds (`Kind`), outermost first. -/
  kinds : Array Lean.Expr
  /-- The environment (`Env`), of the variables in scope. -/
  ρ : Lean.Expr
  /-- The names in scope. -/
  leaves : Array Leaf
  /-- The loop counters in scope: the variable, its depth, and the number of steps. -/
  counters : Array (Lean.Expr × Nat × Nat) := #[]
  /-- Whether the term is inside `∇`, where `|·|`, `Real.sqrt` and division record what they need
  to be differentiable. -/
  inGrad : Bool := false
  /-- Whether the term is inside a `∇` or `jvp` that is itself inside another, so that its
  operations must be smooth. -/
  smooth : Bool := false
  /-- The user's `differentiable_by` tactic, if any. -/
  tactic : Option Syntax := none

/-- A reified term: its shape, its expression, and the proof that the expression's value,
viewed, is the term. -/
structure Reified where
  /-- The shape. -/
  dims : List Nat
  /-- The expression. -/
  e : Lean.Expr
  /-- The proof. -/
  pf : Lean.Expr

/-- What an operation inside `∇` needs to be differentiable at its inputs: a goal in the user's
terms, that a term is never zero, and a proof that it implies the operation's condition in
`DiffAt`. The operation's node in the program carries the condition's position (`tagged`). -/
structure Cond where
  /-- The goal, a proposition about the user's term. -/
  goal : Lean.Expr
  /-- A proof that `goal` implies the condition. -/
  imp : Lean.Expr
  /-- Inside a `∇` or `jvp` that is itself differentiated, a proof that `goal` implies the
  operation's condition to be smooth (`SmoothAt`). -/
  smooth : Option Lean.Expr := none

/-- A `∇` or `jvp` inside another, as the outer one's proof that it is differentiable needs it: as
a function of the value it differentiates at, a proof that its function's operations are
smooth. Its node in the program carries its position (`tagged`). -/
structure Nested where
  /-- The proof, as a function of the value it differentiates at. -/
  pf : Lean.Expr

/-- The reifier's state: the conditions recorded inside `∇`, and the `∇` and `jvp` nested in
others. -/
structure State where
  /-- The conditions recorded inside `∇`. -/
  conds : Array Cond := #[]
  /-- The `∇` and `jvp` nested in others. -/
  nested : Array Nested := #[]

/-- The key under which a node of a program carries the position of its condition (`Cond`). -/
def condKey : Name := `Axle.cond

/-- The key under which the node of a nested `∇` or `jvp` carries the position of its proof
(`Nested`). -/
def nestedKey : Name := `Axle.second

/-- The node `e`, carrying the position `k` under `key`. The annotation is metadata, which neither
the kernel nor definitional equality sees. -/
def tagged (key : Name) (k : Nat) (e : Lean.Expr) : Lean.Expr :=
  .mdata (KVMap.empty.insert key (.ofNat k)) e

/-- The position the node `e` carries under `key`, if any. -/
def tagOf? (key : Name) (e : Lean.Expr) : Option Nat :=
  match e with
  | .mdata d _ => match d.find key with
    | some (.ofNat k) => some k
    | _ => none
  | _ => none

/-- The reifier's monad: the context, and the state. -/
abbrev M := ReaderT Context (StateRefT State TermElabM)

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

/-- `e` in weak head normal form, by Lean's kernel, which shares what it computes. Unfolding a
program in the elaborator recomputes every shared part, at a cost that grows exponentially with the
`let`s of a gradient. -/
def kernelWhnf (e : Lean.Expr) : MetaM Lean.Expr := do
  match Kernel.whnf (← getEnv) (← getLCtx) (← instantiateMVars e) with
  | .ok e => return e
  | .error ex => throwError "Lean's kernel failed to evaluate {e}: {ex.toMessageData {}}"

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

/-- The kind of a variable holding a tensor of dimensions `ds`. -/
def kindT (ds : List Nat) : Lean.Expr := mkApp (mkConst ``Kind.tensor) (shapeE ds)

/-- The context of the kinds `ks`, innermost first. -/
def ctxOf : List Lean.Expr → Lean.Expr
  | [] => mkApp (mkConst ``List.nil [Level.zero]) (mkConst ``Kind)
  | k :: ks => mkApp3 (mkConst ``List.cons [Level.zero]) (mkConst ``Kind) k (ctxOf ks)

/-- The context of the variables in scope. -/
def ctxE : M Lean.Expr := return ctxOf (← read).kinds.toList.reverse

/-- The variable at position `pos` of the context of the kinds `ks`, innermost first. -/
def idxIn : List Lean.Expr → Nat → Lean.Expr
  | k :: ks, 0 => mkApp2 (mkConst ``Idx.here) (ctxOf ks) k
  | k :: ks, pos + 1 =>
    mkApp4 (mkConst ``Idx.there) (ctxOf ks) (ks.getD pos (mkConst ``Kind.counter)) k (idxIn ks pos)
  | [], _ => mkConst ``Idx.here

/-- The variable at depth `d`, in the scope of the reifier. -/
def idxAt (d : Nat) : M Lean.Expr := do
  let ks := (← read).kinds.toList.reverse
  return idxIn ks (ks.length - 1 - d)

/-- Run `x` with one more variable in scope, of kind `k` and value `v`, at the depth it returns. -/
def withVar {α : Type} (k v : Lean.Expr) (x : Nat → M α) : M α := do
  let c ← read
  let Γ ← ctxE
  let ρ' := mkApp4 (mkConst ``Env.push) Γ k v c.ρ
  withReader (fun c => { c with kinds := c.kinds.push k, ρ := ρ' }) (x c.kinds.size)

/-- `view ((e.eval ρ)) = X`. -/
def viewEq (Γ ρ : Lean.Expr) (ds : List Nat) (e X : Lean.Expr) : MetaM Lean.Expr := do
  let s := shapeE ds
  mkEq (mkApp2 (mkConst ``Value.view) s (mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ s e)) X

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

/-- `restate` for `∇` and `jvp`, without checking the proof here. Their lemmas take proofs about the
whole program they differentiate, and comparing those types in the elaborator unfolds the program,
past Lean's recursion limit for long ones. The kernel checks them when `@[jit]` declares
`f.run_computes`. -/
def restateDerivative (ds : List Nat) (e pf X : Lean.Expr) : M Lean.Expr := do
  mkExpectedTypeHint pf (← viewEq (← ctxE) (← read).ρ ds e X)

/-- A proof `h : view (e.eval ρ) = A`, restated as `view (e.eval ρ) = X` for a term `X` that is
`A` by definition. It is checked here, as each rule's proof is built: that the rule's lemma is
applied to arguments of the right types, and that it is about `X`. A rule with a bug is then an
`internal` error naming the lemma and the term, not a kernel error at the end. -/
def restate (ds : List Nat) (e pf X : Lean.Expr) : M Lean.Expr := do
  let ty ← viewEq (← ctxE) (← read).ρ ds e X
  let rule := pf.getAppFn
  unless ← appWellTyped pf do
    internal m!"the lemma `{rule}` is applied to arguments of the wrong type, compiling{indentExpr X}"
  unless ← isDefEq (← inferType pf) ty do
    internal m!"the lemma `{rule}` proves a statement about another term than{indentExpr X}"
  mkExpectedTypeHint pf ty

/-- A numeral: `0`, `1`, `n`, or a decimal such as `0.5`. -/
def reifyNumeral (b : Lean.Expr) : M (Option Reified) := do
  let ρ := (← read).ρ
  let Γ ← ctxE
  unless (← whnfR (← inferType b)).isConstOf ``Real do return none
  if b.isAppOfArity ``OfNat.ofNat 3 then
    let some n ← (evalNat (b.getArg! 1)).run | return none
    let (q, pf) ← match n with
      | 0 => pure (← mkAppOptM ``OfNat.ofNat #[mkConst ``Rat, mkRawNatLit 0, none],
          mkApp2 (mkConst ``number_zero) Γ ρ)
      | 1 => pure (← mkAppOptM ``OfNat.ofNat #[mkConst ``Rat, mkRawNatLit 1, none],
          mkApp2 (mkConst ``number_one) Γ ρ)
      | _ => do
        let pf ← mkAppOptM ``number_nat #[Γ, ρ, mkRawNatLit n, none]
        pure (← mkAppOptM ``OfNat.ofNat #[mkConst ``Rat, mkRawNatLit n, none], pf)
    let e := mkApp2 (mkConst ``number) Γ q
    return some ⟨[], e, ← restate [] e pf b⟩
  if b.isAppOfArity ``OfScientific.ofScientific 5 then
    let (m, sgn, ex) := (b.getArg! 2, b.getArg! 3, b.getArg! 4)
    let q ← mkAppOptM ``OfScientific.ofScientific #[mkConst ``Rat, none, m, sgn, ex]
    let e := mkApp2 (mkConst ``number) Γ q
    let pf := mkApp5 (mkConst ``number_sci) Γ ρ m sgn ex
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

/-- `k` local declarations, each made from the ones before. -/
def withLocalDecls' {α : Type} : List (Name × (Array Lean.Expr → M Lean.Expr)) → Array Lean.Expr →
    (Array Lean.Expr → M α) → M α
  | [], acc, k => k acc
  | (n, ty) :: rest, acc, k => do
    withLocalDeclD n (← ty acc) fun x => withLocalDecls' rest (acc.push x) k

/-- The recursive calls a rule of the reifier makes: a term without index variables
(`reifyClosed`), a number under index variables (`reify`), and a term of any shape under them
(`reifyAny`). The rules are separate functions given these, so that the recursion is one small
`mutual` block (`Axle/Reify/Reify.lean`). -/
structure Rec where
  /-- A term without index variables. -/
  closed : Lean.Expr → M Reified
  /-- A number depending on the index variables. -/
  scalar : Array (Lean.Expr × Nat) → Lean.Expr → M Reified
  /-- A term of any shape under the index variables. -/
  any : Array (Lean.Expr × Nat) → Lean.Expr → M Reified

end Axle.Reify
