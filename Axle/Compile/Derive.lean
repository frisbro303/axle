import Axle.Compile.Gradient
import Axle.Compile.Basic

/-! # Computing gradients

`∇ f x` is replaced, before reading, by a Mathlib term that computes it, with a proof (`gradients`).
The term is the backward step of `f`, built operation by operation from the rules of
`Axle/Compile/Gradient.lean`, from the cotangent `1` (`HasRev.nabla`). Where a rule needs an
operation to be differentiable (`Real.sqrt x`, `|x|` and `x / y` need `x ≠ 0` and `y ≠ 0`),
`positivity` proves it. Sums of tensors in the result are written entry by entry
(`Finset.sum_fn`), and dot products as sums of products (`dot_real`, `dot_pi`, `dot_matrix`), as
the reader reads them, and additions of `0` and multiplications by `1` are removed, so that they
are not computed. -/

namespace Axle.Compile

open Lean Meta Elab

/-- A rule applied: the backward step it gives, and its proof. -/
def rule (n : Name) (args : Array Expr) : MetaM (Expr × Expr) := do
  let pf ← mkAppM n args
  let ty ← whnfR (← instantiateMVars (← inferType pf))
  return (ty.getAppArgs.back!, pf)

/-- A proof, by `positivity`, that `e` is not zero. -/
def nonzero (e : Expr) : MetaM Expr := do
  let goal ← mkAppM ``Ne #[e, ← mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none]]
  let m ← mkFreshExprMVar goal
  try
    let _ ← Term.TermElabM.run' (Tactic.run m.mvarId! (Tactic.evalTactic (← `(tactic| positivity))))
    instantiateMVars m
  catch _ =>
    unsupported m!"Axle differentiates `Real.sqrt x` and `|x|` where `x ≠ 0`, and `x / y` where `y ≠ 0`, and `positivity` did not prove{indentExpr goal}"

/-- Whether a type is `Fin n`. -/
def isFin (ty : Expr) : MetaM Bool := return (← whnfR ty).isAppOfArity ``Fin 1

/-- **The backward step of `t`**, as a function of `w`, at the point `x`: the step and the proof
that it is one (`HasRev`). The type of `w` is Mathlib's functions, never `Matrix`, so that sums of
gradients are sums of functions (`Finset.sum_fn`). -/
def rev (w x : Expr) : Nat → Expr → MetaM (Expr × Expr)
  | 0, _ => unsupported m!"Axle cannot differentiate a term this deep"
  | fuel + 1, t => do
  let go := rev w x fuel
  let t := (← instantiateMVars t).consumeMData
  let at_x (e : Expr) := e.replaceFVar w x
  let W ← inferType w
  if !t.containsFVar w.fvarId! then
    let pf ← mkAppOptM ``rev_const #[W, none, none, none, none, none, none, none, t, x]
    return ((← whnfR (← inferType pf)).getAppArgs.back!, pf)
  if t == w then
    let pf ← mkAppOptM ``rev_id #[W, none, none, none, x]
    return ((← whnfR (← inferType pf)).getAppArgs.back!, pf)
  if let .letE _ _ v b _ := t then return ← go (b.instantiate1 v)
  let two (n : Name) (a b : Expr) : MetaM (Expr × Expr) := do
    rule n #[(← go a).2, (← go b).2]
  let one (n : Name) (a : Expr) : MetaM (Expr × Expr) := do rule n #[(← go a).2]
  let under (n : Name) (i : Name) (dom body : Expr) : MetaM (Expr × Expr) := do
    let pf ← withLocalDeclD i dom fun i => do mkLambdaFVars #[i] (← go (body.instantiate1 i)).2
    rule n #[pf]
  if t.isAppOfArity ``HAdd.hAdd 6 then return ← two ``rev_add (t.getArg! 4) (t.getArg! 5)
  if t.isAppOfArity ``HSub.hSub 6 then return ← two ``rev_sub (t.getArg! 4) (t.getArg! 5)
  if t.isAppOfArity ``Neg.neg 3 then return ← one ``rev_neg (t.getArg! 2)
  if t.isAppOfArity ``HSMul.hSMul 6 then return ← two ``rev_smul (t.getArg! 4) (t.getArg! 5)
  if t.isAppOfArity ``HMul.hMul 6 then
    let (a, b) := (t.getArg! 4, t.getArg! 5)
    if (← instantiateMVars (t.getArg! 0)).consumeMData.isAppOf ``Matrix then
      if (← instantiateMVars (t.getArg! 1)).consumeMData.isAppOf ``Matrix then
        return ← two ``rev_mul a b
      return ← two ``rev_mulVec a b
    if (← whnfR (← inferType t)).isConstOf ``Real then return ← two ``rev_smul a b
  if t.isAppOfArity ``HDiv.hDiv 6 && (← whnfR (← inferType t)).isConstOf ``Real then
    let (a, b) := (t.getArg! 4, t.getArg! 5)
    return ← rule ``rev_div #[(← go a).2, (← go b).2, ← nonzero (at_x b)]
  if t.isAppOfArity ``HPow.hPow 6 then
    match ← (evalNat (t.getArg! 5)).run with
    | some 2 => return ← one ``rev_sq (t.getArg! 4)
    | some (m + 1) =>
      if m ≥ 2 then
        let nat (k : Nat) := mkNatLit k
        let c ← mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit (m + 1), none]
        let hn ← mkExpectedTypeHint (← mkEqRefl (nat (m + 1)))
          (← mkEq (nat (m + 1)) (← mkAdd (nat m) (nat 1)))
        let hc ← mkAppOptM ``Nat.cast_ofNat #[mkConst ``Real, mkRawNatLit (m + 1), none, none]
        return ← rule ``rev_pow #[nat (m + 1), nat m, c, hn, hc, (← go (t.getArg! 4)).2]
    | _ => pure ()
  if t.isAppOfArity ``Real.exp 1 then return ← one ``rev_exp (t.getArg! 0)
  if t.isAppOfArity ``Real.sqrt 1 then
    return ← rule ``rev_sqrt #[(← go (t.getArg! 0)).2, ← nonzero (at_x (t.getArg! 0))]
  if t.isAppOfArity ``abs 4 then
    return ← rule ``rev_abs #[(← go (t.getArg! 3)).2, ← nonzero (at_x (t.getArg! 3))]
  if t.isAppOfArity ``dotProduct 7 then return ← two ``rev_dot (t.getArg! 5) (t.getArg! 6)
  if t.isAppOfArity ``Matrix.mulVec 7 then return ← two ``rev_mulVec (t.getArg! 5) (t.getArg! 6)
  if t.isAppOfArity ``Matrix.transpose 4 then return ← one ``rev_transpose (t.getArg! 3)
  if t.isAppOfArity ``DFunLike.coe 6 && (t.getArg! 4).isConstOf ``Matrix.of then
    return ← go (t.getArg! 5)
  if t.isAppOfArity ``Finset.sum 5 && (t.getArg! 3).isAppOf ``Finset.univ then
    let f := t.getArg! 4
    let .lam n dom body _ := f | unsupported m!"Axle cannot differentiate{indentExpr t}"
    return ← under ``rev_sum n dom body
  if let .lam n dom body _ := t then
    if ← isFin dom then return ← under ``rev_pi n dom body
  if let .app g i := t then
    if i.isFVar && i != w && (← isFin (← inferType i)) then
      return ← rule ``rev_apply #[(← go g).2, i]
  if let .const c _ := t.getAppFn then
    if ← unfoldable c then
      if let some t' ← unfoldDefinition? t then return ← go t'.headBeta
  unsupported m!"Axle cannot differentiate{indentExpr t}"

/-- **`∇ f x` as a term that computes it**, with the proof that they are equal. -/
def gradient (e : Expr) : MetaM (Expr × Expr) := withTransparency .default do
  let f := e.getArg! 4
  let x := e.getArg! 5
  let ty := (← instantiateMVars (← inferType x)).replace fun t =>
    if t.isAppOfArity ``Matrix 3 then
      some (mkForall `i .default (t.getArg! 0) (mkForall `j .default (t.getArg! 1) (t.getArg! 2)))
    else none
  let (A, pf) ← withLocalDeclD `w ty fun w => do
    let (A, pf) ← rev w x 100000 (f.beta #[w]).headBeta
    if A.containsFVar w.fvarId! || pf.containsFVar w.fvarId! then
      internal m!"the backward step of{indentExpr f}\nreads its variable"
    return (A, pf)
  let eq ← mkAppM ``HasRev.nabla #[pf]
  let rhs ← Core.betaReduce (← instantiateMVars (mkApp2 A (← mkAppOptM ``OfNat.ofNat
    #[mkConst ``Real, mkRawNatLit 1, none]) (← mkAppOptM ``OfNat.ofNat #[ty, mkRawNatLit 0, none])))
  return (rhs, ← mkExpectedTypeHint eq (← mkEq e rhs))

/-- **A sum of products at an entry as the product of a sum**, `∑ i, (M * N i) a b` by
`sum_mul_apply`, `∑ i, (N i * M) a b` by `sum_apply_mul` and `∑ i, (M *ᵥ v i) a` by
`sum_mulVec_apply`, so that sums reach the one-hot cotangents (`sum_one_smul`). Applied by
`mkAppM`, since the user's matrices are `Matrix` and the gradient's variable a function. -/
def sumOfProducts (e : Expr) : MetaM (Option Simp.Result) := do
  unless e.isAppOfArity ``Finset.sum 5 && (e.getArg! 3).isAppOf ``Finset.univ do return none
  let .lam n dom body bi := e.getArg! 4 | return none
  let f (b : Expr) := Expr.lam n dom b bi
  let a := body.getAppArgs
  let closed (k : Nat) := !a[k]!.hasLooseBVars
  let pf? ← if body.isAppOfArity ``Matrix.mulVec 8 && closed 5 && closed 7 then
      some <$> mkAppM ``sum_mulVec_apply #[a[5]!, f a[6]!, a[7]!]
    else if body.isAppOfArity ``HMul.hMul 8 && closed 6 && closed 7 then
      if closed 4 then some <$> mkAppM ``sum_mul_apply #[a[4]!, f a[5]!, a[6]!, a[7]!]
      else if closed 5 then some <$> mkAppM ``sum_apply_mul #[f a[4]!, a[5]!, a[6]!, a[7]!]
      else pure none
    else pure none
  let some pf := pf? | return none
  let some (_, _, rhs) := (← inferType pf).eq? | return none
  return some { expr := rhs, proof? := pf }

/-- **Every `∇` in `t` replaced** by a term that computes it, and the proof that the result is
`t`, if anything was replaced. -/
def gradients (t : Expr) : MetaM (Expr × Option Expr) := do
  unless (t.find? (·.isAppOfArity ``Axle.nabla 6)).isSome do return (t, none)
  let config : Simp.Config := {
    zeta := false, zetaDelta := false, beta := true, eta := true, proj := false, iota := false,
    decide := false, arith := false, autoUnfold := false }
  let ctx ← Simp.mkContext (config := config)
    (simpTheorems := #[← [``Finset.sum_fn, ``dot_real, ``dot_pi, ``dot_matrix, ``zero_add,
        ``add_zero, ``sub_zero, ``zero_sub, ``neg_zero, ``neg_neg, ``one_mul, ``mul_one,
        ``zero_mul, ``mul_zero, ``one_smul, ``zero_smul, ``smul_zero, ``neg_mul, ``mul_neg,
        ``Finset.sum_const_zero, ``sum_one_smul, ``Finset.sum_add_distrib,
        ``Finset.sum_neg_distrib, ``Finset.sum_sub_distrib, ``smul_mul_assoc, ``mul_smul_comm,
        ``smul_div_assoc, ``Pi.add_apply, ``Pi.zero_apply, ``Pi.smul_apply, ``add_apply₂, ``zero_apply₂].foldlM (fun (st : SimpTheorems) n => st.addConst n) {},
      ← [``Finset.sum_mul, ``Finset.mul_sum, ``Finset.smul_sum, ``Finset.sum_smul, ``Finset.sum_div,
        ``Matrix.mulVec_sum, ``Matrix.sum_mulVec].foldlM
        (fun (st : SimpTheorems) n => st.addConst n (inv := true)) {}])
    (congrTheorems := ← getSimpCongrTheorems)
  let post : Simp.Simproc := fun e => do
    if e.isAppOfArity ``Axle.nabla 6 then
      let (rhs, pf) ← gradient e
      return .visit { expr := rhs, proof? := some pf }
    if let some r ← sumOfProducts e then
      return .visit r
    Simp.postDefault #[] e
  let (r, _) ← Simp.main t ctx (methods := { post, pre := Simp.preDefault #[] })
  return (r.expr, r.proof?)

end Axle.Compile
