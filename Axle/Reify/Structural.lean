import Axle.Reify.Differentiable

/-! # Rules on whole tensors

The reifier's rules for terms without index variables: the names in scope, entries of arrays at
loop counters, loops, `let`, and Mathlib's operations on whole vectors and matrices. Each takes the
reifier's recursive calls (`Rec`), and is `none` when the term is not its construct. -/

namespace Axle.Reify

open Lean Meta Elab Term

/-- A name in scope: an input, or a variable of `let`, a loop or `∇`. -/
def leafRule (t : Lean.Expr) : M (Option R) := do
  let ctx ← read
  for leaf in ctx.leaves do
    if leaf.term == t then
      let ds ← dimsOfTerm t
      let e := mkApp2 (mkConst ``Axle.Expr.arg) (shapeE ds) leaf.name
      return some ⟨ds, e, ← restate ds e leaf.proof t⟩
  return none

/-- `T c`, entry `c` of an array at a loop counter `c`. -/
def counterRule (rec : Rec) (t : Lean.Expr) : M (Option R) := do
  let ctx ← read
  let ρ := ctx.ρ
  if t.isApp then
    let c := t.appArg!
    if let some (_, k, m) := ctx.counters.find? fun (i, _, _) => i == c then
      let T := t.appFn!
      unless T.containsFVar c.fvarId! do
        let rT ← rec.closed T
        let d :: rest := rT.dims
          | unsupported m!"Axle cannot compile{indentExpr t}"
        unless d == m do
          unsupported m!"Axle reads entry `{c}` of an array at a loop counter only if the array has as many entries as the loop has steps:{indentExpr t}"
        let e := mkApp4 (mkConst ``Axle.Expr.index) (mkNatLit d) (shapeE rest) rT.e k
        let iv := mkApp2 (mkConst ``Fin.val) (mkNatLit m) c
        let hk ← mkExpectedTypeHint (← mkEqRefl iv) (← mkEq (mkApp2 (mkConst ``NEnv.ctr) ρ k) iv)
        let pf := mkAppN (mkConst ``index_view) #[ρ, mkNatLit d, shapeE rest, rT.e, k, T, c, rT.pf, hk]
        return some ⟨rest, e, ← restate rest e pf t⟩
  return none

/-- A loop, `f^[n] x` or `Fin.foldl n f x`, as one StableHLO loop. -/
def loopRule (rec : Rec) (t : Lean.Expr) : M (Option R) := do
  let ctx ← read
  let ρ := ctx.ρ
  if t.isAppOfArity ``Fin.foldl 4 || t.isAppOfArity ``Nat.iterate 4 then
    let isFold := t.isAppOfArity ``Fin.foldl 4
    let (nE, f, x0) := if isFold then (t.getArg! 1, t.getArg! 2, t.getArg! 3)
      else (t.getArg! 2, t.getArg! 1, t.getArg! 3)
    let some n ← (evalNat nE).run
      | unsupported m!"Axle needs the number of steps of a loop to be a number:{indentExpr t}"
    let r0 ← rec.closed x0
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
        let rb ← withReader (fun c => { inStep c with inGrad := false }) (rec.closed body)
        unless rb.dims == r0.dims do
          unsupported m!"Axle needs each step of a loop to keep the shape of its state:{indentExpr t}"
        if rb.e.containsFVar u.fvarId! || rb.e.containsFVar i.fvarId! then
          unsupported m!"Axle cannot compile{indentExpr t}"
        return (rb.e, ← mkLambdaFVars #[u, i] rb.pf)
    let e := mkApp5 (mkConst ``Axle.Expr.loop) s (mkNatLit n) k r0.e step
    let rule := if isFold then ``loop_view else ``iterate_view
    let pf := mkAppN (mkConst rule) #[ρ, s, mkNatLit n, k, r0.e, step, x0, f, r0.pf, hstep]
    return some ⟨r0.dims, e, ← restate r0.dims e pf t⟩
  return none

/-- `let y := v; e`, with `v` computed once. -/
def letRule (rec : Rec) (t : Lean.Expr) : M (Option R) := do
  let ctx ← read
  let ρ := ctx.ρ
  if let .letE n ty v body _ := t then
    let rv ← rec.closed v
    let name ← freshName
    let ρ' := mkApp4 (mkConst ``NEnv.set) ρ (shapeE rv.dims) name
      (mkApp3 (mkConst ``Axle.Expr.eval) ρ (shapeE rv.dims) rv.e)
    let argE := mkApp2 (mkConst ``Axle.Expr.arg) (shapeE rv.dims) name
    return some (← withLocalDeclD n ty fun y => do
      let hyTy ← viewEq ρ' rv.dims argE y
      withLocalDeclD `h hyTy fun hy => do
        let before := (← get).conds.size
        let rb ← withReader (fun c => { c with ρ := ρ', leaves := c.leaves.push ⟨y, name, hy⟩ })
          (rec.closed (body.instantiate1 y))
        let hv ← mkExpectedTypeHint rv.pf (← viewEq ρ' rv.dims argE v)
        substConds before #[y, hy] #[v, hv]
        let pfB := (← mkLambdaFVars #[y, hy] rb.pf).beta #[v, hv]
        let e := mkApp5 (mkConst ``Axle.Expr.share) (shapeE rb.dims) (shapeE rv.dims) name rv.e rb.e
        let pf ← mkAppM ``share_view #[ρ, name, rv.e, rb.e, body.instantiate1 v, pfB]
        return ⟨rb.dims, e, ← restate rb.dims e pf t⟩)
  return none

/-- Mathlib's operations on whole vectors and matrices: products, `•`, arithmetic, negation,
transpose, the dot product, `0` and the identity matrix. -/
def wholeRule (rec : Rec) (t : Lean.Expr) : M (Option R) := do
  let ctx ← read
  let ρ := ctx.ρ
  let some ds ← dimsOf (← inferType t) | return none
  if ds.isEmpty then
    if t.isAppOfArity ``dotProduct 7 then
      let rv ← rec.closed (t.getArg! 5)
      let rw ← rec.closed (t.getArg! 6)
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
    let ra ← rec.closed (t.getArg! 4)
    let rv ← rec.closed (t.getArg! 5)
    let e := mkApp4 (mkConst ``mv) (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!) ra.e rv.e
    let pf ← mkAppM ``mulVec_view #[ρ, ra.e, rv.e, t.getArg! 4, t.getArg! 5, ra.pf, rv.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``HMul.hMul 6 && isMatrix then
    let ra ← rec.closed (t.getArg! 4)
    let rb ← rec.closed (t.getArg! 5)
    let e := mkApp5 (mkConst ``mm) (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!)
      (mkNatLit rb.dims[1]!) ra.e rb.e
    let pf ← mkAppM ``matmul_view #[ρ, ra.e, rb.e, t.getArg! 4, t.getArg! 5, ra.pf, rb.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``HSMul.hSMul 6 then
    let rc ← rec.closed (t.getArg! 4)
    let rv ← rec.closed (t.getArg! 5)
    let bc := (mkApp2 (mkConst ``bcAll) (shapeE ds) rc.e,
      mkAppN (mkConst ``bcAll_view) #[ρ, shapeE ds, rc.e, t.getArg! 4, rc.pf])
    let e := mkApp4 (mkConst ``bin) (shapeE ds) (mkConst ``StableHLO.BinaryFn.multiply) bc.1 rv.e
    let pf ← mkAppM ``binary_view
      #[ρ, mkConst ``StableHLO.BinaryFn.multiply, bc.1, rv.e, ← inferType bc.2 >>= fun ty => pure (ty.getArg! 2), t.getArg! 5, bc.2, rv.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if let some (f, x, y) := binFn? t then
    let rx ← rec.closed x
    let ry ← rec.closed y
    let e := mkApp4 (mkConst ``bin) (shapeE ds) (mkConst f) rx.e ry.e
    let pf ← mkAppM ``binary_view #[ρ, mkConst f, rx.e, ry.e, x, y, rx.pf, ry.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Neg.neg 3 then
    let rx ← rec.closed (t.getArg! 2)
    let e := mkApp3 (mkConst ``un) (shapeE ds) (mkConst ``StableHLO.UnaryFn.negate) rx.e
    let pf ← mkAppM ``unary_view #[ρ, mkConst ``StableHLO.UnaryFn.negate, rx.e, t.getArg! 2, rx.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Matrix.transpose 4 then
    let ra ← rec.closed (t.getArg! 3)
    let e := mkApp3 (mkConst ``tr) (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!) ra.e
    let pf ← mkAppM ``transpose_view #[ρ, ra.e, t.getArg! 3, ra.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Matrix.mulVec 7 then
    let ra ← rec.closed (t.getArg! 5)
    let rv ← rec.closed (t.getArg! 6)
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

end Axle.Reify
