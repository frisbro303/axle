import Axle.Reify.Differentiable

/-! # Rules on whole tensors

The reifier's rules for terms without index variables: the names in scope, entries of arrays at
loop counters, loops, `let`, and Mathlib's operations on whole vectors and matrices. Each takes the
reifier's recursive calls (`Rec`), and is `none` when the term is not its construct. -/

namespace Axle.Reify

open Lean Meta Elab Term

/-- A name in scope: an input, or a variable of `let`, a loop or `∇`. -/
def leafRule (t : Lean.Expr) : M (Option Reified) := do
  let ctx ← read
  for leaf in ctx.leaves do
    if leaf.term == t then
      let ds ← dimsOfTerm t
      let e := mkApp3 (mkConst ``Axle.Expr.var) (← ctxE) (shapeE ds) (← idxAt leaf.depth)
      return some ⟨ds, e, ← restate ds e leaf.proof t⟩
  return none

/-- `T c`, entry `c` of an array at a loop counter `c`. -/
def counterRule (rec : Rec) (t : Lean.Expr) : M (Option Reified) := do
  let ctx ← read
  let ρ := ctx.ρ
  if t.isApp then
    let c := t.appArg!
    if let some (_, depth, m) := ctx.counters.find? fun (i, _, _) => i == c then
      let T := t.appFn!
      unless T.containsFVar c.fvarId! do
        let rT ← rec.closed T
        let d :: rest := rT.dims
          | unsupported m!"Axle cannot compile{indentExpr t}"
        unless d == m do
          unsupported m!"Axle reads entry `{c}` of an array at a loop counter only if the array has as many entries as the loop has steps:{indentExpr t}"
        let Γ ← ctxE
        let k ← idxAt depth
        let e := mkAppN (mkConst ``Axle.Expr.index) #[Γ, mkNatLit d, shapeE rest, rT.e, k]
        let iv := mkApp2 (mkConst ``Fin.val) (mkNatLit m) c
        let hk ← mkExpectedTypeHint (← mkEqRefl iv)
          (← mkEq (mkApp4 (mkConst ``Idx.get) Γ (mkConst ``Kind.counter) k ρ) iv)
        let pf := mkAppN (mkConst ``index_view)
          #[Γ, ρ, mkNatLit d, shapeE rest, rT.e, k, T, c, rT.pf, hk]
        return some ⟨rest, e, ← restate rest e pf t⟩
  return none

/-- A loop, `f^[n] x` or `Fin.foldl n f x`, as one StableHLO loop. Its step sees the counter, then
the state, in front of the variables in scope. -/
def loopRule (rec : Rec) (t : Lean.Expr) : M (Option Reified) := do
  let ctx ← read
  let ρ := ctx.ρ
  if t.isAppOfArity ``Fin.foldl 4 || t.isAppOfArity ``Nat.iterate 4 then
    let isFold := t.isAppOfArity ``Fin.foldl 4
    let (nE, f, x0) := if isFold then (t.getArg! 1, t.getArg! 2, t.getArg! 3)
      else (t.getArg! 2, t.getArg! 1, t.getArg! 3)
    let some n ← (evalNat nE).run
      | unsupported m!"Axle needs the number of steps of a loop to be a number:{indentExpr t}"
    let Γ ← ctxE
    let r0 ← rec.closed x0
    let s := shapeE r0.dims
    let (step, hstep) ← withLocalDeclD `u (mkApp (mkConst ``Value) s) fun u =>
      withLocalDeclD `i (mkApp (mkConst ``Fin) (mkNatLit n)) fun i => do
        let x := mkApp2 (mkConst ``Value.view) s u
        let body := if isFold then (mkApp2 f x i).headBeta else (mkApp f x).headBeta
        withVar (kindT r0.dims) u fun du =>
        withVar (mkConst ``Kind.counter) (mkApp2 (mkConst ``Fin.val) (mkNatLit n) i) fun di => do
          let leaf : Leaf := ⟨x, du, ← mkEqRefl x⟩
          let inStep (c : Context) : Context := { c with leaves := c.leaves.push leaf, inGrad := false }
          let rb ← withReader (fun c => { inStep c with counters := c.counters.push (i, di, n) })
            (rec.closed body)
          unless rb.dims == r0.dims do
            unsupported m!"Axle needs each step of a loop to keep the shape of its state:{indentExpr t}"
          if rb.e.containsFVar u.fvarId! || rb.e.containsFVar i.fvarId! then
            unsupported m!"Axle cannot compile{indentExpr t}"
          return (rb.e, ← mkLambdaFVars #[u, i] rb.pf)
    let e := mkAppN (mkConst ``Axle.Expr.loop) #[Γ, s, mkNatLit n, r0.e, step]
    let rule := if isFold then ``loop_view else ``iterate_view
    let pf := mkAppN (mkConst rule) #[Γ, ρ, s, mkNatLit n, r0.e, step, x0, f, r0.pf, hstep]
    return some ⟨r0.dims, e, ← restate r0.dims e pf t⟩
  return none

/-- `let y := v; e`, with `v` computed once, as the innermost variable of `e`. -/
def letRule (rec : Rec) (t : Lean.Expr) : M (Option Reified) := do
  let ctx ← read
  let ρ := ctx.ρ
  if let .letE n ty v body _ := t then
    let Γ ← ctxE
    let rv ← rec.closed v
    let value := mkApp4 (mkConst ``Axle.Expr.eval) Γ ρ (shapeE rv.dims) rv.e
    let (rbE, rbDims, pfB) ← withLocalDeclD n ty fun y =>
      withVar (kindT rv.dims) value fun d => do
        let Γ' ← ctxE
        let ρ' := (← read).ρ
        let argE := mkApp3 (mkConst ``Axle.Expr.var) Γ' (shapeE rv.dims) (← idxAt d)
        let hyTy ← viewEq Γ' ρ' rv.dims argE y
        withLocalDeclD `h hyTy fun hy => do
          let before ← recorded
          let rb ← withReader (fun c => { c with leaves := c.leaves.push ⟨y, d, hy⟩ })
            (rec.closed (body.instantiate1 y))
          let hv ← mkExpectedTypeHint rv.pf (← viewEq Γ' ρ' rv.dims argE v)
          substConds before #[y, hy] #[v, hv]
          return (rb.e, rb.dims, (← mkLambdaFVars #[y, hy] rb.pf).beta #[v, hv])
    let e := mkAppN (mkConst ``Axle.Expr.share) #[Γ, shapeE rbDims, shapeE rv.dims, rv.e, rbE]
    let pf := mkAppN (mkConst ``share_view)
      #[Γ, ρ, shapeE rbDims, shapeE rv.dims, rv.e, rbE, body.instantiate1 v, pfB]
    return some ⟨rbDims, e, ← restate rbDims e pf t⟩
  return none

/-- Mathlib's operations on whole vectors and matrices: products, `•`, arithmetic, negation,
transpose, the dot product, `0` and the identity matrix. -/
def wholeRule (rec : Rec) (t : Lean.Expr) : M (Option Reified) := do
  let ctx ← read
  let ρ := ctx.ρ
  let Γ ← ctxE
  let some ds ← dimsOf (← inferType t) | return none
  if ds.isEmpty then
    if t.isAppOfArity ``dotProduct 7 then
      let rv ← rec.closed (t.getArg! 5)
      let rw ← rec.closed (t.getArg! 6)
      let e := mkApp4 (mkConst ``dot) Γ (mkNatLit rv.dims[0]!) rv.e rw.e
      let pf ← mkAppM ``dot_view #[ρ, rv.e, rw.e, t.getArg! 5, t.getArg! 6, rv.pf, rw.pf]
      return some ⟨[], e, ← restate [] e pf t⟩
    return none
  let tyHead := (← whnfR (← inferType t)).getAppFn
  let isMatrix := tyHead.isConstOf ``Matrix
  let isZero ← if t.isAppOfArity ``OfNat.ofNat 3 then
      pure ((← evalNat (t.getArg! 1) |>.run) == some 0)
    else pure (t.isAppOfArity ``Zero.zero 2)
  if isZero then
    let zero := mkApp2 (mkConst ``number) Γ (← mkAppOptM ``OfNat.ofNat #[mkConst ``Rat, mkRawNatLit 0, none])
    let pz := mkApp2 (mkConst ``number_zero) Γ ρ
    let zR ← mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none]
    let e := mkApp3 (mkConst ``broadcastScalar) Γ (shapeE ds) zero
    let pf := mkAppN (mkConst ``broadcastScalar_view) #[Γ, ρ, shapeE ds, zero, zR, pz]
    return some ⟨ds, e, ← restate ds e pf t⟩
  let matVec ← if t.isAppOfArity ``HMul.hMul 6 && !isMatrix then
      pure ((← whnfR (t.getArg! 0)).getAppFn.isConstOf ``Matrix)
    else pure false
  let transposed? (x : Lean.Expr) : Option Lean.Expr :=
    if x.isAppOfArity ``Matrix.transpose 4 then some (x.getArg! 3) else none
  let mulVec (A V : Lean.Expr) : M Reified := do
    if let some A' := transposed? A then
      let ra ← rec.closed A'
      let rv ← rec.closed V
      let e := mkApp5 (mkConst ``mulVecT) Γ (mkNatLit ra.dims[1]!) (mkNatLit ra.dims[0]!) ra.e rv.e
      let pf ← mkAppM ``mulVecT_view #[ρ, ra.e, rv.e, A', V, ra.pf, rv.pf]
      return ⟨ds, e, ← restate ds e pf t⟩
    let ra ← rec.closed A
    let rv ← rec.closed V
    let e := mkApp5 (mkConst ``mulVec) Γ (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!) ra.e rv.e
    let pf ← mkAppM ``mulVec_view #[ρ, ra.e, rv.e, A, V, ra.pf, rv.pf]
    return ⟨ds, e, ← restate ds e pf t⟩
  if matVec then
    return some (← mulVec (t.getArg! 4) (t.getArg! 5))
  if t.isAppOfArity ``HMul.hMul 6 && isMatrix then
    let (A, B) := (t.getArg! 4, t.getArg! 5)
    let matmulT (lt rt : Bool) (A B : Lean.Expr) (thm : Name) : M Reified := do
      let ra ← rec.closed A
      let rb ← rec.closed B
      let (m, k) := if lt then (ra.dims[1]!, ra.dims[0]!) else (ra.dims[0]!, ra.dims[1]!)
      let n := if rt then rb.dims[0]! else rb.dims[1]!
      let flag (b : Bool) : Lean.Expr := Lean.mkConst (if b then ``Bool.true else ``Bool.false)
      let e := mkAppN (mkConst ``Reify.matmulT)
        #[Γ, mkNatLit m, mkNatLit k, mkNatLit n, flag lt, flag rt, ra.e, rb.e]
      let pf ← mkAppM thm #[ρ, ra.e, rb.e, A, B, ra.pf, rb.pf]
      return ⟨ds, e, ← restate ds e pf t⟩
    match transposed? A, transposed? B with
    | some A', some B' => return some (← matmulT true true A' B' ``matmulTT_view)
    | some A', none => return some (← matmulT true false A' B ``matmulTN_view)
    | none, some B' => return some (← matmulT false true A B' ``matmulNT_view)
    | none, none =>
      let ra ← rec.closed A
      let rb ← rec.closed B
      let e := mkApp6 (mkConst ``matmul) Γ (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!)
        (mkNatLit rb.dims[1]!) ra.e rb.e
      let pf ← mkAppM ``matmul_view #[ρ, ra.e, rb.e, A, B, ra.pf, rb.pf]
      return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``HSMul.hSMul 6 then
    let rc ← rec.closed (t.getArg! 4)
    let rv ← rec.closed (t.getArg! 5)
    let bc := (mkApp3 (mkConst ``broadcastScalar) Γ (shapeE ds) rc.e,
      mkAppN (mkConst ``broadcastScalar_view) #[Γ, ρ, shapeE ds, rc.e, t.getArg! 4, rc.pf])
    let e := mkApp5 (mkConst ``binary) Γ (shapeE ds) (mkConst ``StableHLO.BinaryFn.multiply) bc.1 rv.e
    let pf ← mkAppM ``binary_view
      #[ρ, mkConst ``StableHLO.BinaryFn.multiply, bc.1, rv.e, ← inferType bc.2 >>= fun ty => pure (ty.getArg! 2), t.getArg! 5, bc.2, rv.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if let some (f, x, y) := binFn? t then
    let rx ← rec.closed x
    let ry ← rec.closed y
    let e ← recordDivide (mkApp5 (mkConst ``binary) Γ (shapeE ds) (mkConst f) rx.e ry.e) f ds y rx ry
    let pf ← mkAppM ``binary_view #[ρ, mkConst f, rx.e, ry.e, x, y, rx.pf, ry.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Neg.neg 3 then
    let rx ← rec.closed (t.getArg! 2)
    let e := mkApp4 (mkConst ``unary) Γ (shapeE ds) (mkConst ``StableHLO.UnaryFn.negate) rx.e
    let pf ← mkAppM ``unary_view #[ρ, mkConst ``StableHLO.UnaryFn.negate, rx.e, t.getArg! 2, rx.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Matrix.transpose 4 then
    let ra ← rec.closed (t.getArg! 3)
    let e := mkApp4 (mkConst ``transpose) Γ (mkNatLit ra.dims[0]!) (mkNatLit ra.dims[1]!) ra.e
    let pf ← mkAppM ``transpose_view #[ρ, ra.e, t.getArg! 3, ra.pf]
    return some ⟨ds, e, ← restate ds e pf t⟩
  if t.isAppOfArity ``Matrix.mulVec 7 then
    return some (← mulVec (t.getArg! 5) (t.getArg! 6))
  let isOne ← if t.isAppOfArity ``OfNat.ofNat 3 then
      pure ((← evalNat (t.getArg! 1) |>.run) == some 1)
    else pure (t.isAppOfArity ``One.one 2)
  if isMatrix && isOne then
    match ds with
    | [m, n] =>
      unless m == n do return none
      let e := mkApp2 (mkConst ``Reify.eye) Γ (mkNatLit n)
      let pf := mkApp3 (mkConst ``eye_view) Γ ρ (mkNatLit n)
      return some ⟨ds, e, ← restate ds e pf t⟩
    | _ => return none
  return none

end Axle.Reify
