import Axle.Reify.Differentiable

/-! # Rules under index variables

Inside `⊞ i j => …` and `∑ j, …`, terms depend on index variables, and are reified as tensors over
them. These are the rules for such terms: entrywise functions, sums, entries `T i j` of tensors in
any order, batched products and transposes, and `⊞ b` bodies compiled once and batched
(`batchRule`). Each takes the reifier's recursive calls (`Rec`). -/

namespace Axle.Reify

open Lean Meta Elab Term

/-- A number under the index variables `Γ`: `x ^ 2`, an entrywise function of one or two
numbers, or a sum `∑ j, e`. -/
def scalarRule (rec : Rec) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) :
    M (Option Reified) := do
  let ds := Γ.toList.map (·.2)
  let target ← lam Γ b
  if b.isAppOfArity ``HPow.hPow 6 then
    if (← evalNat (b.getArg! 5) |>.run) == some 2 then
      let r ← rec.scalar Γ (b.getArg! 4)
      let e := mkApp3 (mkConst ``square) (← ctxE) (shapeE ds) r.e
      let pf ← mkAppM ``square_view #[(← read).ρ, r.e, ← lam Γ (b.getArg! 4), r.pf]
      return some ⟨ds, e, ← restate ds e pf target⟩
  if let some (f, x) := unFn? b then
    let r ← rec.scalar Γ x
    let s := shapeE ds
    let e ← recordUnary (mkApp4 (mkConst ``unary) (← ctxE) s (mkConst f) r.e) f ds (← lam Γ x) r
    let pf ← mkAppM ``unary_view #[(← read).ρ, mkConst f, r.e, ← lam Γ x, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  if let some (f, x, y) := binFn? b then
    let rx ← rec.scalar Γ x
    let ry ← rec.scalar Γ y
    let s := shapeE ds
    let e ← recordDivide (mkApp5 (mkConst ``binary) (← ctxE) s (mkConst f) rx.e ry.e) f ds
      (← lam Γ y) rx ry
    let pf ← mkAppM ``binary_view
      #[(← read).ρ, mkConst f, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  if b.isAppOfArity ``Finset.sum 5 then
    let body := b.getArg! 4
    let idxTy ← whnfR (b.getArg! 0)
    let some k ← (if idxTy.isAppOfArity ``Fin 1 then evalNat (idxTy.getArg! 0) |>.run
      else pure none) | unsupported m!"Axle supports sums over `Fin n` only:{indentExpr b}"
    unless (b.getArg! 3).isAppOf ``Finset.univ do
      unsupported m!"Axle supports sums over all of `Fin n` only:{indentExpr b}"
    return some (← withLocalDeclD `j idxTy fun j => do
      let r ← rec.scalar (Γ.push (j, k)) (body.beta #[j]).headBeta
      let e := mkApp4 (mkConst ``sumLast) (← ctxE) (shapeE ds) (mkNatLit k) r.e
      let pf := mkAppN (mkConst ``sumLast_view)
        #[← ctxE, (← read).ρ, shapeE ds, mkNatLit k, r.e, ← lam (Γ.push (j, k)) (body.beta #[j]), r.pf]
      return ⟨ds, e, ← restate ds e pf target⟩)
  return none

/-- `⟪x, y⟫` of vectors that depend on the index variables, one batched dot product. -/
def batchedDotRule (rec : Rec) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) :
    M (Option Reified) := do
  let ds := Γ.toList.map (·.2)
  let target ← lam Γ b
  if !Γ.isEmpty && b.isAppOfArity ``dotProduct 7 then
    let (x, y) := (b.getArg! 5, b.getArg! 6)
    if let some [n] ← dimsOf (← inferType x) then
      let rx ← rec.any Γ x
      let ry ← rec.any Γ y
      let e := mkAppN (mkConst ``batchDot) #[← ctxE, shapeE ds, mkNatLit n, rx.e, ry.e]
      let pf ← mkAppM ``batchDot_view #[(← read).ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
      return some ⟨ds, e, ← restate ds e pf target⟩
  return none

/-- `T i j …`, a tensor without index variables applied to index variables. -/
def indexedRule (rec : Rec) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M (Option Reified) := do
  let args := b.getAppArgs
  let k := (args.reverse.takeWhile fun a => Γ.any fun (i, _) => a == i).size
  if k == 0 then return none
  let T := mkAppN b.getAppFn (args.extract 0 (args.size - k))
  if Γ.any fun (i, _) => T.containsFVar i.fvarId! then return none
  let idx := (args.extract (args.size - k) args.size).toList.map fun a =>
    (Γ.findIdx? fun (i, _) => a == i).getD 0
  let ds := Γ.toList.map (·.2)
  let target ← lam Γ b
  let r ← rec.closed T
  let ρ := (← read).ρ
  let n := ds.length
  if idx == List.range n then return some ⟨ds, r.e, ← restate ds r.e r.pf target⟩
  if idx.length < n && idx == (List.range idx.length).map (· + (n - idx.length)) then
    let pre := shapeE (ds.take (n - idx.length))
    let e := mkApp4 (mkConst ``broadcast) (← ctxE) pre (shapeE r.dims) r.e
    let pf := mkAppN (mkConst ``broadcast_view) #[← ctxE, ρ, pre, shapeE r.dims, r.e, T, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  match n, idx with
  | 2, [1, 0] =>
    let e := mkApp4 (mkConst ``transpose) (← ctxE) (mkNatLit r.dims[0]!) (mkNatLit r.dims[1]!) r.e
    let pf ← mkAppM ``transpose_view #[ρ, r.e, T, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  | 2, [0] =>
    let e := mkApp4 (mkConst ``columns) (← ctxE) (mkNatLit ds[0]!) (mkNatLit ds[1]!) r.e
    let pf ← mkAppOptM ``columns_view #[← ctxE, ρ, none, mkNatLit ds[1]!, r.e, T, r.pf]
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
      e := mkApp4 (mkConst ``broadcast) (← ctxE) pre (shapeE r.dims) r.e
      pf := mkAppN (mkConst ``broadcast_view) #[← ctxE, ρ, pre, shapeE r.dims, r.e, T, r.pf]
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
      let e' := mkApp5 (mkConst ``moveLast) (← ctxE) bS (mkNatLit (dim l)) tS e
      pf := mkAppN (mkConst ``moveLast_view) #[← ctxE, ρ, bS, mkNatLit (dim l), tS, e, V, pf]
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
def appliedRule (rec : Rec) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M (Option Reified) := do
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
        let r ← rec.any pre T
        let ds := Γ.toList.map (·.2)
        return some ⟨ds, r.e, ← restate ds r.e r.pf (← lam Γ b)⟩
    k := k - 1
  return none

/-- A product, a matrix times a vector or a transpose of tensors that depend on the index
variables `Γ`: one batched operation, with them as its batch dimensions. -/
def batchedRule (rec : Rec) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) (bd : List Nat) :
    M (Option Reified) := do
  let ds := Γ.toList.map (·.2)
  let all := ds ++ bd
  let ρ := (← read).ρ
  let target ← lam Γ b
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
            let rx ← rec.any Γ x
            let ry ← rec.any Γ y
            let e := mkAppN (mkConst ``batchMatmul) #[← ctxE, shapeE ds, mkNatLit m, mkNatLit k, mkNatLit n, rx.e, ry.e]
            let pf ← mkAppM ``batchMatmul_view #[ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
            return some ⟨all, e, ← restate all e pf target⟩
        | [m, k], [k'] =>
          if k == k' then
            let rx ← rec.any Γ x
            let ry ← rec.any Γ y
            let e := mkAppN (mkConst ``batchMulVec) #[← ctxE, shapeE ds, mkNatLit m, mkNatLit k, rx.e, ry.e]
            let pf ← mkAppM ``batchMulVec_view #[ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
            return some ⟨all, e, ← restate all e pf target⟩
        | _, _ => pure ()
    if b.isAppOfArity ``Matrix.transpose 4 then
      let x := b.getArg! 3
      if let some [m, n] ← dimsOf (← inferType x) then
        let rx ← rec.any Γ x
        let e := mkAppN (mkConst ``batchTranspose) #[← ctxE, shapeE ds, mkNatLit m, mkNatLit n, rx.e]
        let pf ← mkAppM ``batchTranspose_view #[ρ, shapeE ds, rx.e, ← lam Γ x, rx.pf]
        return some ⟨all, e, ← restate all e pf target⟩
  return none

/-- A batched term `T b` of a `⊞ b` body: the term, the shape `sT` of `T b`, `T` reified, the context
and environment it was reified in, and the depth of the variable holding it. -/
structure Entry where
  /-- The term `T b`. -/
  term : Lean.Expr
  /-- The shape of `T b`. -/
  shape : List Nat
  /-- `T`, reified. -/
  r : Reified
  /-- The context `T` was reified in. -/
  Γ : Lean.Expr
  /-- The environment `T` was reified in. -/
  ρ : Lean.Expr
  /-- The depth of the variable holding `T`. -/
  depth : Nat

/-- Reify each batched term `T b` of `Ts`, as a batch of shape `d :: sT`, one after the other, each
held by a new variable, and continue with them. -/
def withEntries {α : Type} (rec : Rec) (d : Nat) : List Lean.Expr → Array Entry →
    (Array Entry → M α) → M α
  | [], acc, k => k acc
  | Tb :: Ts, acc, k => do
    let rT ← withReader (fun c => { c with inGrad := false }) (rec.closed Tb.appFn!)
    let d' :: sT := rT.dims | unsupported m!"Axle cannot batch{indentExpr Tb}"
    unless d' == d do unsupported m!"Axle cannot batch{indentExpr Tb}"
    let Γj ← ctxE
    let ρj := (← read).ρ
    let value := mkApp4 (mkConst ``Axle.Expr.eval) Γj ρj (shapeE rT.dims) rT.e
    withVar (kindT rT.dims) value fun depth =>
      withEntries rec d Ts (acc.push ⟨Tb, sT, rT, Γj, ρj, depth⟩) k

/-- The batching that keeps each variable of the kinds `ks`, innermost first. -/
def keepAll (d : Lean.Expr) : List Lean.Expr → Lean.Expr
  | [] => mkApp (mkConst ``Batch.nil) d
  | k :: ks => mkApp5 (mkConst ``Batch.keep) d (ctxOf ks) (ctxOf ks) k (keepAll d ks)

/-- **A `⊞ b` whose body `let`, a loop or `∇` keeps from being batched rule by rule**: each `T b`
in it is reified as a batch and held by a variable, the body is compiled once, for one position
`b`, with each `T b` the slice of its variable, and batched with `Expr.vmap`. `vmap_view` proves the
batch is `⊞ b => body`. -/
def batchRule (rec : Rec) (t : Lean.Expr) (d : Nat) (bd : List Nat) : M Reified := do
  let t' := if t.isAppOfArity ``DFunLike.coe 6 && (t.getArg! 4).isConstOf ``Matrix.of
    then t.getArg! 5 else t
  let .lam bn bty body _ := t' | unsupported m!"Axle cannot compile{indentExpr t}"
  let outer := (← read).kinds.toList.reverse
  let n0 := outer.length
  let dE := mkNatLit d
  let (eF, pfF) ← withLocalDeclD bn bty fun b => do
    let bodyB := body.instantiate1 b
    let Ts := batchedTerms b bodyB #[]
    withEntries rec d Ts.toList #[] fun entries => do
      let Γ'' ← ctxE
      let ρ'' := (← read).ρ
      let mut β := keepAll dE outer
      let mut slices : List Lean.Expr := outer
      for en in entries do
        β := mkApp5 (mkConst ``Batch.batch) dE (ctxOf slices) en.Γ (shapeE en.shape) β
        slices := kindT en.shape :: slices
      let Γb := ctxOf slices
      let ρb := mkAppN (mkConst ``Batch.slice) #[dE, b, Γb, Γ'', β, ρ'']
      let m := entries.size
      let decls := entries.toList.zipIdx.flatMap fun (en, j) =>
        [(`y, fun (_ : Array Lean.Expr) => inferType en.term),
         (`hy, fun (acc : Array Lean.Expr) => do
            let x := mkApp3 (mkConst ``Axle.Expr.var) Γb (shapeE en.shape) (idxIn slices (m - 1 - j))
            viewEq Γb ρb en.shape x acc.back!)]
      let (e, pfB) ← withLocalDecls' decls #[] fun xs => do
        let ys := (List.range m).map fun j => xs[2 * j]!
        let hys := (List.range m).map fun j => xs[2 * j + 1]!
        let mut body' := bodyB
        for (en, y) in entries.toList.zip ys do
          body' := body'.replace fun x => if x == en.term then some y else none
        if body'.containsFVar b.fvarId! then
          unsupported m!"Axle batches a `⊞ b` only through terms `T b`, with `b` last:{indentExpr t}"
        let leaves := ((ys.zip hys).zipIdx).map fun ((y, hy), j) =>
          ({ term := y, depth := n0 + j, proof := hy } : Leaf)
        let slicesArr := slices.reverse.toArray
        let inBody (c : Context) : Context := { c with kinds := slicesArr, ρ := ρb, inGrad := false }
        let r ← withReader (fun c => { inBody c with leaves := c.leaves ++ leaves.toArray })
          (rec.any #[] body')
        unless r.dims == bd do unsupported m!"Axle cannot batch{indentExpr t}"
        if r.e.containsFVar b.fvarId! then unsupported m!"Axle cannot batch{indentExpr t}"
        let mut pf ← mkLambdaFVars xs r.pf
        let mut args : Array Lean.Expr := #[]
        for (en, j) in entries.toList.zipIdx do
          let full := d :: en.shape
          let x := idxIn slices (m - 1 - j)
          let x' ← withReader (fun c => c) (idxAt en.depth)
          let V := mkApp4 (mkConst ``Axle.Expr.eval) en.Γ en.ρ (shapeE full) en.r.e
          let hx ← mkExpectedTypeHint (← mkEqRefl (mkApp3 (mkConst ``Axle.Expr.var) Γ'' (shapeE full) x'))
            (← mkEq (mkAppN (mkConst ``Batch.var) #[dE, Γb, Γ'', β, shapeE en.shape, x])
              (mkApp3 (mkConst ``Axle.Expr.var) Γ'' (shapeE full) x'))
          let hval ← mkExpectedTypeHint (← mkEqRefl V)
            (← mkEq (mkApp4 (mkConst ``Idx.get) Γ'' (kindT full) x' ρ'') V)
          let leafPf := mkAppN (mkConst ``slice_leaf)
            #[Γ'', ρ'', dE, Γb, β, shapeE en.shape, x, x', hx, V, hval, en.term.appFn!, en.r.pf, b]
          args := args.push en.term |>.push leafPf
        pf := pf.beta args
        return (r.e, ← mkLambdaFVars #[b] pf)
      let eV := mkAppN (mkConst ``Expr.vmap) #[dE, Γb, Γ'', β, shapeE bd, e]
      let pfV := mkAppN (mkConst ``vmap_view) #[Γ'', ρ'', dE, Γb, β, shapeE bd, e, t, pfB]
      let mut eF := eV
      for en in entries.reverse do
        eF := mkAppN (mkConst ``Axle.Expr.share) #[en.Γ, shapeE (d :: bd), shapeE (d :: en.shape), en.r.e, eF]
      return (eF, pfV)
  return ⟨d :: bd, eF, ← restate (d :: bd) eF pfF t⟩

end Axle.Reify
