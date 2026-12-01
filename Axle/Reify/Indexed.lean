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
    M (Option R) := do
  let ds := Γ.toList.map (·.2)
  let target ← lam Γ b
  if b.isAppOfArity ``HPow.hPow 6 then
    if (← evalNat (b.getArg! 5) |>.run) == some 2 then
      let r ← rec.scalar Γ (b.getArg! 4)
      let k ← freshName
      let e := mkApp3 (mkConst ``sq) (shapeE ds) k r.e
      let pf ← mkAppM ``square_view #[(← read).ρ, k, r.e, ← lam Γ (b.getArg! 4), r.pf]
      return some ⟨ds, e, ← restate ds e pf target⟩
  if let some (f, x) := unFn? b then
    let r ← rec.scalar Γ x
    let s := shapeE ds
    let e := mkApp3 (mkConst ``un) s (mkConst f) r.e
    recordUnary f ds (← lam Γ x) r
    let pf ← mkAppM ``unary_view #[(← read).ρ, mkConst f, r.e, ← lam Γ x, r.pf]
    return some ⟨ds, e, ← restate ds e pf target⟩
  if let some (f, x, y) := binFn? b then
    let rx ← rec.scalar Γ x
    let ry ← rec.scalar Γ y
    let s := shapeE ds
    let e := mkApp4 (mkConst ``bin) s (mkConst f) rx.e ry.e
    recordDivide f ds (← lam Γ y) rx ry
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
      let e := mkApp3 (mkConst ``sumAll) (shapeE ds) (mkNatLit k) r.e
      let pf := mkAppN (mkConst ``sumAll_view)
        #[(← read).ρ, shapeE ds, mkNatLit k, r.e, ← lam (Γ.push (j, k)) (body.beta #[j]), r.pf]
      return ⟨ds, e, ← restate ds e pf target⟩)
  return none

/-- `⟪x, y⟫` of vectors that depend on the index variables, one batched dot product. -/
def batchedDotRule (rec : Rec) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) :
    M (Option R) := do
  let ds := Γ.toList.map (·.2)
  let target ← lam Γ b
  if !Γ.isEmpty && b.isAppOfArity ``dotProduct 7 then
    let (x, y) := (b.getArg! 5, b.getArg! 6)
    if let some [n] ← dimsOf (← inferType x) then
      let rx ← rec.any Γ x
      let ry ← rec.any Γ y
      let e := mkAppN (mkConst ``bdt) #[shapeE ds, mkNatLit n, rx.e, ry.e]
      let pf ← mkAppM ``bdt_view #[(← read).ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
      return some ⟨ds, e, ← restate ds e pf target⟩
  return none

/-- `T i j …`, a tensor without index variables applied to index variables. -/
def indexedRule (rec : Rec) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M (Option R) := do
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
def appliedRule (rec : Rec) (Γ : Array (Lean.Expr × Nat)) (b : Lean.Expr) : M (Option R) := do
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
    M (Option R) := do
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
            let e := mkAppN (mkConst ``bmm) #[shapeE ds, mkNatLit m, mkNatLit k, mkNatLit n, rx.e, ry.e]
            let pf ← mkAppM ``bmm_view #[ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
            return some ⟨all, e, ← restate all e pf target⟩
        | [m, k], [k'] =>
          if k == k' then
            let rx ← rec.any Γ x
            let ry ← rec.any Γ y
            let e := mkAppN (mkConst ``bmv) #[shapeE ds, mkNatLit m, mkNatLit k, rx.e, ry.e]
            let pf ← mkAppM ``bmv_view #[ρ, shapeE ds, rx.e, ry.e, ← lam Γ x, ← lam Γ y, rx.pf, ry.pf]
            return some ⟨all, e, ← restate all e pf target⟩
        | _, _ => pure ()
    if b.isAppOfArity ``Matrix.transpose 4 then
      let x := b.getArg! 3
      if let some [m, n] ← dimsOf (← inferType x) then
        let rx ← rec.any Γ x
        let e := mkAppN (mkConst ``btr) #[shapeE ds, mkNatLit m, mkNatLit n, rx.e]
        let pf ← mkAppM ``btr_view #[ρ, shapeE ds, rx.e, ← lam Γ x, rx.pf]
        return some ⟨all, e, ← restate all e pf target⟩
  return none

/-- **A `⊞ b` whose body `let`, a loop or `∇` keeps from being batched rule by rule**: its body is
compiled once, for one position `b`, with each `T b` in it a fresh input, and batched with
`Expr.vmap`, with each input bound to all of `T`. `vmap_view` proves the batch is `⊞ b => body`. -/
def batchRule (rec : Rec) (t : Lean.Expr) (d : Nat) (bd : List Nat) : M R := do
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
      let rT ← withReader (fun c => { c with ρ := ρc, inGrad := false }) (rec.closed T)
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
        (rec.any #[] body')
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

end Axle.Reify
