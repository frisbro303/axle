import Axle.Compile.Derive

/-! # Reading a function as primitives

`@[axle]` reads the user's function, a term of Mathlib, as a term built from StableHLO's primitives
(`Axle/Trusted/Primitives.lean`) that is the same function by definition: `x + y` is `add`, `A * B`
is `matmul`, `⟪x, y⟫` is `dot`. Lean's kernel checks that the two are equal, so reading is not
trusted.

`⊞ i => e` and `∑ i, e` are read by batching: their body is read once, for every `i` at once, as a
tensor with a leading dimension for `i`. In it, `x i` is `x` itself, `A[j, i]` is `Aᵀ`, a term that
does not read `i` is broadcast, a product of matrices that read `i` is one batched product, and
`∑ i` reduces the dimension of `i`. A term read under indices is batched over all of them when it
reads any of them (`R.batched`), and otherwise is read once, outside them, and broadcast when
combined. -/

namespace Axle.Compile

open Lean Meta HLO

/-- A term read: the term of primitives, the shape of the user's term, and whether it is batched over
the indices in scope, so of shape `q ++ shape` for their dimensions `q`. -/
structure R where
  /-- The term of primitives. -/
  term : Expr
  /-- The shape of the user's term. -/
  shape : Shape
  /-- Whether it is batched over the indices in scope. -/
  batched : Bool

/-- What reading knows: the indices of the `⊞` and `∑` around, outermost first, with their
dimensions, and what each variable of the user's term was read as. -/
structure Ctx where
  /-- The indices in scope, with their dimensions. -/
  idx : Array (Expr × Nat) := #[]
  /-- What each variable was read as. -/
  vars : Std.HashMap FVarId R := {}

/-- Reading. -/
abbrev RM := ReaderT Ctx MetaM

/-- The dimensions of the indices in scope. -/
def batchDims : RM Shape := return (← read).idx.toList.map (·.2)

/-- A primitive applied. -/
def prim (n : Name) (args : Array Expr) : Expr := mkAppN (mkConst (`Axle.HLO ++ n)) args

/-- A shape as a term. -/
def sE (s : Shape) : Expr := toExpr s

/-- A term read, batched when indices are in scope and `batched`. -/
def mkR (term : Expr) (shape : Shape) (batched : Bool) : RM R :=
  return { term, shape, batched := batched && !(← read).idx.isEmpty }

/-- The term read, batched over the indices in scope: broadcast to them if it reads none. -/
def full (r : R) : RM Expr := do
  if r.batched then return r.term
  let q ← batchDims
  return (q.foldr (fun d (x, s) => (prim `broadcast #[sE [], mkNatLit d, sE s, x], d :: s))
    (r.term, r.shape)).1

/-- A tensor of shape `q ++ []` broadcast to `q ++ s`. -/
def bcastAfter (q s : Shape) (x : Expr) : Expr :=
  (s.foldr (fun d (x, t) => (prim `broadcast #[sE q, mkNatLit d, sE t, x], d :: t)) (x, [])).1

/-- Two terms read, as operands of one primitive: both unbatched, or both batched. The batch
dimensions, the two terms, and whether they are batched. -/
def both (a b : R) : RM (Shape × Expr × Expr × Bool) := do
  if a.batched || b.batched then return (← batchDims, ← full a, ← full b, true)
  return ([], a.term, b.term, false)

/-- The trailing arguments of `t` that are indices in scope. -/
def stripIdx (idx : Array (Expr × Nat)) (t : Expr) : Expr × Array Expr :=
  let args := t.getAppArgs
  let k := (args.reverse.toList.takeWhile fun a => idx.any (·.1 == a)).length
  (mkAppN t.getAppFn (args.extract 0 (args.size - k)), args.extract (args.size - k) args.size)

/-- **An entry at indices in scope**, `x i j …` for `x` read as `rx`: `x` broadcast along the
indices it is not read at, and its dimensions put in the order of the indices. -/
def entry (rx : R) (args : Array Expr) (s : Shape) : RM R := do
  let idx := (← read).idx
  let q := idx.toList.map (·.2)
  let mut found : Array Nat := #[]
  for a in args do
    let some p := idx.findIdx? (·.1 == a) | unsupported m!"Axle cannot read the index{indentExpr a}"
    if found.contains p then unsupported m!"Axle reads an index at most once in an entry, not{indentExpr (mkAppN rx.term args)}"
    found := found.push p
  let mut x := rx.term
  let mut dims := found.toList.map (q[·]!)
  let mut ls := found.toList
  for p in (List.range q.length).reverse do
    unless ls.contains p do
      x := prim `broadcast #[sE [], mkNatLit q[p]!, sE (dims ++ s), x]
      ls := p :: ls
      dims := q[p]! :: dims
  for _ in List.range q.length do
    for j in List.range (q.length - 1) do
      if ls[j]! > ls[j + 1]! then
        x := prim `transpose #[sE (dims.take j), mkNatLit dims[j]!, mkNatLit dims[j + 1]!,
          sE (dims.drop (j + 2) ++ s), x]
        ls := (ls.take j) ++ [ls[j + 1]!, ls[j]!] ++ ls.drop (j + 2)
        dims := (dims.take j) ++ [dims[j + 1]!, dims[j]!] ++ dims.drop (j + 2)
  mkR x s true

/-- The entry `t` of a tensor that reads indices, at `k` indices, with the indices pushed inside:
`(u + v) i` unfolded to `u i + v i`, `(A *ᵥ x) i` to the dot product of row `i` and `x`. -/
def pushIndex (idx : Array (Expr × Nat)) (t : Expr) (k : Nat) : MetaM (Option Expr) := do
  let mut t := t
  for _ in List.range 16 do
    let some t' ← unfoldDefinition? t | return none
    t ← whnfCore t'
    if (stripIdx idx t).2.size < k then return some t
  return none

/-- Whether a type is Mathlib's `Matrix`. -/
def isMatrix (ty : Expr) : MetaM Bool := return (← instantiateMVars ty).consumeMData.isAppOf ``Matrix

/-- **Read the term `t`** as a term of primitives. -/
def readT : Nat → Expr → RM R
  | 0, _ => unsupported m!"Axle cannot compile a term this deep"
  | fuel + 1, t => do
  let go := readT fuel
  let t := (← instantiateMVars t).consumeMData.headBeta
  if let .fvar id := t then
    if let some r := (← read).vars[id]? then return r
  let ctx ← read
  if !ctx.idx.isEmpty && !t.hasAnyFVar fun v =>
      ctx.idx.any (·.1 == .fvar v) || (ctx.vars[v]?.map (·.batched)).getD false then
    return ← withReader ({ · with idx := #[] }) (go t)
  if let .letE n ty v b _ := t then
    let rv ← go v
    let q ← batchDims
    let vty := mkApp (mkConst ``View) (sE (if rv.batched then q ++ rv.shape else rv.shape))
    return ← withLetDecl n vty rv.term fun y' => withLocalDeclD n ty fun y => do
      let rb ← withReader (fun c => { c with vars := c.vars.insert y.fvarId! { rv with term := y' } })
        (go (b.instantiate1 y))
      return { rb with term := ← mkLetFVars #[y'] rb.term }
  let (h, args) := stripIdx (← read).idx t
  if !args.isEmpty then
    let s ← dimsOfTerm t
    let rh ← go h
    if !rh.batched then return ← entry rh args s
    if let some t' ← pushIndex (← read).idx t args.size then return ← go t'
    unsupported m!"Axle reads an entry at an index of a tensor that reads indices itself, not{indentExpr t}"
  let s ← dimsOfTerm t
  let q ← batchDims
  let fullShape (r : R) := if r.batched then q ++ r.shape else r.shape
  let un (op : Name) (a : Expr) : RM R := do
    let r ← go a
    mkR (prim op #[sE (fullShape r), r.term]) s r.batched
  let bin (op : Name) (a b : Expr) : RM R := do
    let (q', a', b', bt) ← both (← go a) (← go b)
    mkR (prim op #[sE (q' ++ s), a', b']) s bt
  if t.isAppOfArity ``OfNat.ofNat 3 || t.isAppOfArity ``OfScientific.ofScientific 5 then
    let lit ← if t.isAppOfArity ``OfNat.ofNat 3 then (evalNat (t.getArg! 1)).run else pure none
    match s, lit with
    | [], _ => return ← mkR (prim `constant #[sE [], t]) [] false
    | [n, n'], some 1 => if n == n' then return ← mkR (prim `eye #[mkNatLit n]) s false
    | _, some 0 =>
      let zero ← mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none]
      return ← mkR (prim `constant #[sE s, zero]) s false
    | _, _ => pure ()
  if let .lam n dom b _ := t then
    let d :: rest := s | unsupported m!"Axle cannot compile{indentExpr t}"
    return ← withLocalDeclD n dom fun i => do
      let rb ← withReader (fun c => { c with idx := c.idx.push (i, d) }) (go (b.instantiate1 i))
      if rb.batched then mkR rb.term s true
      else mkR (prim `broadcast #[sE [], mkNatLit d, sE rest, rb.term]) s false
  if t.isAppOfArity ``DFunLike.coe 6 && (t.getArg! 4).isConstOf ``Matrix.of then
    return ← go (t.getArg! 5)
  if t.isAppOfArity ``Finset.sum 5 && (t.getArg! 3).isAppOf ``Finset.univ && s.isEmpty then
    let some [n] ← dimsOf (mkForall `i .default (t.getArg! 0) (mkConst ``Real))
      | unsupported m!"Axle sums over `Fin n`, not{indentExpr t}"
    let f := t.getArg! 4
    let name := if let .lam n .. := f then n else `i
    return ← withLocalDeclD name (t.getArg! 0) fun i => do
      let x ← withReader (fun c => { c with idx := c.idx.push (i, n) }) do
        full (← go (mkApp f i).headBeta)
      mkR (prim `reduce #[sE q, mkNatLit n, sE [], x]) [] true
  if t.isAppOfArity ``Neg.neg 3 then return ← un `negate (t.getArg! 2)
  if t.isAppOfArity ``_root_.abs 4 then return ← un `abs (t.getArg! 3)
  if t.isAppOfArity ``Real.exp 1 then return ← un `exponential (t.getArg! 0)
  if t.isAppOfArity ``Real.sqrt 1 then return ← un `sqrt (t.getArg! 0)
  if t.isAppOfArity ``HPow.hPow 6 && (← whnfR (← inferType (t.getArg! 5))).isConstOf ``Nat then
    if let some n ← (evalNat (t.getArg! 5)).run then
      if n ≥ 2 then
        let r ← go (t.getArg! 4)
        let sh := sE (fullShape r)
        let mut p := prim `square #[sh, r.term]
        for _ in [2:n] do p := prim `multiply #[sh, p, r.term]
        return ← mkR p s r.batched
  if t.isAppOfArity ``HSMul.hSMul 6 then
    if (← whnfR (← inferType (t.getArg! 4))).isConstOf ``Real then
      let (q', c, x, bt) ← both (← go (t.getArg! 4)) (← go (t.getArg! 5))
      return ← mkR (prim `multiply #[sE (q' ++ s), bcastAfter q' s c, x]) s bt
  if t.isAppOfArity ``HMul.hMul 6 && (← isMatrix (t.getArg! 0)) then
    let (a, b) := (t.getArg! 4, t.getArg! 5)
    let (q', a', b', bt) ← both (← go a) (← go b)
    match ← dimsOfTerm a, ← dimsOfTerm b with
    | [m, k], [_, n] => return ← mkR (prim `matmul #[sE q', mkNatLit m, mkNatLit k, mkNatLit n, a', b']) s bt
    | [m, k], [_] => return ← mkR (prim `mulVec #[sE q', mkNatLit m, mkNatLit k, a', b']) s bt
    | _, _ => unsupported m!"Axle cannot compile{indentExpr t}"
  if t.isAppOfArity ``HAdd.hAdd 6 then return ← bin `add (t.getArg! 4) (t.getArg! 5)
  if t.isAppOfArity ``HSub.hSub 6 then return ← bin `subtract (t.getArg! 4) (t.getArg! 5)
  if t.isAppOfArity ``HMul.hMul 6 then return ← bin `multiply (t.getArg! 4) (t.getArg! 5)
  if t.isAppOfArity ``HDiv.hDiv 6 && !(← isMatrix (t.getArg! 0)) then
    return ← bin `divide (t.getArg! 4) (t.getArg! 5)
  if t.isAppOfArity ``Matrix.mulVec 7 then
    let [m, k] ← dimsOfTerm (t.getArg! 5) | unsupported m!"Axle cannot compile{indentExpr t}"
    let (q', a', b', bt) ← both (← go (t.getArg! 5)) (← go (t.getArg! 6))
    return ← mkR (prim `mulVec #[sE q', mkNatLit m, mkNatLit k, a', b']) s bt
  if t.isAppOfArity ``Matrix.transpose 4 then
    let [m, n] ← dimsOfTerm (t.getArg! 3) | unsupported m!"Axle cannot compile{indentExpr t}"
    let r ← go (t.getArg! 3)
    let q' := if r.batched then q else []
    return ← mkR (prim `transpose #[sE q', mkNatLit m, mkNatLit n, sE [], r.term]) s r.batched
  if t.isAppOfArity ``dotProduct 7 then
    let [k] ← dimsOfTerm (t.getArg! 5) | unsupported m!"Axle cannot compile{indentExpr t}"
    let (q', a', b', bt) ← both (← go (t.getArg! 5)) (← go (t.getArg! 6))
    return ← mkR (prim `dot #[sE q', mkNatLit k, a', b']) s bt
  if let .const c _ := t.getAppFn then
    if ← unfoldable c then
      if let some t' ← unfoldDefinition? t then
        return ← go t'.headBeta
  unsupported m!"Axle cannot compile{indentExpr t}"

/-- **Read the function `f`**: the shapes of its inputs and of its result, the term of primitives
that is `f`, and the proof that it is. Each `∇` is first replaced by a term that computes it
(`gradients`); the rest is equal by definition, which Lean's kernel checks when `f.hlo_eq` is
declared, with no limit on the depth of the term. -/
def readFn (f : Expr) : MetaM (List Shape × Shape × Expr × Expr) := do
  let (ins, out) ← arity (← inferType f)
  let some val ← unfoldDefinition? f | unsupported m!"Axle compiles definitions, not{indentExpr f}"
  let val := val.headBeta
  lambdaBoundedTelescope val ins.length fun xs body => do
    unless xs.size == ins.length do
      unsupported m!"Axle compiles a function written with its arguments, `fun x y … => …`"
    let vars := Std.HashMap.ofList ((xs.toList.zip ins).map fun (x, s) => (x.fvarId!, { term := x, shape := s, batched := false }))
    let (body', eq?) ← gradients body
    let r ← (readT 100000 body').run { vars }
    let p ← mkLambdaFVars xs r.term
    let ty ← mkEq p f
    let pf ← match eq? with
      | none => mkEqRefl f
      | some eq => do
        let mut eq := eq
        for x in xs.reverse do
          eq ← mkFunExt (← mkLambdaFVars #[x] eq)
        mkEqSymm eq
    return (ins, out, p, ← mkExpectedTypeHint pf ty)

end Axle.Compile
