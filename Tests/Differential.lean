import Tests.Run

/-! # The axioms, tested against XLA

Axle's axioms say that XLA computes `Op.meaning` and `Prog.meaning`, on exact values. This test
checks that claim on many programs. `opF` and `progF` compute the meaning in floating
point, clause by clause as `Axle/Trusted/Semantics/Meaning.lean` defines it, so that a reviewer can
compare the two side by side. Each case is a program applying one operation, or a few, to
operands of generated shapes and parameters, including empty blocks, every dimension of `iota`, and
start indices out of range, which `dynamic_slice` clamps. It runs on XLA in `f32` and `f64`, and
its result must agree with `progF` up to rounding. The programs of `Tests/Ops.lean`, with
loops and shared values, run the same way on generated inputs.

The build fails if a case disagrees, or if an axiom's operation (`evidence`) is in no case. The
inputs avoid the two places where the meaning and floats part on purpose: square roots of negative
numbers and division by zero. -/

namespace Axle.Tests.Differential

open StableHLO

/-! ## The meaning, in floating point -/

/-- A tensor's entries in row-major order, as floats: booleans as `0` and `1`, integers exactly. -/
abbrev FV := Array Float

/-- Coordinate `d` of entry `q` of a tensor of shape `s`, in row-major order. -/
def coord (s : Shape) (q d : Nat) : Nat := (q / (s.drop (d + 1)).prod) % s.getD d 1

/-- A literal as a float: `FloatLit.val`, `ElemType.litVal`. -/
def litF : (e : ElemType) → e.Lit → Float
  | .float _, x => Float.ofInt x.num / x.den.toFloat
  | .i1, b => if b then 1 else 0
  | .i32, n => Float.ofInt n

/-- `UnaryFn.eval`, with `√x = 0` for negative `x` as in Lean. -/
def unaryF : UnaryFn → Float → Float
  | .negate, x => -x
  | .abs, x => x.abs
  | .sqrt, x => if x < 0 then 0 else x.sqrt
  | .exponential, x => x.exp
  | .sign, x => if x > 0 then 1 else if x < 0 then -1 else 0

/-- `BinaryFn.eval`, with `x / 0 = 0` as in Lean. -/
def binaryF : BinaryFn → Float → Float → Float
  | .add, x, y => x + y
  | .subtract, x, y => x - y
  | .multiply, x, y => x * y
  | .divide, x, y => if y == 0 then 0 else x / y

/-- The sum of `f j` for `j < n`. -/
def sumF (n : Nat) (f : Nat → Float) : Float := (List.range n).foldl (fun acc j => acc + f j) 0

/-- Entry `q` of `x`, or `0` past its end. -/
def at! (x : FV) (q : Nat) : Float := x.getD q 0

/-- **`Op.meaning`, in floating point**, clause by clause, on entries in row-major order, from the
operands `a 0`, `a 1`, …. -/
def opF {ins : List TensorType} {t : TensorType} (o : Op ins t) (a : Nat → FV) : FV :=
  match o with
  | .constant t c => Array.replicate t.shape.prod (litF t.elem c)
  | .iota s d => Array.ofFn (n := s.prod) fun q => (coord s q d).toFloat
  | .unary f _ _ => (a 0).map (unaryF f)
  | .binary f _ _ => Array.zipWith (binaryF f) (a 0) (a 1)
  | .compare .eq _ => Array.zipWith (fun x y => if x == y then 1 else 0) (a 0) (a 1)
  | .select _ => Array.ofFn (n := (a 1).size) fun q =>
    if at! (a 0) q != 0 then at! (a 1) q else at! (a 2) q
  | .broadcast _ s t => Array.ofFn (n := (s ++ t).prod) fun q => at! (a 0) (q % t.prod)
  | .dotGeneral _ b m k n lt rt =>
    let (M, K, N) := (m.prod, k.prod, n.prod)
    Array.ofFn (n := b.prod * M * N) fun q =>
      let (p, i, j) := (q / (M * N), (q / N) % M, q % N)
      sumF K fun l =>
        at! (a 0) (if lt then (p * K + l) * M + i else (p * M + i) * K + l) *
          at! (a 1) (if rt then (p * N + j) * K + l else (p * K + l) * N + j)
  | .transpose _ b s t =>
    let (S, T) := (s.prod, t.prod)
    Array.ofFn (n := b.prod * T * S) fun q =>
      let (p, j, i) := (q / (T * S), (q / S) % T, q % S)
      at! (a 0) ((p * S + i) * T + j)
  | .dynamicSlice _ n s =>
    if n = 0 then Array.replicate s.prod 0 else
    let c := (min (max (at! (a 1) 0) 0) (n - 1).toFloat).toUInt64.toNat
    Array.ofFn (n := s.prod) fun q => at! (a 0) (c * s.prod + q)
  | .reshape .. => a 0

/-- The position of a variable in scope. -/
def varIdx {Γ : Scope} {t : TensorType} : Var Γ t → Nat
  | .here => 0
  | .there v => varIdx v + 1

/-- The values of operands, from the values in scope. -/
def argsF {Γ : Scope} (env : List FV) : {ts : List TensorType} → Args Γ ts → List FV
  | [], .nil => []
  | _ :: _, .cons v rest => env.getD (varIdx v) #[] :: argsF env rest

/-- **`Prog.meaning`, in floating point**: operations in order, and a loop of `n` steps as a fold,
each step seeing its counter, then the state, then the enclosing scope. -/
def progF {Γ : Scope} {r : List TensorType} : Prog Γ r → List FV → List FV
  | .ret xs, env => argsF env xs
  | .op o xs body, env => progF body (opF o ((argsF env xs).getD · #[]) :: env)
  | .loop n init step body, env =>
    let final := (List.range n).foldl (fun S k => progF step (#[k.toFloat] :: (S ++ env)))
      (argsF env init)
    progF body (final ++ env)

/-! ## Running a case -/

/-- Tensors with the given entries, rounded to `ft`. -/
def tensors (ft : FloatType) : (ss : List Shape) → List (List Float) → Tensors ft ss
  | [], _ => ()
  | _ :: ss, xs => (.ofList (xs.headD []), tensors ft ss xs.tail)

/-- The entries of tensors. -/
def entries {ft : FloatType} : (ss : List Shape) → Tensors ft ss → List (List Float)
  | [], _ => []
  | _ :: ss, (x, xs) => x.toList :: entries ss xs

/-- How far apart results may be, relative to their size: rounding in `ft`. -/
def tolerance : FloatType → Float
  | .f32 => 1e-5
  | .f64 => 1e-12

/-- A program to run, with its inputs. -/
structure Case where
  /-- What it tests. -/
  name : String
  /-- The float type it runs in. -/
  ft : FloatType
  /-- The shapes of its inputs. -/
  ins : List Shape
  /-- The shape of its result. -/
  out : Shape
  /-- The program. -/
  prog : Prog (ins.map (ty ft)) [ty ft out]
  /-- Its inputs, in row-major order. -/
  inputs : List (List Float)

/-- Run a case on XLA and compare with `progF`: a description of the disagreement, if any. -/
def Case.run (c : Case) : IO (Option String) := do
  let xs := tensors c.ft c.ins c.inputs
  let r ← StableHLO.Prog.run (r := [c.out]) c.ft c.prog xs
  let got := r.1.toList
  let want := ((progF c.prog ((entries c.ins xs).map List.toArray)).headD #[]).toList
  let tol := tolerance c.ft
  let scale := want.foldl (fun m x => max m x.abs) 1
  let ok := got.length == want.length &&
    (got.zip want).all fun (a, b) => (a - b).abs ≤ tol * scale
  return if ok then none else some s!"{c.name} in {repr c.ft}: XLA {got.take 6}, meaning {want.take 6}"

/-! ## Generating cases -/

/-- A pseudo-random number from a seed and a position. -/
def rand (seed i : Nat) : Nat :=
  let x : UInt64 := (seed.toUInt64 * 0x9E3779B97F4A7C15) ^^^ (i.toUInt64 * 0xBF58476D1CE4E5B9)
  let x := (x ^^^ (x >>> 30)) * 0xBF58476D1CE4E5B9
  let x := (x ^^^ (x >>> 27)) * 0x94D049BB133111EB
  (x ^^^ (x >>> 31)).toNat

/-- A number in `lo, …, hi`. -/
def pick (seed i lo hi : Nat) : Nat := lo + rand seed i % (hi - lo + 1)

/-- A shape of up to `len` dimensions, each `1, …, 3`. -/
def shape (seed i len : Nat) : Shape :=
  (List.range (pick seed i 0 len)).map fun d => pick seed (i * 31 + d + 1) 1 3

/-- `n` entries in `[-1, 1]`, multiples of `1/16`, exact in both float types. -/
def values (seed i n : Nat) : List Float :=
  (List.range n).map fun q => ((pick seed (i * 1009 + q) 0 32 : Nat).toFloat - 16) / 16

/-- `n` entries that are often equal: small integers. -/
def smallInts (seed i n : Nat) : List Float :=
  (List.range n).map fun q => ((pick seed (i * 1013 + q) 0 2 : Nat).toFloat - 1)

/-- `n` entries away from zero, for divisors. -/
def nonzero (seed i n : Nat) : List Float :=
  (List.range n).map fun q =>
    let v := ((pick seed (i * 1019 + q) 4 16 : Nat).toFloat) / 16
    if pick seed (i * 1021 + q) 0 1 = 0 then v else -v

/-- A program applying `o` to its input. -/
def apply1 {ft : FloatType} {s t : Shape} (o : Op [ty ft s] (ty ft t)) : Prog [ty ft s] [ty ft t] :=
  .op o (.cons .here .nil) (.ret (.cons .here .nil))

/-- A program applying `o` to its two inputs. -/
def apply2 {ft : FloatType} {s s' t : Shape} (o : Op [ty ft s, ty ft s'] (ty ft t)) :
    Prog [ty ft s, ty ft s'] [ty ft t] :=
  .op o (.cons .here (.cons (.there .here) .nil)) (.ret (.cons .here .nil))

/-- An entrywise function of one operand. -/
def unaryCase (ft : FloatType) (f : UnaryFn) (s : Shape) (x : List Float) : Case :=
  ⟨s!"unary {repr f} on {s}", ft, [s], s, apply1 (.unary f ft s), [x]⟩

/-- An entrywise function of two operands. -/
def binaryCase (ft : FloatType) (f : BinaryFn) (s : Shape) (x y : List Float) : Case :=
  ⟨s!"binary {repr f} on {s}", ft, [s, s], s, apply2 (.binary f ft s), [x, y]⟩

/-- A batched contraction, with the contracting dimensions of each operand first or last. -/
def dotCase (ft : FloatType) (b m k n : Shape) (lt rt : Bool) (x y : List Float) : Case :=
  ⟨s!"dot_general {b} {m} {k} {n} {lt} {rt}", ft, [b ++ Shape.blocks lt m k, b ++ Shape.blocks rt k n],
    b ++ (m ++ n), apply2 (.dotGeneral ft b m k n lt rt), [x, y]⟩

/-- A batched transposition. -/
def transposeCase (ft : FloatType) (b s t : Shape) (x : List Float) : Case :=
  ⟨s!"transpose {b} {s} {t}", ft, [b ++ (s ++ t)], b ++ (t ++ s),
    apply1 (.transpose (.float ft) b s t), [x]⟩

/-- Broadcasting onto new leading dimensions. -/
def broadcastCase (ft : FloatType) (s t : Shape) (x : List Float) : Case :=
  ⟨s!"broadcast {s} {t}", ft, [t], s ++ t, apply1 (.broadcast (.float ft) s t), [x]⟩

/-- Reshaping `t` to its dimensions reversed. -/
def reshapeCase (ft : FloatType) (t : Shape) (x : List Float) : List Case :=
  if h : (ty ft t).shape.size = Shape.size t.reverse then
    [⟨s!"reshape {t} to {t.reverse}", ft, [t], t.reverse, apply1 (.reshape (ty ft t) t.reverse h),
      [x]⟩]
  else []

/-- A constant. -/
def constantCase (ft : FloatType) (s : Shape) (c : FloatLit) : Case :=
  ⟨s!"constant {c.num}/{c.den} on {s}", ft, [], s,
    .op (.constant (ty ft s) c) .nil (.ret (.cons .here .nil)), []⟩

/-- A comparison of two inputs choosing between two others. -/
def selectCase (ft : FloatType) (s : Shape) (x y a b : List Float) : Case :=
  ⟨s!"compare EQ and select on {s}", ft, [s, s, s, s], s,
    .op (.compare .eq (ty ft s)) (.cons .here (.cons (.there .here) .nil)) <|
    .op (.select (ty ft s)) (.cons .here (.cons (.there (.there (.there .here)))
      (.cons (.there (.there (.there (.there .here)))) .nil))) <|
    .ret (.cons .here .nil), [x, y, a, b]⟩

/-- Two `iota`s, compared, choosing between two inputs. -/
def iotaCase (ft : FloatType) (s : Shape) (d₁ d₂ : Fin s.length) (a b : List Float) : Case :=
  ⟨s!"iota {d₁} and {d₂} on {s}, compared", ft, [s, s], s,
    .op (.iota s d₁) .nil <| .op (.iota s d₂) .nil <|
    .op (.compare .eq ⟨s, .i32⟩) (.cons (.there .here) (.cons .here .nil)) <|
    .op (.select (ty ft s)) (.cons .here (.cons (.there (.there (.there .here)))
      (.cons (.there (.there (.there (.there .here)))) .nil))) <|
    .ret (.cons .here .nil), [a, b]⟩

/-- One slice along the leading dimension, at the constant start `i`. -/
def sliceCase (ft : FloatType) (n : Nat) (s : Shape) (i : Int) (x : List Float) : Case :=
  ⟨s!"dynamic_slice at {i} of {n :: s}", ft, [n :: s], 1 :: s,
    .op (.constant (.scalar .i32) i) .nil <| .op (.constant (.scalar .i32) (0 : Int)) .nil <|
    .op (.dynamicSlice (.float ft) n s)
      (.cons (.there (.there .here)) (.cons (.there .here) (zeros .here s.length))) <|
    .ret (.cons .here .nil), [x]⟩

/-- The cases of seed `seed`, in `ft`. -/
def cases (ft : FloatType) (seed : Nat) : List Case :=
  let s := shape seed 1 3
  let unary := [UnaryFn.negate, .abs, .sqrt, .exponential, .sign].map fun f =>
    let x := values seed 2 s.prod
    unaryCase ft f s (if f == .sqrt then x.map Float.abs else x)
  let binary := [BinaryFn.add, .subtract, .multiply, .divide].map fun f =>
    binaryCase ft f s (values seed 3 s.prod)
      (if f == .divide then nonzero seed 4 s.prod else values seed 4 s.prod)
  let (b, m, k, n) := (shape seed 5 2, shape seed 6 2, shape seed 7 2, shape seed 8 2)
  let (tb, ts, tt) := (shape seed 11 2, shape seed 12 2, shape seed 13 2)
  let (bs, bt) := (shape seed 15 2, shape seed 16 2)
  let t := shape seed 22 3
  let i := 1 :: shape seed 30 2
  let (sn, ss) := (pick seed 33 1 4, shape seed 34 2)
  unary ++ binary ++
  ([false, true].flatMap fun lt => [false, true].map fun rt =>
    dotCase ft b m k n lt rt (values seed 9 (b ++ (m ++ k)).prod) (values seed 10 (b ++ (k ++ n)).prod)) ++
  [transposeCase ft tb ts tt (values seed 14 (tb ++ (ts ++ tt)).prod),
    broadcastCase ft bs bt (values seed 17 bt.prod),
    constantCase ft s ⟨(pick seed 24 0 200 : Nat) - 100, pick seed 25 1 12⟩,
    selectCase ft s (smallInts seed 26 s.prod) (smallInts seed 27 s.prod) (values seed 28 s.prod)
      (values seed 29 s.prod)] ++
  reshapeCase ft t (values seed 23 t.prod) ++
  ((List.finRange i.length).flatMap fun d₁ => (List.finRange i.length).map fun d₂ =>
    iotaCase ft i d₁ d₂ (values seed 31 i.prod) (values seed 32 i.prod)) ++
  ([-2, -1, 0, 1, (sn : Int) - 1, sn, sn + 3].map fun j =>
    sliceCase ft sn ss j (values seed 35 (sn :: ss).prod))

/-- A compiled program of `Tests/Ops.lean`, on generated inputs. -/
def program (ft : FloatType) (seed : Nat) {ins : List Shape} {out : Shape} (name : String)
    (P : Program ins [out]) : List Case :=
  match P.compile ft with
  | some p => [⟨name, ft, ins, out, p, ins.zipIdx.map fun (s, j) => values seed (40 + j) s.prod⟩]
  | none => []

/-- The programs of `Tests/Ops.lean` with loops, shared values and several operations. -/
def programs (ft : FloatType) (seed : Nat) : List Case :=
  program ft seed "affine" affine ++ program ft seed "rowSum" rowSum ++
  program ft seed "runningSum" runningSum ++ program ft seed "shared" shared ++
  program ft seed "eye" opEye ++ program ft seed "batched matrix product" opBatchMatmul ++
  program ft seed "sum" opSum

/-- Every case: 12 seeds, in both float types. -/
def all : List Case :=
  [FloatType.f32, .f64].flatMap fun ft =>
    (List.range 12).flatMap fun seed => cases ft (seed + 1) ++ programs ft (seed + 1)

/-- What a case exercises: the kinds of its operations, `"while"` if it loops, and `"run"`. -/
def Case.kinds (c : Case) : List String :=
  progKinds c.prog ++ (if hasLoop c.prog then ["while"] else []) ++ ["run"]

open Lean in
/-- Run every case: the disagreements, and the axioms whose operation no case exercised. -/
def check : CoreM (List String) := do
  let mut bad := []
  for c in all do
    if let some e ← c.run then bad := bad ++ [e]
  let seen := all.flatMap Case.kinds
  for ax in (axleAxioms (← getEnv)).qsort (·.toString < ·.toString) do
    match evidence.lookup ax with
    | none => bad := bad ++ [s!"{ax}: no evidence named"]
    | some k => unless seen.contains k do bad := bad ++ [s!"{ax}: no case applies {k}"]
  return bad

/-- info: [] -/
#guard_msgs in #eval check

end Axle.Tests.Differential
