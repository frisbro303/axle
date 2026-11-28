import Axle.Term.Term
import Axle.Trusted.Print

/-! # Trusted: programs as StableHLO

**Everything in `Axle/Trusted/` is assumed, not proven.** `Term.toStableHLO` lowers a program
(`Term`) to a typed StableHLO program (`StableHLO.Prog`), computing in the floating-point type `ft`.
Each operation lowers to one StableHLO operation, except `identity` (`iota`, `compare`, `select`),
`scale` (`broadcast_in_dim`, `multiply`) and `sum` (a `reduce` with `add`), plus the constants these
need. A loop of `n` steps lowers to one `stablehlo.while` whose `i32` counter `k` runs
`0, …, n-1`. At the start of step `k`, entry `k` of each array the loop goes over is read with
`dynamic_slice` and `reshape`.

The lowering is typed: a tensor of shape `s` becomes a StableHLO value of type `⟨s, ft⟩`, so the
StableHLO program is well typed by construction.

What is trusted: on XLA, the StableHLO `Lower.op o` emits computes the meaning `Op.meaning o`, in
`ft` arithmetic. That is, the results are those of the exact meaning up to the rounding of each
floating-point operation, which Axle does not analyse. This fails where floats have no counterpart
of the meaning: division by zero and square roots of negative numbers (whose meaning is `0` in Lean,
while XLA returns infinity or NaN), and overflow. Also trusted: the lowered program computes the
steps of the program in order, as `Term.meaning` composes them, and step `k` of a loop reads entry
`k` of its arrays (counters are `i32`, exact below `2³¹`). -/

namespace Axle

namespace Lower

open StableHLO (TensorType ElemType FloatType Ren)

variable (ft : FloatType)

/-- The StableHLO type of a tensor of shape `s`. -/
abbrev ty (s : Shape) : TensorType := ⟨s, ft.elem⟩

/-- A float literal of type `ft`. -/
def float : (ft : FloatType) → Float → ft.elem.Lit
  | .f32, x => x.toFloat32
  | .f64, x => x

/-- The float nearest (for `f32`, up to double rounding) to a rational: `num / den` in `Float`,
then rounded to `ft`. -/
def ofRat (q : ℚ) : ft.elem.Lit := float ft (Float.ofInt q.num / Float.ofNat q.den)

/-- StableHLO's entrywise function of one operand for `f`. -/
def unary : UnOp → StableHLO.UnaryFn
  | .neg => .negate
  | .abs => .abs
  | .sqrt => .sqrt
  | .exp => .exponential

/-- StableHLO's entrywise function of two operands for `f`. -/
def binary : BinOp → StableHLO.BinaryFn
  | .add => .add
  | .sub => .subtract
  | .mul => .multiply
  | .div => .divide

/-- What comes after lowering something with results of types `ts` in scope `Δ`: the rest of the
program, in a scope `Δ'` that extends `Δ`, from the results. -/
abbrev Cont (Δ : StableHLO.Scope) (ts r : List TensorType) : Type :=
  ∀ {Δ' : StableHLO.Scope}, Ren Δ Δ' → StableHLO.Args Δ' ts → StableHLO.Prog Δ' r

/-- Apply one operation with one result, then continue. -/
def op1 {Δ : StableHLO.Scope} {ins : List TensorType} {t : TensorType} {r : List TensorType}
    (o : StableHLO.Op ins [t]) (xs : StableHLO.Args Δ ins) (k : Cont Δ [t] r) :
    StableHLO.Prog Δ r :=
  .op o xs (k .there (.cons .here .nil))

/-- **The StableHLO of an operation** (trusted), applied to the operands `xs`. -/
def op {ins outs : List Shape} {r : List TensorType} {Δ : StableHLO.Scope} :
    Op ins outs → StableHLO.Args Δ (ins.map (ty ft)) → Cont Δ (outs.map (ty ft)) r →
    StableHLO.Prog Δ r
  | .const s c, _, k => op1 (.constant (ty ft s) (ofRat ft c)) .nil k
  | .identity n, _, k =>
    .op (.iota [n, n] .i32 ⟨0, by simp⟩) .nil <|
    .op (.iota [n, n] .i32 ⟨1, by simp⟩) .nil <|
    .op (.compare .eq ⟨[n, n], .i32⟩) (.cons (.there .here) (.cons .here .nil)) <|
    .op (.constant (ty ft [n, n]) (ofRat ft 1)) .nil <|
    .op (.constant (ty ft [n, n]) (ofRat ft 0)) .nil <|
    .op (.select (ty ft [n, n])) (.cons (.there (.there .here)) (.cons (.there .here) (.cons .here .nil))) <|
    k (fun v => .there (.there (.there (.there (.there (.there v)))))) (.cons .here .nil)
  | .unary f s, xs, k => op1 (.unary (unary f) (ty ft s)) xs k
  | .binary f s, xs, k => op1 (.binary (binary f) (ty ft s)) xs k
  | .scale s, .cons c (.cons a .nil), k =>
    .op (.broadcast ft.elem s []) (.cons c .nil) <|
    .op (.binary .multiply (ty ft s)) (.cons (.cast (by simp) .here) (.cons (.there a) .nil)) <|
    k (fun v => .there (.there v)) (.cons .here .nil)
  | .matmul m k n, xs, c => op1 (.dotGeneral ft.elem [m] [k] [n]) xs c
  | .mulVec m n, xs, k => op1 (.dotGeneral ft.elem [m] [n] []) xs k
  | .dot n, xs, k => op1 (.dotGeneral ft.elem [] [n] []) xs k
  | .transpose m n, xs, k => op1 (.transpose ft.elem [m] [n]) xs k
  | .sum n, .cons v .nil, k =>
    .op (.constant (ty ft []) (ofRat ft 0)) .nil <|
    .op (.reduce .add ft.elem [] [n]) (.cons (.there v) (.cons .here .nil)) <|
    k (fun v => .there (.there v)) (.cons .here .nil)

/-- The StableHLO variable of each variable of an Axle scope `Γ`. -/
abbrev Env (Γ : Scope) (Δ : StableHLO.Scope) : Type :=
  ∀ {s : Shape}, Var Γ s → StableHLO.Var Δ (ty ft s)

/-- Arguments as StableHLO operands. -/
def args {Γ : Scope} {Δ : StableHLO.Scope} (ρ : Env ft Γ Δ) :
    {ss : List Shape} → Args Γ ss → StableHLO.Args Δ (ss.map (ty ft))
  | [], .nil => .nil
  | _ :: _, .cons v rest => .cons (ρ v) (args ρ rest)

/-- New variables `ss`, given by the operands `ys`, in front of the scope. -/
def extend {Γ : Scope} {Δ : StableHLO.Scope} :
    {ss : List Shape} → StableHLO.Args Δ (ss.map (ty ft)) → Env ft Γ Δ → Env ft (ss ++ Γ) Δ
  | [], .nil, ρ => ρ
  | _ :: _, .cons y ys, ρ => fun v => match v with
    | .here => y
    | .there v => extend ys ρ v

/-- Zero indices, `k` times. -/
def zeros {Δ : StableHLO.Scope} (z : StableHLO.Var Δ (.scalar .i32)) :
    (k : ℕ) → StableHLO.Args Δ (List.replicate k (.scalar .i32))
  | 0 => .nil
  | k + 1 => .cons z (zeros z k)

/-- Entry `i` of the array `arr` of `n` entries of shape `a`. -/
def entry {Δ : StableHLO.Scope} {r : List TensorType} (n : ℕ) :
    (a : Shape) → StableHLO.Var Δ (ty ft (n :: a)) → StableHLO.Var Δ (.scalar .i32) →
    Cont Δ [ty ft a] r → StableHLO.Prog Δ r
  | [], arr, i, k =>
    .op (.dynamicSlice ft.elem n []) (.cons arr (.cons i .nil)) <|
    .op (.reshape (ty ft [1]) [] (by simp)) (.cons .here .nil) <|
    k (fun v => .there (.there v)) (.cons .here .nil)
  | d :: a, arr, i, k =>
    .op (.constant (.scalar .i32) (0 : Int32)) .nil <|
    .op (.dynamicSlice ft.elem n (d :: a)) (.cons (.there arr) (.cons (.there i) (zeros .here _))) <|
    .op (.reshape (ty ft (1 :: d :: a)) (d :: a) (by simp)) (.cons .here .nil) <|
    k (fun v => .there (.there (.there v))) (.cons .here .nil)

/-- Entry `i` of each of the arrays `arrs`. -/
def entries {r : List TensorType} (n : ℕ) : {as : List Shape} → {Δ : StableHLO.Scope} →
    StableHLO.Args Δ ((Shape.arrays n as).map (ty ft)) → StableHLO.Var Δ (.scalar .i32) →
    Cont Δ (as.map (ty ft)) r → StableHLO.Prog Δ r
  | [], _, .nil, _, k => k id .nil
  | a :: _, _, .cons arr rest, i, k =>
    entry ft n a arr i fun σ e =>
      entries n (rest.rename σ) (σ i) fun σ' es => k (fun v => σ' (σ v)) (e.rename σ' |>.append es)

/-- **The StableHLO of a program** (trusted), with its variables given by `ρ`, followed by `k`
applied to its results. -/
def term {r' : List TensorType} : {Γ : Scope} → {r : List Shape} → Term Γ r →
    {Δ : StableHLO.Scope} → Env ft Γ Δ → Cont Δ (r.map (ty ft)) r' → StableHLO.Prog Δ r'
  | _, _, .ret xs, _, ρ, k => k id (args ft ρ xs)
  | _, _, .op o xs body, _, ρ, k =>
    op ft o (args ft ρ xs) fun σ ys =>
      term body (extend ft ys fun v => σ (ρ v)) fun σ' zs => k (fun v => σ' (σ v)) zs
  | _, _, @Term.loop _ _ ss _ n arrays init step body, Δ, ρ, k =>
    let c : TensorType := .scalar .i32
    let state := ss.map (ty ft)
    let outer : Ren Δ ((c :: state) ++ (c :: Δ)) := fun v => .there (.skip state (.there v))
    let states := (StableHLO.Args.front state).rename .there
    .op (.constant c (0 : Int32)) .nil <|
    .whileLoop (ts := c :: state) (.cons .here ((args ft ρ init).rename .there))
      (.op (.constant c n.toInt32) .nil <|
       .op (.compare .lt c) (.cons (.there .here) (.cons .here .nil)) <|
       .ret (.cons .here .nil))
      (entries ft n ((args ft ρ arrays).rename outer) .here fun σ es =>
        term step (extend ft es (extend ft (states.rename σ) fun v => σ (outer (ρ v))))
          fun σ' ys =>
            .op (.constant c (1 : Int32)) .nil <|
            .op (.binary .add c) (.cons (.there (σ' (σ .here))) (.cons .here .nil)) <|
            .ret (.cons .here (ys.rename fun v => .there (.there v))))
      (term body (extend ft states fun v => outer (ρ v)) fun σ ys => k (fun v => σ (outer v)) ys)

/-- The StableHLO variables of a program's inputs. -/
def input : {Γ : Scope} → {s : Shape} → Var Γ s → StableHLO.Var (Γ.map (ty ft)) (ty ft s)
  | _ :: _, _, .here => .here
  | _ :: _, _, .there v => .there (input v)

end Lower

/-- **A program as StableHLO** (trusted), computing in `ft`. -/
def Term.toStableHLO {ins r : List Shape} (ft : StableHLO.FloatType) (t : Term ins r) :
    StableHLO.Prog (ins.map (Lower.ty ft)) (r.map (Lower.ty ft)) :=
  Lower.term ft t (Lower.input ft) fun _ ys => .ret ys

/-- **The StableHLO module** of a program, computing in `ft` (by default `f32`). -/
def Term.toModule {ins r : List Shape} (t : Term ins r) (ft : StableHLO.FloatType := .f32) :
    String :=
  (t.toStableHLO ft).toModule

end Axle
