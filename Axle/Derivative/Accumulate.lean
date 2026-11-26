import Axle.Term.Rename
import Axle.Derivative.Basic

/-! # Gradient accumulators

While building a gradient program, each tensor variable of the original program has a running
gradient: a variable of the new program holding it, or none yet (meaning zero). `addInto` adds a
contribution, emitting one `add` (or none, for the first contribution). -/

namespace Axle

/-- For each tensor variable of `Γ`, the variable of `Δ` holding its gradient so far, if any. -/
def CotMap : Scope → Scope → Type
  | [], _ => Unit
  | .tensor s :: Γ, Δ => Option (Var Δ (.tensor s)) × CotMap Γ Δ
  | .counter :: Γ, Δ => CotMap Γ Δ

/-- No gradients yet. -/
def CotMap.empty {Δ : Scope} : (Γ : Scope) → CotMap Γ Δ
  | [] => ()
  | .tensor _ :: Γ => (none, CotMap.empty Γ)
  | .counter :: Γ => CotMap.empty Γ

def CotMap.rename {Δ Δ' : Scope} (f : Ren Δ Δ') : (Γ : Scope) → CotMap Γ Δ → CotMap Γ Δ'
  | [], _ => ()
  | .tensor _ :: Γ, (a, c) => (a.map f, CotMap.rename f Γ c)
  | .counter :: Γ, c => CotMap.rename f Γ (c : CotMap Γ Δ)

def CotMap.get {Δ : Scope} : (Γ : Scope) → {s : Shape} → CotMap Γ Δ → Var Γ (.tensor s) →
    Option (Var Δ (.tensor s))
  | .tensor _ :: _, _, (a, _), .here => a
  | .tensor _ :: Γ, _, (_, c), .there v => CotMap.get Γ c v
  | .counter :: Γ, _, c, .there v => CotMap.get Γ (c : CotMap Γ Δ) v

def CotMap.set {Δ : Scope} : (Γ : Scope) → {s : Shape} → CotMap Γ Δ → Var Γ (.tensor s) →
    Var Δ (.tensor s) → CotMap Γ Δ
  | .tensor _ :: _, _, (_, c), .here, x => (some x, c)
  | .tensor _ :: Γ, _, (a, c), .there v, x => (a, CotMap.set Γ c v x)
  | .counter :: Γ, _, c, .there v, x => (CotMap.set Γ (c : CotMap Γ Δ) v x : CotMap Γ Δ)

/-- New tensors in front of `Γ`, with no gradients yet. -/
def CotMap.push {Γ Δ : Scope} : (outs : List Shape) → CotMap Γ Δ → CotMap (Shape.kinds outs ++ Γ) Δ
  | [], c => c
  | _ :: outs, c => (none, CotMap.push outs c)

/-- Split off the gradients of the tensors in front. -/
def CotMap.pop {Γ Δ : Scope} : (outs : List Shape) → CotMap (Shape.kinds outs ++ Γ) Δ →
    CotMap (Shape.kinds outs) Δ × CotMap Γ Δ
  | [], c => ((), c)
  | _ :: outs, (a, c) => let p := CotMap.pop outs c; ((a, p.1), p.2)

/-- The gradient values: the variables' values, or `0`. -/
def CotMap.val {Δ : Scope} (σ : Env Δ) : {Γ : Scope} → CotMap Γ Δ → Env Γ
  | [], _ => ()
  | .tensor _ :: _, (a, c) => (match a with | some v => v.get σ | none => 0, CotMap.val σ c)
  | .counter :: Γ, c => (0, CotMap.val σ (Γ := Γ) (c : CotMap Γ Δ))

/-- The entrywise inner product of the tensors of two environments. -/
def Env.dot : (Γ : Scope) → Env Γ → Env Γ → ℝ
  | [], _, _ => 0
  | .tensor _ :: Γ, (a, as), (b, bs) => (∑ i, a i * b i) + Env.dot Γ as bs
  | .counter :: Γ, (_, as), (_, bs) => Env.dot Γ as bs

/-- Add `x` to the gradient of `v`, then continue. -/
def addInto {Γ : Scope} {R : List Shape} {s : Shape} :
    {Δ : Scope} → CotMap Γ Δ → Var Γ (.tensor s) → Var Δ (.tensor s) →
    ((Δ' : Scope) → Ren Δ Δ' → CotMap Γ Δ' → Option (Term Δ' R)) → Option (Term Δ R)
  | Δ, c, v, x, K =>
    match c.get _ v with
    | none => K Δ (fun w => w) (c.set _ v x)
    | some a =>
      (K (.tensor s :: Δ) (fun w => .there w) ((c.rename (fun w => .there w) _).set _ v .here)).map
        (.op (.add s) (fun j => absurd j.isLt (by simp [Op.indices])) (.cons a (.cons x .nil)))

/-- Add the values `xs` to the gradients of the variables `vs`, then continue. -/
def addArgs {Γ : Scope} {R : List Shape} :
    {Δ : Scope} → {ss : List Shape} → CotMap Γ Δ → Args Γ ss → Args Δ ss →
    ((Δ' : Scope) → Ren Δ Δ' → CotMap Γ Δ' → Option (Term Δ' R)) → Option (Term Δ R)
  | _, [], c, .nil, .nil, K => K _ (fun w => w) c
  | _, _ :: _, c, .cons v vs, .cons x xs, K =>
    addInto c v x fun Δ' f c' => addArgs c' vs (xs.rename f) fun Δ'' g c'' => K Δ'' (fun w => g (f w)) c''

/-- The gradients of the tensors of `Γ` as variables, emitting `0` for those without one. -/
def materialize {R : List Shape} :
    {Δ : Scope} → (ss : List Shape) → CotMap (Shape.kinds ss) Δ →
    ((Δ' : Scope) → Ren Δ Δ' → Args Δ' ss → Option (Term Δ' R)) → Option (Term Δ R)
  | _, [], _, K => K _ (fun w => w) .nil
  | _, s :: ss, (a, c), K =>
    let rest := fun (Δ' : Scope) (f : Ren _ Δ') (x : Var Δ' (.tensor s)) =>
      materialize ss (c.rename f _) fun Δ'' g xs => K Δ'' (fun w => g (f w)) (.cons (g x) xs)
    match a with
    | some x => rest _ (fun w => w) x
    | none =>
      (rest (.tensor s :: _) (fun w => .there w) .here).map
        (.op (.constant s 0) (fun j => absurd j.isLt (by simp [Op.indices])) .nil)

end Axle

/-! ## What the accumulators hold -/

namespace Axle

/-- `A` with `V` added to the tensor `v`. -/
def Env.addVar : {Γ : Scope} → {s : Shape} → Env Γ → Var Γ (.tensor s) → Value s → Env Γ
  | .tensor _ :: _, _, (a, as), .here, V => (a + V, as)
  | .tensor _ :: _, _, (a, as), .there v, V => (a, Env.addVar as v V)
  | .counter :: _, _, (a, as), .there v, V => (a, Env.addVar as v V)

/-- `A` with the values `V` added to the tensors `xs`. -/
def Env.addAt {Γ : Scope} (A : Env Γ) : {ss : List Shape} → Args Γ ss → Values ss → Env Γ
  | [], .nil, _ => A
  | _ :: _, .cons v vs, V => Env.addAt (Env.addVar A v V.1) vs V.2

/-- Zero values. -/
def Values.zero' : (ss : List Shape) → Values ss
  | [] => ()
  | _ :: ss => (0, Values.zero' ss)

/-- The new tensors in front, and the rest. -/
def Env.split {Γ : Scope} : (ss : List Shape) → Env (Shape.kinds ss ++ Γ) → Values ss × Env Γ
  | [], A => ((), A)
  | _ :: ss, (a, A) => let p := Env.split ss A; ((a, p.1), p.2)

/-- The gradient values of new tensors as values. -/
def Env.toValues : (ss : List Shape) → Env (Shape.kinds ss) → Values ss
  | [], _ => ()
  | _ :: ss, (a, A) => (a, Env.toValues ss A)

theorem Env.dot_addVar : {Γ : Scope} → {s : Shape} → (A D : Env Γ) → (v : Var Γ (.tensor s)) →
    (V : Value s) → Env.dot Γ (Env.addVar A v V) D = Env.dot Γ A D + ∑ i, V i * v.get D i
  | .tensor _ :: Γ, _, (a, as), (d, ds), .here, V => by
    show (∑ i, (a + V) i * d i) + Env.dot Γ as ds = ((∑ i, a i * d i) + Env.dot Γ as ds) + ∑ i, V i * d i
    simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]; ring
  | .tensor _ :: Γ, _, (a, as), (d, ds), .there v, V => by
    show (∑ i, a i * d i) + Env.dot Γ (Env.addVar as v V) ds =
      ((∑ i, a i * d i) + Env.dot Γ as ds) + ∑ i, V i * v.get ds i
    rw [Env.dot_addVar as ds v V]; ring
  | .counter :: Γ, _, (a, as), (d, ds), .there v, V => by
    show Env.dot Γ (Env.addVar as v V) ds = Env.dot Γ as ds + ∑ i, V i * v.get ds i
    exact Env.dot_addVar as ds v V

theorem Env.dot_addAt {Γ : Scope} (D : Env Γ) : {ss : List Shape} → (A : Env Γ) → (xs : Args Γ ss) →
    (V : Values ss) → Env.dot Γ (Env.addAt A xs V) D = Env.dot Γ A D + Values.dot ss V (xs.get D)
  | [], A, .nil, _ => by simp [Env.addAt, Values.dot]
  | _ :: ss, A, .cons v vs, V => by
    show Env.dot Γ (Env.addAt (Env.addVar A v V.1) vs V.2) D =
      Env.dot Γ A D + ((∑ i, V.1 i * v.get D i) + Values.dot ss V.2 (vs.get D))
    rw [Env.dot_addAt D _ vs, Env.dot_addVar]; ring

theorem Env.dot_push {Γ : Scope} : (ss : List Shape) → (V W : Values ss) → (A D : Env Γ) →
    Env.dot (Shape.kinds ss ++ Γ) (Env.push V A) (Env.push W D) = Values.dot ss V W + Env.dot Γ A D
  | [], _, _, A, D => by show Env.dot Γ A D = 0 + Env.dot Γ A D; ring
  | s :: ss, (v, V), (w, W), A, D => by
    show (∑ i, v i * w i) + Env.dot (Shape.kinds ss ++ Γ) (Env.push V A) (Env.push W D) =
      ((∑ i, v i * w i) + Values.dot ss V W) + Env.dot Γ A D
    rw [Env.dot_push ss V W A D]; ring

theorem Env.split_push {Γ : Scope} : (ss : List Shape) → (V : Values ss) → (A : Env Γ) →
    Env.split ss (Env.push V A) = (V, A)
  | [], (), _ => rfl
  | _ :: ss, (v, V), A => by
    show ((v, (Env.split ss (Env.push V A)).1), (Env.split ss (Env.push V A)).2) = ((v, V), A)
    rw [Env.split_push ss V A]

theorem Env.push_split {Γ : Scope} : (ss : List Shape) → (A : Env (Shape.kinds ss ++ Γ)) →
    Env.push (Env.split ss A).1 (Env.split ss A).2 = A
  | [], _ => rfl
  | _ :: ss, (a, A) => by
    show (a, Env.push (Env.split ss A).1 (Env.split ss A).2) = (a, A)
    rw [Env.push_split ss A]

theorem Values.dot_zero_left : (ss : List Shape) → (W : Values ss) → Values.dot ss (Values.zero' ss) W = 0
  | [], _ => rfl
  | _ :: ss, W => by
    show (∑ i, (0 : Value _) i * W.1 i) + Values.dot ss (Values.zero' ss) W.2 = 0
    simp [Values.dot_zero_left ss W.2]

end Axle
