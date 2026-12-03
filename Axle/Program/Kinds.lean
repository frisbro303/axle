import Axle.Program.CompileCorrect
import Axle.Trusted.Axioms

/-! # The axioms a program needs

Each axiom is about one kind of StableHLO operation (`OpKind`). `Expr.kinds` lists the kinds the
compiler emits for an expression, read off the expression itself. `Program.compile_meetsSpec` proves,
for every program, that each operation of the StableHLO it compiles to computes its meaning, given
only that every kind on its list does (`OpKind.Holds`, which unfolds to what the kind's axiom says).
The theorem uses no axioms. `@[jit]` supplies the hypothesis from the axioms of the kinds on the
list, so that `#print axioms f.run_spec` shows only those. -/

namespace Axle

open StableHLO

/-- The kinds of StableHLO operation, one per axiom about an operation. -/
inductive StableHLO.OpKind where
  /-- `stablehlo.constant`. -/
  | constant
  /-- `stablehlo.iota`. -/
  | iota
  /-- `stablehlo.negate`. -/
  | negate
  /-- `stablehlo.abs`. -/
  | abs
  /-- `stablehlo.sqrt`. -/
  | sqrt
  /-- `stablehlo.exponential`. -/
  | exponential
  /-- `stablehlo.sign`. -/
  | sign
  /-- `stablehlo.add`. -/
  | add
  /-- `stablehlo.subtract`. -/
  | subtract
  /-- `stablehlo.multiply`. -/
  | multiply
  /-- `stablehlo.divide`. -/
  | divide
  /-- `stablehlo.compare` with `EQ`. -/
  | compareEq
  /-- `stablehlo.select`. -/
  | select
  /-- `stablehlo.broadcast_in_dim`. -/
  | broadcast
  /-- `stablehlo.dot_general`. -/
  | dotGeneral
  /-- `stablehlo.transpose`. -/
  | transpose
  /-- `stablehlo.dynamic_slice`. -/
  | dynamicSlice
  /-- `stablehlo.reshape`. -/
  | reshape
  deriving DecidableEq, Repr

/-- The kind of an entrywise function of one tensor. -/
def StableHLO.UnaryFn.kind : UnaryFn → OpKind
  | .negate => .negate
  | .abs => .abs
  | .sqrt => .sqrt
  | .exponential => .exponential
  | .sign => .sign

/-- The kind of an entrywise function of two tensors. -/
def StableHLO.BinaryFn.kind : BinaryFn → OpKind
  | .add => .add
  | .subtract => .subtract
  | .multiply => .multiply
  | .divide => .divide

/-- The kind of an operation. -/
def StableHLO.Op.kind {ins : List TensorType} {t : TensorType} : Op ins t → OpKind
  | .constant .. => .constant
  | .iota .. => .iota
  | .unary f .. => f.kind
  | .binary f .. => f.kind
  | .compare .. => .compareEq
  | .select .. => .select
  | .broadcast .. => .broadcast
  | .dotGeneral .. => .dotGeneral
  | .transpose .. => .transpose
  | .dynamicSlice .. => .dynamicSlice
  | .reshape .. => .reshape

/-- **What the axiom about a kind says**: every operation of the kind computes its meaning. -/
def StableHLO.OpKind.Holds : OpKind → Prop
  | .constant => ∀ (t : TensorType) (c : t.elem.Lit),
    spec.op (Op.constant t c) = (Op.constant t c).meaning
  | .iota => ∀ (s : Shape) (dim : Fin s.length), spec.op (Op.iota s dim) = (Op.iota s dim).meaning
  | .negate => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.unary .negate ft s) = (Op.unary .negate ft s).meaning
  | .abs => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.unary .abs ft s) = (Op.unary .abs ft s).meaning
  | .sqrt => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.unary .sqrt ft s) = (Op.unary .sqrt ft s).meaning
  | .exponential => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.unary .exponential ft s) = (Op.unary .exponential ft s).meaning
  | .sign => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.unary .sign ft s) = (Op.unary .sign ft s).meaning
  | .add => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.binary .add ft s) = (Op.binary .add ft s).meaning
  | .subtract => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.binary .subtract ft s) = (Op.binary .subtract ft s).meaning
  | .multiply => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.binary .multiply ft s) = (Op.binary .multiply ft s).meaning
  | .divide => ∀ (ft : FloatType) (s : Shape),
    spec.op (Op.binary .divide ft s) = (Op.binary .divide ft s).meaning
  | .compareEq => ∀ (t : TensorType), spec.op (Op.compare .eq t) = (Op.compare .eq t).meaning
  | .select => ∀ (t : TensorType), spec.op (Op.select t) = (Op.select t).meaning
  | .broadcast => ∀ (e : ElemType) (s t : Shape),
    spec.op (Op.broadcast e s t) = (Op.broadcast e s t).meaning
  | .dotGeneral => ∀ (ft : FloatType) (b m k n : Shape) (lt rt : Bool),
    spec.op (Op.dotGeneral ft b m k n lt rt) = (Op.dotGeneral ft b m k n lt rt).meaning
  | .transpose => ∀ (e : ElemType) (b s t : Shape),
    spec.op (Op.transpose e b s t) = (Op.transpose e b s t).meaning
  | .dynamicSlice => ∀ (e : ElemType) (n : Nat) (s : Shape),
    spec.op (Op.dynamicSlice e n s) = (Op.dynamicSlice e n s).meaning
  | .reshape => ∀ (t : TensorType) (s : Shape) (h : t.shape.size = s.size),
    spec.op (Op.reshape t s h) = (Op.reshape t s h).meaning

/-- An operation whose kind is `OK` computes its meaning. -/
theorem StableHLO.Op.spec_of_holds {ins : List TensorType} {t : TensorType} :
    (o : Op ins t) → o.kind.Holds → spec.op o = o.meaning
  | .constant t c, h => h t c
  | .iota s dim, h => h s dim
  | .unary .negate ft s, h => h ft s
  | .unary .abs ft s, h => h ft s
  | .unary .sqrt ft s, h => h ft s
  | .unary .exponential ft s, h => h ft s
  | .unary .sign ft s, h => h ft s
  | .binary .add ft s, h => h ft s
  | .binary .subtract ft s, h => h ft s
  | .binary .multiply ft s, h => h ft s
  | .binary .divide ft s, h => h ft s
  | .compare .eq t, h => h t
  | .select t, h => h t
  | .broadcast e s t, h => h e s t
  | .dotGeneral ft b m k n lt rt, h => h ft b m k n lt rt
  | .transpose e b s t, h => h e b s t
  | .dynamicSlice e n s, h => h e n s
  | .reshape t s h', h => h t s h'

/-- Every kind on the list `ks` is `OK`. -/
def AxiomsHold (ks : List OpKind) : Prop := ∀ k ∈ ks, k.Holds

/-- The kinds of StableHLO operation an operation of programs compiles to (`FOp.emit`). -/
def FOp.kinds {ins : List Shape} {s : Shape} : FOp ins s → List OpKind
  | .const .. => [.constant]
  | .eye _ => [.iota, .compareEq, .constant, .select]
  | .unary f _ => [f.kind]
  | .binary f _ => [f.kind]
  | .broadcast .. => [.broadcast]
  | .contract .. => [.dotGeneral]
  | .transpose .. => [.transpose]
  | .sum .. => [.constant, .dotGeneral, .reshape]
  | .reshape .. => [.reshape]

mutual

/-- **The kinds of StableHLO operation an expression compiles to.** -/
def Expr.kinds : {Γ : Ctx} → {s : Shape} → Expr Γ s → List OpKind
  | _, _, .var _ => []
  | _, _, .op o args => o.kinds ++ Exprs.kinds args
  | _, _, .index a _ => [.constant, .dynamicSlice, .reshape] ++ a.kinds
  | _, _, .share v body => v.kinds ++ body.kinds
  | _, _, .loop _ init step => init.kinds ++ step.kinds

/-- The kinds several expressions compile to. -/
def Exprs.kinds : {Γ : Ctx} → {ss : List Shape} → Exprs Γ ss → List OpKind
  | _, _, .nil => []
  | _, _, .cons e es => e.kinds ++ Exprs.kinds es

end

namespace StableHLO

/-- **Each operation of `p` computes its meaning**, as the axiom about it says. `@[jit]` proves it
for each function from the axioms of the operations its program has, and no others. -/
def Prog.MeetsSpec : {Γ : Scope} → {r : List TensorType} → Prog Γ r → Prop
  | _, _, .ret _ => True
  | _, _, .op o _ body => spec.op o = o.meaning ∧ body.MeetsSpec
  | _, _, .loop _ _ step body => step.MeetsSpec ∧ body.MeetsSpec

theorem Prog.meaningWith_meetsSpec : {Γ : Scope} → {r : List TensorType} → (p : Prog Γ r) →
    p.MeetsSpec → p.meaningWith (fun o => spec.op o) = p.meaning
  | _, _, .ret _, _ => rfl
  | _, _, .op o _ body, h => by
    funext ρ
    simp only [Prog.meaningWith, Prog.meaning, h.1, Prog.meaningWith_meetsSpec body h.2]
  | _, _, .loop _ _ step body, h => by
    funext ρ
    simp only [Prog.meaningWith, Prog.meaning, Prog.meaningWith_meetsSpec step h.1,
      Prog.meaningWith_meetsSpec body h.2]

end StableHLO

/-! ## Compiled programs compute their operations' meanings -/

variable {ft : FloatType}

theorem AxiomsHold.nil : AxiomsHold [] := fun _ h => absurd h List.not_mem_nil

theorem AxiomsHold.cons {k : OpKind} {ks : List OpKind} (h : k.Holds) (hs : AxiomsHold ks) :
    AxiomsHold (k :: ks) := fun k' hk => by
  rcases List.mem_cons.1 hk with rfl | hk
  · exact h
  · exact hs k' hk

/-- `AxiomsHold` of a list follows from `AxiomsHold` of a list with each of its kinds. -/
theorem AxiomsHold.of_all {ks ds : List OpKind} (hd : AxiomsHold ds)
    (h : (ks.all fun k => ds.contains k) = true) : AxiomsHold ks := fun k hk => by
  rw [List.all_eq_true] at h
  exact hd k (List.contains_iff_mem.1 (h k hk))

theorem AxiomsHold.left {ks ks' : List OpKind} (h : AxiomsHold (ks ++ ks')) : AxiomsHold ks :=
  fun k hk => h k (List.mem_append_left _ hk)

theorem AxiomsHold.right {ks ks' : List OpKind} (h : AxiomsHold (ks ++ ks')) : AxiomsHold ks' :=
  fun k hk => h k (List.mem_append_right _ hk)

/-- Every program the continuation `K` builds has operations that compute their meanings. -/
def Cont.MeetsSpec {Δ : Scope} {t : TensorType} {r : List TensorType} (K : Cont Δ t r) : Prop :=
  ∀ Δ' f v p, K Δ' f v = some p → Prog.MeetsSpec p

theorem op1_meetsSpec {Δ : Scope} {ins : List TensorType} {t : TensorType} {r : List TensorType}
    (o : Op ins t) (xs : Args Δ ins) {K : Cont Δ t r} (hK : K.MeetsSpec) {p : Prog Δ r}
    (h : op1 o xs K = some p) (ho : spec.op o = o.meaning) : p.MeetsSpec := by
  unfold op1 at h
  obtain ⟨body, hb, rfl⟩ := Option.map_eq_some_iff.mp h
  exact ⟨ho, hK _ _ _ _ hb⟩

theorem FOp.emit_meetsSpec {Δ : Scope} {r : List TensorType} : {ins : List Shape} → {s : Shape} →
    (o : FOp ins s) → (xs : Args Δ (ins.map (ty ft))) → {K : Cont Δ (ty ft s) r} →
    AxiomsHold o.kinds → K.MeetsSpec → {p : Prog Δ r} → o.emit ft xs K = some p → p.MeetsSpec
  | _, _, .const _ _, _, _, hk, hK, _, h =>
    op1_meetsSpec _ _ hK h (Op.spec_of_holds _ (hk .constant (by simp [FOp.kinds])))
  | _, _, .eye _, _, _, hk, hK, _, h => by
    obtain ⟨body, hb, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨Op.spec_of_holds _ (hk .iota (by simp [FOp.kinds])),
      Op.spec_of_holds _ (hk .iota (by simp [FOp.kinds])),
      Op.spec_of_holds _ (hk .compareEq (by simp [FOp.kinds])),
      Op.spec_of_holds _ (hk .constant (by simp [FOp.kinds])),
      Op.spec_of_holds _ (hk .constant (by simp [FOp.kinds])),
      Op.spec_of_holds _ (hk .select (by simp [FOp.kinds])), hK _ _ _ _ hb⟩
  | _, _, .unary f _, _, _, hk, hK, _, h =>
    op1_meetsSpec _ _ hK h (Op.spec_of_holds _ (hk f.kind (by simp [FOp.kinds])))
  | _, _, .binary f _, _, _, hk, hK, _, h =>
    op1_meetsSpec _ _ hK h (Op.spec_of_holds _ (hk f.kind (by simp [FOp.kinds])))
  | _, _, .broadcast _ _, _, _, hk, hK, _, h =>
    op1_meetsSpec _ _ hK h (Op.spec_of_holds _ (hk .broadcast (by simp [FOp.kinds])))
  | _, _, .contract _ _ _ _ _ _, _, _, hk, hK, _, h =>
    op1_meetsSpec _ _ hK h (Op.spec_of_holds _ (hk .dotGeneral (by simp [FOp.kinds])))
  | _, _, .transpose _ _ _, _, _, hk, hK, _, h =>
    op1_meetsSpec _ _ hK h (Op.spec_of_holds _ (hk .transpose (by simp [FOp.kinds])))
  | _, _, .sum _ _, .cons _ .nil, _, hk, hK, _, h => by
    obtain ⟨body, hb, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨Op.spec_of_holds _ (hk .constant (by simp [FOp.kinds])),
      Op.spec_of_holds _ (hk .dotGeneral (by simp [FOp.kinds])),
      Op.spec_of_holds _ (hk .reshape (by simp [FOp.kinds])), hK _ _ _ _ hb⟩
  | _, _, .reshape _ _ _, _, _, hk, hK, _, h =>
    op1_meetsSpec _ _ hK h (Op.spec_of_holds _ (hk .reshape (by simp [FOp.kinds])))

theorem emitIndex_meetsSpec {Δ : Scope} {r : List TensorType} (n : ℕ) (s : Shape)
    (x : Var Δ (ty ft (n :: s))) (k : Var Δ (.scalar .i32)) {K : Cont Δ (ty ft s) r}
    (hk : AxiomsHold [.constant, .dynamicSlice, .reshape]) (hK : K.MeetsSpec) {p : Prog Δ r}
    (h : emitIndex ft n s x k K = some p) : p.MeetsSpec := by
  unfold emitIndex at h
  obtain ⟨body, hb, rfl⟩ := Option.map_eq_some_iff.mp h
  exact ⟨Op.spec_of_holds _ (hk .constant (by simp)), Op.spec_of_holds _ (hk .dynamicSlice (by simp)),
    Op.spec_of_holds _ (hk .reshape (by simp)), hK _ _ _ _ hb⟩

mutual

/-- **The operations of a compiled expression compute their meanings**, if its kinds are `OK` and
the rest of the program's are. -/
theorem Expr.compile_meetsSpec {r : List TensorType} : {Γc : Ctx} → {s : Shape} → (e : Expr Γc s) →
    (Γ : Scope) → (σ : VarMap ft Γc Γ) → {K : Cont Γ (ty ft s) r} → AxiomsHold e.kinds → K.MeetsSpec →
    {p : Prog Γ r} → e.compile ft Γ σ K = some p → p.MeetsSpec
  | _, _, .var _, _, _, _, _, hK, _, h => hK _ _ _ _ h
  | _, _, .op o args, Γ, σ, K, hk, hK, p, h =>
    Exprs.compile_meetsSpec args Γ σ hk.right (fun _ _ xs _ hp =>
      FOp.emit_meetsSpec o xs hk.left (fun _ _ _ _ hq => hK _ _ _ _ hq) hp) h
  | _, _, .index (n := n) (s := s) a i, Γ, σ, K, hk, hK, p, h =>
    Expr.compile_meetsSpec a Γ σ hk.right (fun _ f x _ hp =>
      emitIndex_meetsSpec n s x (f (σ i)) hk.left (fun _ _ _ _ hq => hK _ _ _ _ hq) hp) h
  | _, _, .share v body, Γ, σ, K, hk, hK, p, h =>
    Expr.compile_meetsSpec v Γ σ hk.left (fun Δ f x _ hp =>
      Expr.compile_meetsSpec body Δ _ hk.right (fun _ _ _ _ hq => hK _ _ _ _ hq) hp) h
  | _, _, .loop n init step, Γ, σ, K, hk, hK, p, h => by
    simp only [Expr.compile] at h
    split_ifs at h
    refine Expr.compile_meetsSpec init Γ σ hk.left (fun Δ f v q hq => ?_) h
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hq
    obtain ⟨stepP, hs, bodyP, hb, rfl⟩ := hq
    exact ⟨Expr.compile_meetsSpec step _ _ hk.right (fun _ _ _ _ h' => by
        simp only [Option.some.injEq] at h'
        subst h'
        trivial) hs,
      hK _ _ _ _ hb⟩

/-- The operations of several compiled expressions compute their meanings. -/
theorem Exprs.compile_meetsSpec {r : List TensorType} : {Γc : Ctx} → {ss : List Shape} →
    (es : Exprs Γc ss) → (Γ : Scope) → (σ : VarMap ft Γc Γ) →
    {K : (Δ : Scope) → Ren Γ Δ → Args Δ (ss.map (ty ft)) → Option (Prog Δ r)} →
    AxiomsHold (Exprs.kinds es) → (∀ Δ f xs p, K Δ f xs = some p → p.MeetsSpec) →
    {p : Prog Γ r} → Exprs.compile ft es Γ σ K = some p → p.MeetsSpec
  | _, _, .nil, _, _, _, _, hK, _, h => hK _ _ _ _ h
  | _, _, .cons e es, Γ, σ, _, hk, hK, _, h =>
    Expr.compile_meetsSpec e Γ σ hk.left (fun Δ _ _ _ hp =>
      Exprs.compile_meetsSpec es Δ _ hk.right (fun _ _ _ _ hq => hK _ _ _ _ hq) hp) h

end

/-- The kinds of StableHLO operation a body compiles to. -/
def Body.kinds : {Γ : Ctx} → {outs : List Shape} → Body Γ outs → List OpKind
  | _, _, .ret es => Exprs.kinds es
  | _, _, .share v b => v.kinds ++ b.kinds

/-- **The operations of a compiled body compute their meanings**, if its kinds are `OK`. -/
theorem Body.compile_meetsSpec : {Γc : Ctx} → {outs : List Shape} → (b : Body Γc outs) →
    (Γ : Scope) → (σ : VarMap ft Γc Γ) → AxiomsHold b.kinds → {p : Prog Γ (outs.map (ty ft))} →
    b.compile ft Γ σ = some p → p.MeetsSpec
  | _, _, .ret es, Γ, σ, hk, _, h => Exprs.compile_meetsSpec es Γ σ hk (fun _ _ _ _ hq => by
      simp only [Option.some.injEq] at hq
      subst hq
      trivial) h
  | _, _, .share v b, Γ, σ, hk, _, h =>
    Expr.compile_meetsSpec v Γ σ hk.left (fun Δ _ _ _ hp => Body.compile_meetsSpec b Δ _ hk.right hp) h

end Axle
