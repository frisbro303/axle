import Axle.Derivative.Cholesky
import Axle.Term.Rename

/-! # Every operation's derivative

One `match`, collecting the derivatives from `Elementwise.lean` and `Linear.lean`. Operations
without a derivative rule yet are differentiable nowhere (`noDerivative`), so no gradient is
claimed for programs that use them. -/

namespace Axle

/-- An operation with no derivative rule: differentiable nowhere. -/
noncomputable def noDerivative {ins outs : List Shape} (o : Op ins outs) : Derivative o where
  defined _ _ := False
  jvp _ _ _ := Values.zero outs
  jvpLaw _ _ _ _ h := h.elim
  vjp _ _ _ := Values.zero ins
  adjoint _ _ _ _ h := h.elim

/-! ## Triangular solves: single matrices (batched solves have no derivative rule yet) -/

noncomputable def choleskyDeriv : (b : Shape) → (n : ℕ) → Derivative (.cholesky b n)
  | [], n => choleskyDerivative n
  | _ :: _, _ => noDerivative _

/-- The gradient program of `cholesky`: with `L` the factor, `T = Lᵀ L̄`, `P = tril(T) - ½ T ⊙ I`,
`Z = L⁻ᵀ (L⁻ᵀ P)ᵀ` (`= Gᵀ`, `G = L⁻ᵀ P L⁻¹`), the gradient is `tril(Zᵀ + Z - Z ⊙ I)`. -/
def choleskyRule {Δ : Scope} : (b : Shape) → (n : ℕ) → Args Δ [b ++ [n, n]] →
    Args Δ [b ++ [n, n]] → Term Δ [b ++ [n, n]]
  | [], n, .cons a .nil, .cons lb .nil =>
    op1 (.cholesky [] n) vars[a] fun l =>
    op1 (.swap [] [n] [n]) vars[l] fun lt =>                 -- Lᵀ
    op1 (.contract [] [n] [n] [n]) vars[lt, lb] fun t =>      -- T = Lᵀ L̄
    op1 (.triangle [] n true) vars[t] fun tl =>              -- tril T
    op1 (.identity n) .nil fun e =>
    op1 (.multiply [n, n]) vars[t, e] fun td =>              -- T ⊙ I
    op1 (.constant [n, n] (1 / 2)) .nil fun half =>
    op1 (.multiply [n, n]) vars[half, td] fun htd =>
    op1 (.negate [n, n]) vars[htd] fun nhtd =>
    op1 (.add [n, n]) vars[tl, nhtd] fun p =>                -- P = tril T - ½ T ⊙ I
    op1 (.solveUpper [] n n) vars[lt, p] fun y =>            -- L⁻ᵀ P
    op1 (.swap [] [n] [n]) vars[y] fun yt =>
    op1 (.solveUpper [] n n) vars[lt, yt] fun z =>           -- Z = L⁻ᵀ (L⁻ᵀ P)ᵀ
    op1 (.swap [] [n] [n]) vars[z] fun zt =>
    op1 (.add [n, n]) vars[zt, z] fun g =>                   -- Zᵀ + Z
    op1 (.multiply [n, n]) vars[z, e] fun zd =>
    op1 (.negate [n, n]) vars[zd] fun nzd =>
    op1 (.add [n, n]) vars[g, nzd] fun g' =>                 -- Zᵀ + Z - Z ⊙ I
    op1 (.triangle [] n true) vars[g'] fun ab =>             -- Ā = tril(…)
    .ret vars[ab]
  | d :: b, n, _, _ => zerosK [(d :: b) ++ [n, n]] fun _ _ xs => .ret xs

theorem choleskyRule_meaning {Δ : Scope} : (b : Shape) → (n : ℕ) →
    (ι : Fin (Op.cholesky b n).indices → ℕ) → (xs : Args Δ [b ++ [n, n]]) →
    (ys : Args Δ [b ++ [n, n]]) → (σ : Env Δ) →
    (choleskyRule b n xs ys).meaning σ = (choleskyDeriv b n).vjp ι (xs.get σ) (ys.get σ)
  | [], _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _ :: _, _, _, .cons _ .nil, _, _ => rfl

noncomputable def solveLowerDeriv : (b : Shape) → (n k : ℕ) → Derivative (.solveLower b n k)
  | [], n, k => solveLowerDerivative n k
  | _ :: _, _, _ => noDerivative _

noncomputable def solveUpperDeriv : (b : Shape) → (n k : ℕ) → Derivative (.solveUpper b n k)
  | [], n, k => solveUpperDerivative n k
  | _ :: _, _, _ => noDerivative _

/-- The gradient program of `solveLower`: `B̄ = solveUpper(Lᵀ, X̄)`, `Ā = tril(-B̄ Xᵀ)`. -/
def solveLowerRule {Δ : Scope} : (b : Shape) → (n k : ℕ) → Args Δ [b ++ [n, n], b ++ [n, k]] →
    Args Δ [b ++ [n, k]] → Term Δ [b ++ [n, n], b ++ [n, k]]
  | [], n, k, .cons a (.cons bb .nil), .cons xb .nil =>
    op1 (.swap [] [n] [n]) vars[a] fun at =>                 -- Lᵀ (its upper triangle is read)
    op1 (.solveUpper [] n k) vars[at, xb] fun bb' =>         -- B̄ = L⁻ᵀ X̄
    op1 (.solveLower [] n k) vars[a, bb] fun x =>            -- X = L⁻¹ B
    op1 (.swap [] [n] [k]) vars[x] fun xt =>
    op1 (.contract [] [n] [k] [n]) vars[bb', xt] fun p =>    -- B̄ Xᵀ
    op1 (.negate [n, n]) vars[p] fun np =>
    op1 (.triangle [] n true) vars[np] fun ab =>             -- Ā = tril(-B̄ Xᵀ)
    .ret vars[ab, bb']
  | d :: b, n, k, _, _ => zerosK [(d :: b) ++ [n, n], (d :: b) ++ [n, k]] fun _ _ xs => .ret xs

/-- The gradient program of `solveUpper`: `B̄ = solveLower(Uᵀ, X̄)`, `Ā = triu(-B̄ Xᵀ)`. -/
def solveUpperRule {Δ : Scope} : (b : Shape) → (n k : ℕ) → Args Δ [b ++ [n, n], b ++ [n, k]] →
    Args Δ [b ++ [n, k]] → Term Δ [b ++ [n, n], b ++ [n, k]]
  | [], n, k, .cons a (.cons bb .nil), .cons xb .nil =>
    op1 (.swap [] [n] [n]) vars[a] fun at =>                 -- Uᵀ (its lower triangle is read)
    op1 (.solveLower [] n k) vars[at, xb] fun bb' =>         -- B̄ = U⁻ᵀ X̄
    op1 (.solveUpper [] n k) vars[a, bb] fun x =>            -- X = U⁻¹ B
    op1 (.swap [] [n] [k]) vars[x] fun xt =>
    op1 (.contract [] [n] [k] [n]) vars[bb', xt] fun p =>    -- B̄ Xᵀ
    op1 (.negate [n, n]) vars[p] fun np =>
    op1 (.triangle [] n false) vars[np] fun ab =>            -- Ā = triu(-B̄ Xᵀ)
    .ret vars[ab, bb']
  | d :: b, n, k, _, _ => zerosK [(d :: b) ++ [n, n], (d :: b) ++ [n, k]] fun _ _ xs => .ret xs

theorem solveLowerRule_meaning {Δ : Scope} : (b : Shape) → (n k : ℕ) →
    (ι : Fin (Op.solveLower b n k).indices → ℕ) → (xs : Args Δ [b ++ [n, n], b ++ [n, k]]) →
    (ys : Args Δ [b ++ [n, k]]) → (σ : Env Δ) →
    (solveLowerRule b n k xs ys).meaning σ = (solveLowerDeriv b n k).vjp ι (xs.get σ) (ys.get σ)
  | [], _, _, _, .cons _ (.cons _ .nil), .cons _ .nil, _ => rfl
  | _ :: _, _, _, _, .cons _ (.cons _ .nil), _, _ => rfl

theorem solveUpperRule_meaning {Δ : Scope} : (b : Shape) → (n k : ℕ) →
    (ι : Fin (Op.solveUpper b n k).indices → ℕ) → (xs : Args Δ [b ++ [n, n], b ++ [n, k]]) →
    (ys : Args Δ [b ++ [n, k]]) → (σ : Env Δ) →
    (solveUpperRule b n k xs ys).meaning σ = (solveUpperDeriv b n k).vjp ι (xs.get σ) (ys.get σ)
  | [], _, _, _, .cons _ (.cons _ .nil), .cons _ .nil, _ => rfl
  | _ :: _, _, _, _, .cons _ (.cons _ .nil), _, _ => rfl

/-- **Every operation's derivative.** -/
noncomputable def Op.derivative : {ins outs : List Shape} → (o : Op ins outs) → Derivative o
  | _, _, .constant s c => constDerivative (.constant s c)
  | _, _, .identity n => constDerivative (.identity n)
  | _, _, .add s => addDerivative s
  | _, _, .multiply s => multiplyDerivative s
  | _, _, .negate s => negateDerivative s
  | _, _, .divide s => divideDerivative s
  | _, _, .sqrt s => sqrtDerivative s
  | _, _, .abs s => absDerivative s
  | _, _, .sign s => signDerivative s
  | _, _, .contract b m k n => contractDerivative b m k n
  | _, _, .sum s t => sumDerivative s t
  | _, _, .swap a x y => swapDerivative a x y
  | _, _, .broadcast p s => broadcastDerivative p s
  | _, _, .reshape s t h => reshapeDerivative s t h
  | _, _, .triangle b n lower => triangleDerivative b n lower
  | _, _, .concat a b s => concatDerivative a b s
  | _, _, .slice n w s h => sliceDerivative n w s h
  | _, _, .updateSlice n w s h => updateSliceDerivative n w s h
  | _, _, .cholesky b n => choleskyDeriv b n
  | _, _, .solveLower b n k => solveLowerDeriv b n k
  | _, _, .solveUpper b n k => solveUpperDeriv b n k
  | _, _, .qr b m n h => noDerivative (.qr b m n h)
  | _, _, .eigh b n => noDerivative (.eigh b n)

/-! ## The gradient programs (computable) -/

/-- **Every operation's gradient program**: input cotangents from inputs `xs` and output
cotangents `ys`. -/
def Op.rule : {ins outs : List Shape} → (o : Op ins outs) → {Δ : Scope} →
    (Fin o.indices → IndexExpr Δ) → Args Δ ins → Args Δ outs → Term Δ ins
  | _, _, .constant .., _, _, _, _ => .ret .nil
  | _, _, .identity _, _, _, _, _ => .ret .nil
  | _, _, .add _, _, _, _, .cons z .nil => .ret vars[z, z]
  | _, _, .multiply s, _, _, .cons x .nil |>.cons y |> id, .cons z .nil =>
    .ret vars[z, z]
  | _, _, .negate s, _, _, _, .cons z .nil =>
    op1 (.negate s) vars[z] fun g => .ret vars[g]
  | _, _, .divide s, _, _, .cons x (.cons y .nil), .cons z .nil =>
    op1 (.divide s) vars[x, y] fun q =>                       -- x / y
    op1 (.divide s) vars[z, y] fun gx =>                      -- x̄ = z̄ / y
    op1 (.multiply s) vars[gx, q] fun p =>
    op1 (.negate s) vars[p] fun gy =>                         -- ȳ = -(z̄ / y)(x / y)
    .ret vars[gx, gy]
  | _, _, .sqrt s, _, _, .cons x .nil, .cons z .nil =>
    op1 (.sqrt s) vars[x] fun r =>
    op1 (.add s) vars[r, r] fun r2 =>
    op1 (.divide s) vars[z, r2] fun g =>                      -- x̄ = z̄ / (2√x)
    .ret vars[g]
  | _, _, .abs s, _, _, .cons x .nil, .cons z .nil =>
    op1 (.sign s) vars[x] fun sg =>
    op1 (.multiply s) vars[sg, z] fun g =>                    -- x̄ = sign(x) z̄
    .ret vars[g]
  | _, _, .sign s, _, _, _, _ => op1 (.constant s 0) .nil fun g => .ret vars[g]
  | _, _, .contract b m k n, _, _, .cons x (.cons y .nil), .cons z .nil =>
    op1 (.swap b k n) vars[y] fun yt =>
    op1 (.contract b m n k) vars[z, yt] fun gx =>             -- x̄ = z̄ yᵀ
    op1 (.swap b m k) vars[x] fun xt =>
    op1 (.contract b k m n) vars[xt, z] fun gy =>             -- ȳ = xᵀ z̄
    .ret vars[gx, gy]
  | _, _, .sum s t, _, _, _, .cons z .nil =>
    op1 (.broadcast t s) vars[z] fun c =>                     -- copies of z̄ …
    op1 (.swap [] t s) vars[c] fun g =>                       -- … moved behind
    .ret vars[g]
  | _, _, .swap a x y, _, _, _, .cons z .nil =>
    op1 (.swap a y x) vars[z] fun g => .ret vars[g]
  | _, _, .broadcast p s, _, _, _, .cons z .nil =>
    op1 (.swap [] p s) vars[z] fun c =>
    op1 (.sum s p) vars[c] fun g =>                           -- sum over the copies
    .ret vars[g]
  | _, _, .reshape s t h, _, _, _, .cons z .nil =>
    op1 (.reshape t s h.symm) vars[z] fun g => .ret vars[g]
  | _, _, .triangle b n lower, _, _, _, .cons z .nil =>
    op1 (.triangle b n lower) vars[z] fun g => .ret vars[g]
  | _, _, .concat a b s, _, _, _, .cons z .nil =>
    opI (.slice (a + b) a s (by omega)) (fun _ => .lit 0) vars[z] fun gx =>
    opI (.slice (a + b) b s (by omega)) (fun _ => .lit a) vars[z] fun gy =>
    .ret vars[gx, gy]
  | _, _, .slice n w s h, _, ι, _, .cons z .nil =>
    op1 (.constant (n :: s) 0) .nil fun zero =>
    opI (.updateSlice n w s h) (upIdx ι) vars[zero, z] fun g =>   -- z̄ written into zeros
    .ret vars[g]
  | _, _, .updateSlice n w s h, _, ι, _, .cons z .nil =>
    op1 (.constant (w :: s) 0) .nil fun zero =>
    opI (.updateSlice n w s h) (upIdx ι) vars[z, zero] fun gx =>  -- the block zeroed
    opI (.slice n w s h) (upIdx ι) vars[z] fun gy =>              -- the block cut out
    .ret vars[gx, gy]
  | _, _, .cholesky b n, _, _, xs, ys => choleskyRule b n xs ys
  | _, _, .solveLower b n k, _, _, xs, ys => solveLowerRule b n k xs ys
  | _, _, .solveUpper b n k, _, _, xs, ys => solveUpperRule b n k xs ys
  | _, _, .qr b m n _, _, _, _, _ => zerosK [b ++ [m, n]] fun _ _ xs => .ret xs
  | _, _, .eigh b n, _, _, _, _ => zerosK [b ++ [n, n]] fun _ _ xs => .ret xs

/-- **The gradient programs compute the gradients.** -/
theorem Op.rule_meaning : ∀ {ins outs : List Shape} (o : Op ins outs) {Δ : Scope}
    (ι : Fin o.indices → IndexExpr Δ) (xs : Args Δ ins) (ys : Args Δ outs) (σ : Env Δ),
    (o.rule ι xs ys).meaning σ = o.derivative.vjp (fun j => (ι j).eval σ) (xs.get σ) (ys.get σ)
  | _, _, .constant .., _, _, .nil, _, _ => rfl
  | _, _, .identity _, _, _, .nil, _, _ => rfl
  | _, _, .add _, _, _, .cons _ (.cons _ .nil), .cons _ .nil, _ => rfl
  | _, _, .multiply _, _, _, .cons _ (.cons _ .nil), .cons _ .nil, _ => rfl
  | _, _, .negate _, _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .divide _, _, _, .cons _ (.cons _ .nil), .cons _ .nil, _ => rfl
  | _, _, .sqrt _, _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .abs _, _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .sign _, _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .contract .., _, _, .cons _ (.cons _ .nil), .cons _ .nil, _ => rfl
  | _, _, .sum .., _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .swap .., _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .broadcast .., _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .reshape .., _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .triangle .., _, _, .cons _ .nil, .cons _ .nil, _ => rfl
  | _, _, .concat .., _, _, .cons _ (.cons _ .nil), .cons _ .nil, _ => rfl
  | _, _, .slice n w s h, Δ, ι, .cons _ .nil, .cons y .nil, σ => by
    have hι : ∀ j : Fin (Op.updateSlice n w s h).indices,
        IndexExpr.eval (Γ := .tensor (n :: s) :: Δ) (constantMeaning (n :: s) 0, σ)
        ((ι j).rename (fun v => Var.there v)) = (ι j).eval σ := fun j =>
      IndexExpr.eval_rename (Δ := .tensor (n :: s) :: Δ) (f := fun v => Var.there v)
        (ρ := σ) (σ := (constantMeaning (n :: s) 0, σ)) (fun _ => rfl) (ι j)
    simp only [Op.rule, Term.meaning, Op.meaning, Env.push, hι]
    rfl
  | _, _, .updateSlice n w s h, Δ, ι, .cons _ (.cons _ .nil), .cons y .nil, σ => by
    have hι : ∀ j, IndexExpr.eval (Γ := .tensor (w :: s) :: Δ) (constantMeaning (w :: s) 0, σ)
        ((ι j).rename (fun v => Var.there v)) = (ι j).eval σ := fun j =>
      IndexExpr.eval_rename (Δ := .tensor (w :: s) :: Δ) (f := fun v => Var.there v)
        (ρ := σ) (σ := (constantMeaning (w :: s) 0, σ)) (fun _ => rfl) (ι j)
    have hι2 : ∀ (V : Value (n :: s)) (j : Fin (Op.slice n w s h).indices), IndexExpr.eval
        (Γ := .tensor (n :: s) :: .tensor (w :: s) :: Δ) (V, constantMeaning (w :: s) 0, σ)
        ((ι j).rename (fun v => Var.there (Var.there v))) = (ι j).eval σ := fun V j =>
      IndexExpr.eval_rename (Δ := .tensor (n :: s) :: .tensor (w :: s) :: Δ)
        (f := fun v => Var.there (Var.there v)) (ρ := σ)
        (σ := (V, constantMeaning (w :: s) 0, σ)) (fun _ => rfl) (ι j)
    simp only [Op.rule, Term.meaning, Op.meaning, Env.push, hι, hι2]
    rfl
  | _, _, .cholesky b n, _, ι, xs, ys, σ => choleskyRule_meaning b n _ xs ys σ
  | _, _, .solveLower b n k, _, ι, xs, ys, σ => solveLowerRule_meaning b n k _ xs ys σ
  | _, _, .solveUpper b n k, _, ι, xs, ys, σ => solveUpperRule_meaning b n k _ xs ys σ
  | _, _, .qr .., _, _, .cons _ .nil, _, _ => rfl
  | _, _, .eigh .., _, _, .cons _ .nil, _, _ => rfl

end Axle
