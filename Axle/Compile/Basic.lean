import Axle.Compile.Notation

/-! # What reading a function needs

The two kinds of error `@[axle]` gives, about the user's definition (`unsupported`) and about Axle
itself (`internal`), the shapes of Mathlib's types (`dimsOf`), the user's definitions, which are read
through (`unfoldable`), and a function's inputs and result (`arity`). -/

namespace Axle.Compile

open Lean Meta Elab Term

/-- Where to read what `@[axle]` compiles. -/
def functionsPage : String := "https://frisbro303.github.io/axle/functions.html"

/-- **An error in the user's definition**: a term `@[axle]` does not compile. The message names the
term, and says where to read what is supported. It is tagged, so that it is told apart from the
reifier's own errors (`internal`). -/
def unsupported {α : Type} (msg : MessageData) : MetaM α :=
  throwError MessageData.tagged `Axle.unsupported
    m!"{msg}\n\n`@[axle]` compiles the constructs listed at {functionsPage}"

/-- Whether an error is Axle's own: about the user's definition (`unsupported`) or the reifier
(`internal`). -/
def isAxleError (e : Exception) : Bool :=
  match e with
  | .error _ msg => msg.hasTag fun t => t == `Axle.unsupported || t == `Axle.internal
  | _ => false

/-- **An error in Axle itself**: the reifier built a proof that does not check. It says so, so that
the user is not left reading a kernel error about a term they never wrote. -/
def internal {α : Type} (what : MessageData) : MetaM α :=
  throwError MessageData.tagged `Axle.internal m!"`@[axle]` failed to build the proof that the program is your function: {what}\n\n\
    This is a bug in Axle, not in your definition. Please report it at \
    https://github.com/frisbro303/axle/issues"

/-- The dimensions of a type: `ℝ`, `Fin n → …`, or `Matrix (Fin m) (Fin n) ℝ`. -/
def dimsOf (ty : Lean.Expr) (fuel : Nat := 8) : MetaM (Option Shape) := do
  match fuel with
  | 0 => return none
  | fuel + 1 =>
  let ty ← whnfR (← instantiateMVars ty)
  if ty.isConstOf ``Real then return some []
  if ty.isAppOfArity ``Matrix 3 then
    let args := ty.getAppArgs
    let some m ← finDim args[0]! | return none
    let some n ← finDim args[1]! | return none
    unless (← whnfR args[2]!).isConstOf ``Real do return none
    return some [m, n]
  if let .forallE _ dom body _ := ty then
    if body.hasLooseBVars then return none
    let some d ← finDim dom | return none
    let some ds ← dimsOf body fuel | return none
    return some (d :: ds)
  return none
where
  /-- `n`, for the type `Fin n`. -/
  finDim (t : Lean.Expr) : MetaM (Option Nat) := do
    let t ← whnfR t
    unless t.isAppOfArity ``Fin 1 do return none
    evalNat (t.getArg! 0) |>.run

/-- The dimensions of a term's type, or an error. -/
def dimsOfTerm (t : Lean.Expr) : MetaM Shape := do
  let ty ← inferType t
  match ← dimsOf ty with
  | some ds => return ds
  | none => unsupported m!"Axle cannot compile a term of type{indentExpr ty}\nonly real numbers, vectors `Fin n → ℝ` and matrices `Matrix (Fin m) (Fin n) ℝ` are supported"

/-- Whether a constant may be unfolded: one of the user's, not Lean's or Mathlib's. -/
def unfoldable (c : Name) : MetaM Bool := do
  if c == ``Axle.normSq then return true
  let env ← getEnv
  match env.getModuleIdxFor? c with
  | none => return true
  | some idx =>
    let mod := env.header.moduleNames[idx.toNat]!
    let root := mod.getRoot
    return !([`Init, `Std, `Lean, `Mathlib, `Batteries, `Aesop, `Qq, `Axle].contains root)

/-- The shapes of a function's inputs, as many as are tensors, and of its result. -/
def arity (ty : Lean.Expr) (acc : List Shape := []) (fuel : Nat := 64) : MetaM (List Shape × Shape) := do
  match fuel with
  | 0 => unsupported m!"Axle cannot compile a function of so many arguments"
  | fuel + 1 =>
  let ty ← whnfR ty
  if let .forallE _ dom body _ := ty then
    if !body.hasLooseBVars then
      if let some ds ← dimsOf dom then
        return ← arity body (acc ++ [ds]) fuel
  match ← dimsOf ty with
  | some out => return (acc, out)
  | none => unsupported m!"Axle compiles functions of real numbers, vectors, matrices and tensors whose sizes are numbers, not{indentExpr ty}"

end Axle.Compile
