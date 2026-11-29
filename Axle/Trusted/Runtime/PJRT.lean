import Axle.Trusted.Print
import Axle.Tensor.Shape

/-! # Trusted: running programs on a PJRT backend

**Everything in `Axle/Trusted/` is assumed, not proven.** Host tensors are row-major
little-endian `f32` or `f64` bytes, exactly Lean's `Float32` and `Float` and exactly what PJRT
reads and writes, so data crosses to the device as one copy, unconverted, and no rounding happens
outside the program. `Prog.run` prints a program (`Prog.toModule`) and hands it with the input
bytes to the C bridge (`Axle/Trusted/Runtime/axle_pjrt.c`), which runs it with the PJRT plugin named by
`AXLE_PJRT_PLUGIN`, or else the CPU plugin the build fetched (its path is built into the bridge),
and returns the result bytes.

The bridge compiles each module once and caches the executable by its text for the rest of the
process, so later calls only upload, execute and download. It compiles with one replica and one
partition (a serialized `xla.CompileOptionsProto`; empty options would leave the replica count at
0, on which XLA aborts). It frees every PJRT buffer, event and error, and reports the message of a
failed PJRT call as an `IO` error.

What is trusted: the bridge passes buffers to and from the plugin unchanged, and the plugin
implements StableHLO's semantics in `f32` and `f64`. -/

namespace Axle

open StableHLO

/-- The Lean type of a float of type `ft`. -/
@[reducible] def StableHLO.FloatType.Scalar : FloatType → Type
  | .f32 => Float32
  | .f64 => Float

/-- The bytes of one entry. -/
def StableHLO.FloatType.bytes : FloatType → ℕ
  | .f32 => 4
  | .f64 => 8

/-- The PJRT bridge's code for a float type. -/
def StableHLO.FloatType.code : FloatType → UInt8
  | .f32 => 0
  | .f64 => 1

/-- A float as a `Float` (exact). -/
def StableHLO.FloatType.toFloat : (ft : FloatType) → ft.Scalar → Float
  | .f32, x => x.toFloat
  | .f64, x => x

/-- The float of type `ft` nearest to a `Float`. -/
def StableHLO.FloatType.ofFloat : (ft : FloatType) → Float → ft.Scalar
  | .f32, x => x.toFloat32
  | .f64, x => x

/-- A tensor of floats of type `ft` (by default `f32`) in host memory, row-major. -/
structure Tensor (s : Shape) (ft : FloatType := .f32) where
  private mk ::
  /-- `s.size * ft.bytes` bytes. -/
  data : ByteArray

namespace Tensor

variable {s : Shape} {ft : FloatType}

@[inline] private def pushBytes (b : ByteArray) (w : UInt64) : ℕ → ByteArray
  | 0 => b
  | k + 1 => pushBytes (b.push w.toUInt8) (w >>> 8) k

@[inline] private def push : (ft : FloatType) → ByteArray → ft.Scalar → ByteArray
  | .f32, b, x => pushBytes b x.toBits.toUInt64 4
  | .f64, b, x => pushBytes b x.toBits 8

@[extern "axle_f32_get"]
private opaque f32At (data : @& ByteArray) (k : USize) : Float32

@[extern "axle_f64_get"]
private opaque f64At (data : @& ByteArray) (k : USize) : Float

private def entryAt : (ft : FloatType) → ByteArray → USize → ft.Scalar
  | .f32, b, k => f32At b k
  | .f64, b, k => f64At b k

/-- The tensor with entries `f i` (`i` in row-major order). -/
def ofFn (f : Index s → ft.Scalar) : Tensor s ft := Id.run do
  let mut out := ByteArray.emptyWithCapacity (s.size * ft.bytes)
  for k in List.finRange s.size do
    out := push ft out (f ((Index.equivFin s).symm k))
  return ⟨out⟩

/-- The tensor with every entry `x`. -/
def fill (x : ft.Scalar) : Tensor s ft := ofFn fun _ => x

/-- The tensor with entries `xs` in row-major order (missing entries `0`). -/
def ofList (xs : List Float) : Tensor s ft :=
  ofFn fun i => ft.ofFloat (xs.getD (Index.equivFin s i).val 0)

/-- The entry at position `i`. -/
def get (t : Tensor s ft) (i : Index s) : ft.Scalar :=
  entryAt ft t.data (Index.equivFin s i).val.toUSize

/-- The entry at row-major position `k`. -/
def getFlat (t : Tensor s ft) (k : Fin s.size) : ft.Scalar := entryAt ft t.data k.val.toUSize

/-- All entries in row-major order, as `Float`s. -/
def toList (t : Tensor s ft) : List Float := (List.finRange s.size).map (ft.toFloat <| t.getFlat ·)

/-- A matrix as its list of rows, as `Float`s. -/
def rows {m n : ℕ} (t : Tensor [m, n] ft) : List (List Float) :=
  (List.finRange m).map fun i => (List.finRange n).map fun j => ft.toFloat (t.get (i, j, ()))

instance : Repr (Tensor s ft) where
  reprPrec t _ := match s with
    | [_, _] => repr t.rows
    | _ => repr t.toList

/-- Raw bytes from the device, known to have the right size. -/
def ofBytesUnchecked (data : ByteArray) : Tensor s ft := ⟨data⟩

end Tensor

/-- Several tensors. -/
def Tensors (ft : FloatType) : List Shape → Type
  | [] => Unit
  | s :: ss => Tensor s ft × Tensors ft ss

namespace Internal

/-- Compile `code` (cached by its text) and run it on `ins` with the given shapes, in the float
type with code `elem`; returns the bytes of results with `outSizes` entries. -/
@[extern "axle_pjrt_run"]
opaque runRaw (code : @& String) (ins : @& Array ByteArray) (shapes : @& Array (Array USize))
    (outSizes : @& Array USize) (elem : UInt8) : IO (Array ByteArray)

def tensorsData {ft : FloatType} : {ss : List Shape} → Tensors ft ss → Array ByteArray
  | [], _ => #[]
  | _ :: _, (t, ts) => #[t.data] ++ tensorsData ts

def shapesArray (ss : List Shape) : Array (Array USize) :=
  (ss.map fun s => (s.map Nat.toUSize).toArray).toArray

def ofResults {ft : FloatType} : (ss : List Shape) → List ByteArray → Tensors ft ss
  | [], _ => ()
  | _ :: ss, b :: bs => (Tensor.ofBytesUnchecked b, ofResults ss bs)
  | _ :: ss, [] => (Tensor.ofBytesUnchecked ByteArray.empty, ofResults ss [])

end Internal

/-- **Run a program on the backend**: its inputs are the values in scope. -/
def StableHLO.Prog.run {ins r : List Shape} (ft : FloatType) (p : Prog (ins.map (ty ft)) (r.map (ty ft)))
    (xs : Tensors ft ins) : IO (Tensors ft r) :=
  runModule (r := r) ft p.toModule xs
where
  /-- Run the printed module `text` of a program. -/
  runModule {r : List Shape} (ft : FloatType) (text : String) (xs : Tensors ft ins) :
      IO (Tensors ft r) := do
    let outs ← Internal.runRaw text (Internal.tensorsData xs) (Internal.shapesArray ins)
      (r.map (·.size.toUSize)).toArray ft.code
    return Internal.ofResults r outs.toList

end Axle
