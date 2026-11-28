import Axle.Trusted.EmitProgram

/-! # Trusted: running programs on a PJRT backend

**Everything in `Axle/Trusted/` is assumed, not proven.** Host tensors are row-major
little-endian `Float32` bytes, exactly what PJRT reads and writes, so data crosses to the device
as one copy, unconverted. `Term.run` prints a program (`Backend.toModule`) and hands it with the
input bytes to the C bridge (`c/axle_pjrt.c`), which compiles it (cached by module text) with the
PJRT plugin named by `AXLE_PJRT_PLUGIN`, or else the CPU plugin the build fetched, and returns the
result bytes.

What is trusted: the bridge passes buffers to and from the plugin unchanged, and the plugin
implements StableHLO's semantics in `f32`. -/

namespace Axle

/-- A tensor of `Float32`s in host memory, row-major. -/
structure Tensor (s : Shape) where
  private mk ::
  /-- `s.size * 4` bytes. -/
  data : ByteArray

namespace Tensor

variable {s : Shape}

@[inline] private def pushF32 (b : ByteArray) (x : Float32) : ByteArray :=
  let w := x.toBits
  b.push w.toUInt8 |>.push (w >>> 8).toUInt8 |>.push (w >>> 16).toUInt8 |>.push (w >>> 24).toUInt8

/-- The tensor with entries `f i` (`i` in row-major order). -/
def ofFn (f : Index s → Float32) : Tensor s := Id.run do
  let mut out := ByteArray.emptyWithCapacity (s.size * 4)
  for k in List.finRange s.size do
    out := pushF32 out (f ((Index.equivFin s).symm k))
  return ⟨out⟩

/-- The tensor with every entry `x`. -/
def fill (x : Float32) : Tensor s := ofFn fun _ => x

@[extern "axle_f32_get"]
private opaque f32At (data : @& ByteArray) (k : USize) : Float32

/-- The entry at position `i`. -/
def get (t : Tensor s) (i : Index s) : Float32 := f32At t.data ((Index.equivFin s i).val.toUSize)

/-- The entry at row-major position `k`. -/
def getFlat (t : Tensor s) (k : Fin s.size) : Float32 := f32At t.data k.val.toUSize

/-- All entries in row-major order. -/
def toList (t : Tensor s) : List Float32 := (List.finRange s.size).map t.getFlat

/-- A matrix as its list of rows. -/
def rows {m n : ℕ} (t : Tensor [m, n]) : List (List Float32) :=
  (List.finRange m).map fun i => (List.finRange n).map fun j => t.get (i, j, ())

instance : Repr (Tensor s) where
  reprPrec t _ := match s with
    | [_, _] => repr (t.rows.map (·.map Float32.toFloat))
    | _ => repr (t.toList.map Float32.toFloat)

/-- Raw bytes from the device, known to have the right size. -/
def ofBytesUnchecked (data : ByteArray) : Tensor s := ⟨data⟩

end Tensor

/-- Several tensors. -/
def Tensors : List Shape → Type
  | [] => Unit
  | s :: ss => Tensor s × Tensors ss

namespace Internal

/-- Compile `code` (cached by its text) and run it on `ins` with the given shapes; returns the
bytes of results with `outSizes` entries. -/
@[extern "axle_pjrt_run"]
opaque runRaw (code : @& String) (ins : @& Array ByteArray) (shapes : @& Array (Array USize))
    (outSizes : @& Array USize) : IO (Array ByteArray)

def tensorsData : {ss : List Shape} → Tensors ss → Array ByteArray
  | [], _ => #[]
  | _ :: _, (t, ts) => #[t.data] ++ tensorsData ts

def shapesArray (ss : List Shape) : Array (Array USize) :=
  (ss.map fun s => (s.map Nat.toUSize).toArray).toArray

def ofResults : (ss : List Shape) → List ByteArray → Tensors ss
  | [], _ => ()
  | _ :: ss, b :: bs => (Tensor.ofBytesUnchecked b, ofResults ss bs)
  | _ :: ss, [] => (Tensor.ofBytesUnchecked ByteArray.empty, ofResults ss [])

end Internal

/-- **Run a program on the backend**: its inputs are the variables in scope. -/
def Term.run {ins r : List Shape} (t : Term ins r) (xs : Tensors ins) :
    IO (Tensors r) := do
  let outs ← Internal.runRaw (Backend.toModule t) (Internal.tensorsData xs)
    (Internal.shapesArray ins) (r.map (·.size.toUSize)).toArray
  return Internal.ofResults r outs.toList

end Axle
