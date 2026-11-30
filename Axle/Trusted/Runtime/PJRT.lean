import Axle.Trusted.Print
import Axle.Tensor.Shape

/-! # Trusted: running programs on a PJRT backend

**Everything in `Axle/Trusted/` is assumed, not proven.** A tensor's entries are row-major
little-endian `f32` or `f64` values, exactly Lean's `Float32` and `Float` and exactly what PJRT
reads and writes, so they reach XLA unconverted and no rounding happens outside the program. They
live in a `Buffer` owned by the C bridge (`Axle/Trusted/Runtime/axle_pjrt.c`): in aligned host
memory, which XLA reads in place, or held by XLA. `Prog.run` hands a printed program and its input
buffers to the bridge, which runs it with the PJRT plugin named by `AXLE_PJRT_PLUGIN`, or else the
CPU plugin the build fetched (its path is built into the bridge). The results stay with XLA: they
are read in place on the CPU, copied to the host when first read on other devices, and passed to
later programs without leaving XLA.

The bridge compiles each module once and keeps the executable for the rest of the process, found
again by the identity of the module text, which `jit f` prints once. It compiles with one replica and one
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

private opaque BufferPointed : NonemptyType

/-- The entries of a tensor, owned by the C bridge: in aligned host memory, or held by XLA, or both.
XLA reads host memory in place, and the bridge keeps the buffer it makes for XLA, so passing a tensor
to a program copies nothing; a program's result stays with XLA, and is read in place when XLA's
memory is host memory (on the CPU) or else copied to the host when it is first read. -/
def Buffer : Type := BufferPointed.type

instance : Nonempty Buffer := BufferPointed.property

@[extern "axle_buffer_of_bytes"]
private opaque Buffer.ofBytes (data : @& ByteArray) (dims : @& Array USize) (elem : UInt8) : Buffer

@[extern "axle_buffer_f32_get"]
private opaque Buffer.f32At (b : @& Buffer) (k : USize) : Float32

@[extern "axle_buffer_f64_get"]
private opaque Buffer.f64At (b : @& Buffer) (k : USize) : Float

/-- A tensor of floats of type `ft` (by default `f32`), in row-major order, held in host memory or
by XLA after a program computed it. -/
structure Tensor (s : Shape) (ft : FloatType := .f32) where
  private mk ::
  /-- The `s.size` entries. -/
  buf : Buffer

namespace Tensor

variable {s : Shape} {ft : FloatType}

@[inline] private def pushBytes (b : ByteArray) (w : UInt64) : ℕ → ByteArray
  | 0 => b
  | k + 1 => pushBytes (b.push w.toUInt8) (w >>> 8) k

@[inline] private def push : (ft : FloatType) → ByteArray → ft.Scalar → ByteArray
  | .f32, b, x => pushBytes b x.toBits.toUInt64 4
  | .f64, b, x => pushBytes b x.toBits 8

private def entryAt : (ft : FloatType) → Buffer → USize → ft.Scalar
  | .f32, b, k => b.f32At k
  | .f64, b, k => b.f64At k

/-- The dimensions of shape `s`, for the bridge. -/
private def dims (s : Shape) : Array USize := (s.map Nat.toUSize).toArray

/-- The tensor with entries `f i` (`i` in row-major order). -/
def ofFn (f : Index s → ft.Scalar) : Tensor s ft := Id.run do
  let mut out := ByteArray.emptyWithCapacity (s.size * ft.bytes)
  for k in List.finRange s.size do
    out := push ft out (f ((Index.equivFin s).symm k))
  return ⟨Buffer.ofBytes out (dims s) ft.code⟩

/-- The tensor with every entry `x`. -/
def fill (x : ft.Scalar) : Tensor s ft := ofFn fun _ => x

/-- The tensor with entries `xs` in row-major order (missing entries `0`). -/
def ofList (xs : List Float) : Tensor s ft :=
  ofFn fun i => ft.ofFloat (xs.getD (Index.equivFin s i).val 0)

/-- The entry at position `i`. -/
def get (t : Tensor s ft) (i : Index s) : ft.Scalar :=
  entryAt ft t.buf (Index.equivFin s i).val.toUSize

/-- The entry at row-major position `k`. -/
def getFlat (t : Tensor s ft) (k : Fin s.size) : ft.Scalar := entryAt ft t.buf k.val.toUSize

/-- All entries in row-major order, as `Float`s. -/
def toList (t : Tensor s ft) : List Float := (List.finRange s.size).map (ft.toFloat <| t.getFlat ·)

/-- A matrix as its list of rows, as `Float`s. -/
def rows {m n : ℕ} (t : Tensor [m, n] ft) : List (List Float) :=
  (List.finRange m).map fun i => (List.finRange n).map fun j => ft.toFloat (t.get (i, j, ()))

instance : Repr (Tensor s ft) where
  reprPrec t _ := match s with
    | [_, _] => repr t.rows
    | _ => repr t.toList

/-- A buffer from the bridge, known to hold a tensor of shape `s`. -/
private def ofBufferUnchecked (b : Buffer) : Tensor s ft := ⟨b⟩

end Tensor

/-- Several tensors. -/
def Tensors (ft : FloatType) : List Shape → Type
  | [] => Unit
  | s :: ss => Tensor s ft × Tensors ft ss

namespace Internal

/-- Run the program `code` (compiled once, and found again by the identity of `code`) on `ins`, in
the float type with code `elem`; returns its `nout` results. -/
@[extern "axle_pjrt_run"]
opaque runRaw (code : @& String) (ins : @& Array Buffer) (nout : USize) (elem : UInt8) :
    IO (Array Buffer)

/-- The buffers of several tensors, in order. -/
def tensorsData {ft : FloatType} : {ss : List Shape} → Tensors ft ss → Array Buffer
  | [], _ => #[]
  | _ :: _, (t, ts) => #[t.buf] ++ tensorsData ts

/-- Several tensors from the buffers of a program's results. -/
def ofResults {ft : FloatType} : (ss : List Shape) → List Buffer → Tensors ft ss
  | [], _ => ()
  | s :: ss, b :: bs => (Tensor.ofBufferUnchecked b, ofResults ss bs)
  | s :: ss, [] =>
    (Tensor.ofBufferUnchecked (Buffer.ofBytes ByteArray.empty (Tensor.dims s) ft.code),
      ofResults ss [])

end Internal

/-- **Run a program on the backend**: its inputs are the values in scope. -/
def StableHLO.Prog.run {ins r : List Shape} (ft : FloatType) (p : Prog (ins.map (ty ft)) (r.map (ty ft)))
    (xs : Tensors ft ins) : IO (Tensors ft r) :=
  runModule (r := r) ft p.toModule xs
where
  /-- Run the printed module `text` of a program. -/
  runModule {r : List Shape} (ft : FloatType) (text : String) (xs : Tensors ft ins) :
      IO (Tensors ft r) := do
    let outs ← Internal.runRaw text (Internal.tensorsData xs) r.length.toUSize ft.code
    return Internal.ofResults r outs.toList

end Axle
