import Axle.Trusted.Lower

/-! # Trusted: running programs on a PJRT backend

**Everything in `Axle/Trusted/` is assumed, not proven.** A tensor's entries are row-major
little-endian `f32` or `f64` values, exactly Lean's `Float32` and `Float` and exactly what PJRT
reads and writes, so they reach XLA unconverted and no rounding happens outside the program. They
live in a `Buffer` owned by the C bridge (`Axle/Trusted/Runtime/axle_pjrt.c`): in aligned host
memory, which XLA reads in place, or held by XLA. `runModule` hands a printed program and its input
buffers to the bridge, which runs it with the PJRT plugin named by `AXLE_PJRT_PLUGIN`, or else the
CPU plugin the build fetched (its path is built into the bridge). The results stay with XLA: they
are read in place on the CPU, copied to the host when first read on other devices, and passed to
later programs without leaving XLA.

The bridge compiles each module once and keeps the executable for the rest of the process, found
again by the identity of the module text, which `@[axle]` prints once. It compiles with one replica and one
partition (a serialized `xla.CompileOptionsProto`; empty options would leave the replica count at
0, on which XLA aborts). It frees every PJRT buffer, event and error, and reports the message of a
failed PJRT call as an `IO` error.

What is trusted: the bridge passes buffers to and from the plugin unchanged, and the plugin
implements StableHLO's semantics in `f32` and `f64`. -/

namespace Axle

open HLO

/-- The Lean type of a float of type `ft`. -/
@[reducible] def HLO.FloatType.Scalar : FloatType → Type
  | .f32 => Float32
  | .f64 => Float

/-- The bytes of one entry. -/
def HLO.FloatType.bytes : FloatType → Nat
  | .f32 => 4
  | .f64 => 8

/-- The PJRT bridge's code for a float type. -/
def HLO.FloatType.code : FloatType → UInt8
  | .f32 => 0
  | .f64 => 1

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

@[inline] private def pushBytes (b : ByteArray) (w : UInt64) : Nat → ByteArray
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

/-- The tensor with entry `f k` at row-major position `k`. -/
def ofFn (f : Fin s.size → ft.Scalar) : Tensor s ft := Id.run do
  let mut out := ByteArray.emptyWithCapacity (s.size * ft.bytes)
  for k in List.finRange s.size do
    out := push ft out (f k)
  return ⟨Buffer.ofBytes out (dims s) ft.code⟩

/-- The entry at row-major position `k`. -/
def get (t : Tensor s ft) (k : Fin s.size) : ft.Scalar := entryAt ft t.buf k.val.toUSize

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

end Internal

/-- **Run a printed module** on the backend, in the float type `ft`, on the inputs `xs`, with one
result of shape `r`. -/
def runModule {ins : List Shape} (r : Shape) (ft : FloatType) (text : String) (xs : Tensors ft ins) :
    IO (Tensor r ft) := do
  let outs ← Internal.runRaw text (Internal.tensorsData xs) 1 ft.code
  match outs.toList with
  | b :: _ => return Tensor.ofBufferUnchecked b
  | [] => throw (IO.userError "axle: XLA returned no result")

end Axle
