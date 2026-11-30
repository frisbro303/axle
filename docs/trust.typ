#import "@local/tdg:0.1.0": *
#show: docs.doc.with("trust", title: "Trust", order: 7,
  description: "Axle's axioms, and what the build checks.")

What runs computes your function by proof from Axle's axioms. Everything else is checked by Lean's
kernel. `#print axioms f.run_spec` lists the axioms a function relies on: Lean's `propext`,
`Classical.choice` and `Quot.sound`, and the axioms below.

The axioms are in `Axle/Trusted/Axioms.lean`, in three parts:

- *Each operation.* An operation written as StableHLO computes what the model says (`Op.meaning`).
  Each is checked against its section of the
  #link("https://openxla.org/stablehlo/spec")[StableHLO specification].
- *Programs.* A printed module computes its operations in order, its loops step by step, and returns
  its results. Checked against the printer.
- *XLA.* XLA computes what the specification says. A claim about XLA, not Axle.

They are consistent as long as text that is the same means the same.

#include "axioms.typ"

= Outside the axioms

The axioms are about exact values. Two things cannot be stated in Lean and are assumed:

- XLA computes in `f32` or `f64`, rounding each operation. Axle does not analyse rounding, division
  by zero or overflow (#link("/sharp-bits/")[sharp bits]).
- The C bridge (`Axle/Trusted/Runtime/`) passes buffers to XLA and back unchanged, and the plugin is
  the pinned one, checked by SHA-256 and a build-provenance attestation.

= The trusted base

`Axle/Trusted/` holds what the axioms are about: the typed model of StableHLO, its meaning, the
printer, the axioms, and the runtime. Each file says what is trusted about it, and every operation
the printer prints is shown in a golden test. #link("/invariants/")[Invariants] lists every check.
