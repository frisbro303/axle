import Axle.Term.Meaning
import Axle.Trusted.PJRT

/-! # Axle: Mathlib definitions, compiled to StableHLO

Under development (see the status table in `README.md`). Currently:

* a typed model of StableHLO programs, the foundation (`Axle/StableHLO`);
* shapes, positions and exact values (`Axle/Tensor`);
* operations (`Op`) and their meanings in Mathlib's terms (`Axle/Op`);
* programs (`Term`) and their meaning (`Axle/Term`);
* lowering programs to StableHLO, printing it, and running it on XLA (`Axle/Trusted`).

The reader that compiles Mathlib definitions to programs comes next.

What is assumed rather than proven is exactly `Axle/Trusted/` and the C bridge `c/`. -/
