import Axle.Term.Meaning
import Axle.Trusted.PJRT

/-! # Axle: Mathlib definitions, compiled to StableHLO

Under development (see the status table in `README.md`). Currently:

* operations (`Op`) and their meanings in Mathlib's terms (`Axle/StableHLO`);
* programs (`Term`) and their meaning (`Axle/Term`);
* printing programs as StableHLO and running them on XLA (`Axle/Trusted`).

The reader that compiles Mathlib definitions to programs comes next.

What is assumed rather than proven is exactly `Axle/Trusted/` and the C bridge `c/`. -/
