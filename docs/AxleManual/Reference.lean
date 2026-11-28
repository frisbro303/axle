import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Reference" =>

%%%
tag := "reference"
%%%

This part lists Axle's definitions, grouped by layer, with each definition's documentation as it
appears in the source. The user-facing API, `axle%` and running a compiled definition, will be
listed here once it exists. What follows is the core it builds on.

# StableHLO

{docstring Axle.Shape}

{docstring Axle.StableHLO.ElemType}

{docstring Axle.StableHLO.TensorType}

{docstring Axle.StableHLO.Op}

{docstring Axle.StableHLO.Prog}

{docstring Axle.StableHLO.Var}

{docstring Axle.StableHLO.Args}

# Tensors and values

{docstring Axle.Index}

{docstring Axle.Value}

{docstring Axle.Values}

{docstring Axle.Value.ofMatrix}

{docstring Axle.Value.ofVec}

{docstring Axle.Value.ofReal}

{docstring Axle.Index.equivFin}

{docstring Axle.Index.sum_vector}

{docstring Axle.Index.sum_matrix}

# Operations

{docstring Axle.Op}

{docstring Axle.UnOp}

{docstring Axle.BinOp}

{docstring Axle.Op.meaning}

{docstring Axle.UnOp.eval}

{docstring Axle.BinOp.eval}

# Programs

{docstring Axle.Term}

{docstring Axle.Var}

{docstring Axle.Args}

{docstring Axle.Scope}

{docstring Axle.Term.meaning}

# Lowering, printing and running

{docstring Axle.Lower.op}

{docstring Axle.Lower.term}

{docstring Axle.Term.toStableHLO}

{docstring Axle.StableHLO.Op.mlir}

{docstring Axle.StableHLO.Prog.toModule}

{docstring Axle.Term.toModule}

{docstring Axle.Term.run}

{docstring Axle.Tensor}

{docstring Axle.Tensor.ofFn}

{docstring Axle.Tensor.fill}

{docstring Axle.Tensor.get}

{docstring Axle.Tensor.toList}

{docstring Axle.Tensors}
