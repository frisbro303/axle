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
appears in the source.

# Writing and running programs

{docstring Axle.ArrayOps}

{docstring Axle.Arr.matmul}

{docstring Axle.Arr.mulVec}

{docstring Axle.Arr.dot}

{docstring Axle.Arr.transpose}

{docstring Axle.Arr.sum}

{docstring Axle.Arr.eye}

{docstring Axle.Arr.loop}

{docstring Axle.Arr.share}

{docstring Axle.jitOf}

{docstring Axle.stablehloOf}

{docstring Axle.Tensor}

{docstring Axle.Tensor.ofFn}

{docstring Axle.Tensor.ofList}

{docstring Axle.Tensor.fill}

{docstring Axle.Tensor.get}

{docstring Axle.Tensor.toList}

# Meaning and correctness

{docstring Axle.jit_computes}

{docstring Axle.Faithful}

{docstring Axle.compileFn_computes}

{docstring Axle.meaning}

{docstring Axle.compileFn}

{docstring Axle.compileFn_meaning}

{docstring Axle.Tracer}

{docstring Axle.Expr}

{docstring Axle.FOp}

{docstring Axle.FOp.meaning}

{docstring Axle.Expr.eval}

{docstring Axle.Expr.compile}

# Tensors and values

{docstring Axle.Shape}

{docstring Axle.Index}

{docstring Axle.Value}

{docstring Axle.Values}

{docstring Axle.Value.ofMatrix}

{docstring Axle.Value.ofVec}

{docstring Axle.Value.ofReal}

{docstring Axle.Index.equivFin}

{docstring Axle.Index.sum_vector}

{docstring Axle.Index.sum_matrix}

# StableHLO

{docstring Axle.StableHLO.ElemType}

{docstring Axle.StableHLO.TensorType}

{docstring Axle.StableHLO.Op}

{docstring Axle.StableHLO.Prog}

{docstring Axle.StableHLO.Var}

{docstring Axle.StableHLO.Args}

{docstring Axle.StableHLO.Op.meaning}

{docstring Axle.StableHLO.Prog.meaning}

{docstring Axle.StableHLO.Op.mlir}

{docstring Axle.StableHLO.Prog.toModule}

{docstring Axle.StableHLO.Prog.run}
