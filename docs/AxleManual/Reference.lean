import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Reference" =>

%%%
tag := "reference"
number := false
%%%

Every definition you use, with its documentation from the source. A test checks that none is
missing.

# Programs

{docstring Axle.ArrayOps}

{docstring Axle.Arr.const}

{docstring Axle.Arr.eye}

{docstring Axle.Arr.abs}

{docstring Axle.Arr.sqrt}

{docstring Axle.Arr.exp}

{docstring Axle.Arr.sign}

{docstring Axle.Arr.scale}

{docstring Axle.Arr.broadcast}

{docstring Axle.Arr.contract}

{docstring Axle.Arr.matmul}

{docstring Axle.Arr.mulVec}

{docstring Axle.Arr.dot}

{docstring Axle.Arr.transpose}

{docstring Axle.Arr.sumLast}

{docstring Axle.Arr.sum}

{docstring Axle.Arr.reshape}

{docstring Axle.Arr.share}

{docstring Axle.Arr.loop}

{docstring Axle.Arr.grad}

# Running

{docstring Axle.jitOf}

{docstring Axle.stablehloOf}

{docstring Axle.Tensor}

{docstring Axle.Tensor.ofFn}

{docstring Axle.Tensor.ofList}

{docstring Axle.Tensor.fill}

{docstring Axle.Tensor.get}

{docstring Axle.Tensor.getFlat}

{docstring Axle.Tensor.toList}

{docstring Axle.Tensor.rows}

{docstring Axle.Tensors}

{docstring Axle.Buffer}

{docstring Axle.RunsIn}

{docstring Axle.Curry}

# The guarantee

{docstring Axle.jit_computes}

{docstring Axle.Faithful}

{docstring Axle.compileFn_computes}

# Exact values

{docstring Axle.Value}

{docstring Axle.Values}

{docstring Axle.Values.single}

{docstring Axle.Value.ofReal}

{docstring Axle.Value.ofVec}

{docstring Axle.Value.ofMatrix}

{docstring Axle.Value.matrixEquiv}

{docstring Axle.Value.apply_vec}

{docstring Axle.Value.apply_matrix}

{docstring Axle.Value.toVec_row}

{docstring Axle.Value.toReal_map}

{docstring Axle.Index}

{docstring Axle.Index.equivFin}

{docstring Axle.Index.append}

{docstring Axle.Index.fst}

{docstring Axle.Index.snd}

{docstring Axle.Index.appendEquiv}

{docstring Axle.Index.sum_vector}

{docstring Axle.Index.sum_matrix}

{docstring Axle.Index.sum_append}
