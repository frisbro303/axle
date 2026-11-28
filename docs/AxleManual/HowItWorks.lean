import VersoManual
import AxleManual.Architecture
import AxleManual.Tensors
import AxleManual.Meaning
import AxleManual.Trust

open Verso.Genre Manual

#doc (Manual) "How Axle works" =>

%%%
tag := "how-it-works"
%%%

This part explains how Axle keeps its promise, in four chapters. The first gives the overall
structure of the library. The second describes the tensors and operations programs are made of.
The third explains how a definition becomes a program, why that program computes the definition,
and how it is printed as StableHLO. The last states precisely what is trusted.

{include AxleManual.Architecture}

{include AxleManual.Tensors}

{include AxleManual.Meaning}

{include AxleManual.Trust}
