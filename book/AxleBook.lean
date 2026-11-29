import VersoManual
import AxleBook.FirstFunction
import AxleBook.Arrays
import AxleBook.Proving
import AxleBook.Gradients
import AxleBook.Loops

open Verso.Genre Manual

#doc (Manual) "Numerics in Lean with Axle" =>

%%%
shortTitle := "The Axle book"
authors := ["The Axle contributors"]
%%%

This book teaches Axle by example. Each chapter writes a few numerical functions, runs them on
XLA, and proves things about them. It assumes you know some Lean and have seen Mathlib's real
numbers, vectors and matrices; it does not assume you know JAX or XLA.

Axle's documentation, at [frisbro303.github.io/axle](https://frisbro303.github.io/axle/), is the
place to look things up: how to install Axle, every construct `@[jit]` compiles, the reference,
and how Axle knows that what runs is what you wrote. Every Lean example in this book is checked
against Axle when the book is built.

{include 1 AxleBook.FirstFunction}

{include 1 AxleBook.Arrays}

{include 1 AxleBook.Proving}

{include 1 AxleBook.Gradients}

{include 1 AxleBook.Loops}
