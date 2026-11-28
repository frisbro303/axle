import Illuminate

/-! # Diagram helpers for the Axle manual

Small, consistently styled building blocks for the manual's `diagram` code blocks (Verso renders
them with Illuminate at build time): labelled boxes, arrows between them, and titled groups.
Colours encode the trust story used throughout the manual:

* `proven` (green): definitions and theorems checked by Lean;
* `trusted` (amber): what Axle assumes (the chapter on trust);
* `external` (grey-blue): XLA, PJRT plugins, hardware;
* `user` (blue): what a user writes;
* `math` (violet): exact mathematics (Mathlib, real numbers). -/

namespace AxleManual.Dia

open Illuminate Diagram

/-- The diagrams of the manual. -/
abbrev D := Diagram Illuminate.SVG

/-! ## Palette -/

def proven : Color := Color.rgb 223 240 216
def trusted : Color := Color.rgb 252 232 196
def external : Color := Color.rgb 220 228 238
def user : Color := Color.rgb 214 230 250
def math : Color := Color.rgb 234 224 246
def plain : Color := Color.white
def ink : Color := Color.rgb 40 40 40
def faint : Color := Color.rgb 110 110 110

/-- The font size of box labels. -/
def fs : Float := 12

/-- The size of a block of (possibly multi-line) text at size `size`. -/
def textSize (s : String) (size : Float := fs) (mono : Bool := false) : Float × Float :=
  let lines := s.splitOn "\n"
  let width (l : String) : Float :=
    if mono then 0.62 * size * l.length.toFloat else estimateTextWidth size l
  let w := lines.foldl (fun acc l => max acc (width l)) 0
  (w, size * 1.25 * lines.length.toFloat)

/-- A text label (multi-line allowed), centred. -/
def label (s : String) (size : Float := fs) (mono : Bool := false) (color : Color := ink) : D :=
  text s { fontSize := size, fontFamily := if mono then "monospace" else "sans-serif", color }

/-- **A named, labelled box.** Arrows refer to it by `n`. -/
def box (n : Lean.Name) (s : String) (fill : Color := plain) (mono : Bool := false)
    (minW : Float := 0) (minH : Float := 0) (dashed : Bool := false) : D :=
  let (w, h) := textSize s (mono := mono)
  let w := max minW (w + 18)
  let h := max minH (h + 10)
  let shape : D := roundedRect w h 5 (fill := .solid { color := fill })
    (stroke := { color := ink, width := 1, dash := if dashed then .dashed else .solid }) (name := some n)
  atop (label s (mono := mono)) shape

/-- An arrow from box `a` to box `b` (ending at their edges), optionally labelled. -/
def arrow (a b : Lean.Name) (lbl : String := "") (dashed : Bool := false) (d : D) : D :=
  let stroke : Stroke := { color := ink, width := 1.2, dash := if dashed then .dashed else .solid }
  d.connectEdge { point := a } { point := b } (stroke := stroke) (arrowhead := some {})
    (label := if lbl.isEmpty then none
      else some { label := (label lbl (size := 10) (color := faint)).pad 2, upright := true })

/-- Several arrows at once: `(from, to, label)`. -/
def arrows (es : List (Lean.Name × Lean.Name × String)) (d : D) : D :=
  es.foldl (fun d (a, b, l) => arrow a b l (d := d)) d

/-- A titled group: a light frame around `d` with a caption above. -/
def group (title : String) (d : D) (fill : Color := Color.rgba 0 0 0 0.03) : D :=
  let body := d.pad 8
  let framed := filledFrame body (fill := .solid { color := fill })
    (stroke := { color := faint, width := 0.8, dash := .dashed })
  vsep 4 [label title (size := 11) (color := faint), framed]

/-- Items side by side / stacked, with the manual's standard gaps. -/
def row (ds : List D) (gap : Float := 50) : D := hsep gap ds
def col (ds : List D) (gap : Float := 34) : D := vsep gap ds

/-- A legend of the palette, optionally without `external`. -/
def legend (withExternal : Bool := true) : D :=
  row (gap := 10) ([box `lg1 "proven" proven, box `lg2 "trusted" trusted] ++
    (if withExternal then [box `lg3 "external" external] else []) ++
    [box `lg4 "user code" user, box `lg5 "mathematics" math])
  |>.scopeNames

end AxleManual.Dia
