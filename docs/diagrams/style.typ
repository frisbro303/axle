/// The look shared by the documentation's diagrams, in a light and a dark palette.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

/// The colours of a diagram on a light page.
#let light = (
  bg: white, ink: rgb(40, 40, 40), faint: rgb(95, 95, 95),
  trusted: rgb(252, 232, 196), user: rgb(214, 230, 250), math: rgb(234, 224, 246),
  external: rgb(222, 226, 232),
)

/// The colours of a diagram on a dark page.
#let dark = (
  bg: rgb(22, 27, 34), ink: rgb(222, 228, 235), faint: rgb(160, 168, 178),
  trusted: rgb(84, 64, 30), user: rgb(30, 54, 88), math: rgb(62, 48, 88),
  external: rgb(50, 56, 66),
)

/// A box with a name and, below it, what it is.
#let rep(p, pos, name, what, fill, width: 44mm) = node(pos,
  align(center)[*#name* \ #text(size: 8.5pt)[#what]],
  fill: fill, stroke: 0.6pt + p.ink, corner-radius: 4pt, inset: 7pt, width: width)

/// The label of an edge.
#let lbl(p, body) = text(size: 8.5pt, fill: p.faint)[#body]

/// One entry of a legend: a colour and what it means.
#let key(p, fill, what) = box[#box(width: 7pt, height: 7pt, fill: fill, stroke: 0.5pt + p.ink,
  radius: 1.5pt, baseline: 0.5pt) #h(3pt) #text(size: 8.5pt)[#what]]

/// A diagram, drawn by `draw` from a palette, on a card. On the web it is drawn in both palettes as
/// SVG, and the page shows the one of its theme. In a PDF it is drawn light.
#let card(draw) = {
  let drawn(p) = box(fill: p.bg, inset: 10pt, radius: 4pt, {
    set text(font: ("Helvetica Neue", "Libertinus Serif"), size: 10pt, fill: p.ink)
    set align(center)
    draw(p)
  })
  let centred(class, p) = html.elem("div", attrs: (class: class),
    html.elem("div", attrs: (style: "display: flex; justify-content: center"), html.frame(drawn(p))))
  context if target() == "html" {
    centred("light-only diagram", light) + centred("dark-only diagram", dark)
  } else { align(center, drawn(light)) }
}
