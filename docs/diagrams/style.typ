/// The look shared by the documentation's diagrams.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#let ink = rgb(40, 40, 40)
#let faint = rgb(95, 95, 95)
#let trusted = rgb(252, 232, 196)
#let user = rgb(214, 230, 250)
#let math = rgb(234, 224, 246)
#let external = rgb(222, 226, 232)

/// A box with a name and, below it, what it is.
#let rep(pos, name, what, fill, width: 44mm) = node(pos,
  align(center)[*#name* \ #text(size: 8.5pt)[#what]],
  fill: fill, stroke: 0.6pt + ink, corner-radius: 4pt, inset: 7pt, width: width)

/// The label of an edge.
#let lbl(body) = text(size: 8.5pt, fill: faint)[#body]

/// One entry of a legend: a colour and what it means.
#let key(fill, what) = box[#box(width: 7pt, height: 7pt, fill: fill, stroke: 0.5pt + ink,
  radius: 1.5pt, baseline: 0.5pt) #h(3pt) #text(size: 8.5pt)[#what]]

/// A diagram on a white card, readable in both of the site's themes, drawn as SVG on the web.
#let card(body) = {
  let content = box(fill: white, inset: 10pt, radius: 4pt, {
    set text(font: ("Helvetica Neue", "Libertinus Serif"), size: 10pt, fill: ink)
    set align(center)
    body
  })
  context if target() == "html" {
    html.elem("div", attrs: (style: "display: flex; justify-content: center"), html.frame(content))
  } else { align(center, content) }
}
