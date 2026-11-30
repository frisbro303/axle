#import "@local/tdg:0.1.0": *

#show: site.with(
  title: "Axle",
  url: "https://frisbro303.github.io/axle/",
  icon: path("logo/axle-mark.svg"),
  nav: (("llms.txt", "llms.txt"), ("GitHub", "https://github.com/frisbro303/axle")),
  search: true,
)
#show: code-links.with(namespaces: ("Axle.", "Axle.StableHLO."))

#include "index.typ"
#include "install.typ"
#include "quickstart.typ"
#include "functions.typ"
#include "architecture.typ"
#include "trust.typ"
#include "invariants.typ"
#include "performance.typ"
#include "reference.typ"
