/// One diagram, named by the input `diagram`, on a page of its own size, as `docs/build.sh` renders
/// it for the site.
#import "lowering.typ": lowering
#import "layers.typ": layers
#set page(width: auto, height: auto, margin: 4pt, fill: none)
#let diagrams = (lowering: lowering, layers: layers)
#diagrams.at(sys.inputs.at("diagram"))
