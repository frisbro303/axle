import VersoManual
import AxleManual

open Verso.Genre.Manual

def main := manualMain (%doc AxleManual) (config := { extraFiles := [("diagrams", "diagrams")] })
